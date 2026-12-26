"""1218-70 的光度估计和相机系插值。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .observations import DynamicSurfaceModel, load_train_cameras, sh2_basis, build_observations
from utils.no_gt_guard import install_no_gt_guard

ALLOWED_DATASETS = {
    "LH-dynamic-jjmat-ELDL-bind-orbit3x",
    "LH-dynamic-jjmat-ELDL-bind-orbit1x",
}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fibonacci_directions(count: int, device) -> torch.Tensor:
    index = torch.arange(count, device=device, dtype=torch.float32)
    z = 1.0 - 2.0 * (index + 0.5) / count
    phi = index * math.pi * (3.0 - math.sqrt(5.0))
    radius = (1.0 - z * z).sqrt()
    return torch.stack([radius * phi.cos(), radius * phi.sin(), z], -1)


def censored_frame_loss(prediction, target, saturated, mask):
    residual = prediction - target
    residual = torch.where(saturated, residual.clamp_max(0.0), residual)
    robust = (residual.square() + 0.02**2).sqrt() - 0.02
    return (robust * mask[..., None]).sum((-1, -2)) / (3.0 * mask.sum(-1)).clamp_min(1.0)


def smooth_path(cost, candidates, weight=0.01):
    """全序列世界系动态规划；不以相机运动构造光照方向。"""
    penalty = weight * (candidates[:, None] - candidates[None]).square().sum(-1)
    previous = cost[0]
    back = []
    for row in cost[1:]:
        best, index = (previous[:, None] + penalty).min(0)
        previous = row + best
        back.append(index)
    indices = [int(previous.argmin())]
    for table in reversed(back):
        indices.append(int(table[indices[-1]]))
    return torch.tensor(list(reversed(indices)), device=cost.device)


def load_camera_rotations(camera_json: Path) -> dict[int, np.ndarray]:
    data = json.loads(camera_json.read_text(encoding="utf-8"))
    rots = {}
    for k, rec in data["frames"].items():
        fnum = int(k)
        c2w = np.asarray(rec["extrinsics"]["camera_to_world"], dtype=np.float64)[:3, :3]
        u, _, vh = np.linalg.svd(c2w)
        r = u @ vh
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1
            r = u @ vh
        rots[fnum] = r
    return rots


def interpolate_camera_frame(
    train_frames: list[int],
    train_world_dirs: np.ndarray,
    query_frames: list[int],
    rots: dict[int, np.ndarray],
) -> tuple[np.ndarray, dict]:
    """将 TRAIN 世界系光向转入已知相机系，在相机系做球面 (phi_cam, theta_cam) 线性插值后映回世界系。"""
    order = np.argsort(np.asarray(train_frames))
    t_f = np.asarray(train_frames, dtype=np.float64)[order]
    w_d = np.asarray(train_world_dirs, dtype=np.float64)[order]
    w_d = w_d / np.maximum(np.linalg.norm(w_d, axis=-1, keepdims=True), 1e-12)

    r_train = np.stack([rots[int(f)] for f in t_f], axis=0)
    c_d = np.einsum("tji,tj->ti", r_train, w_d)
    c_d = c_d / np.maximum(np.linalg.norm(c_d, axis=-1, keepdims=True), 1e-12)

    # 零 GT 相机系稳定性诊断
    c_mean = c_d.mean(axis=0)
    c_mean_norm = float(np.linalg.norm(c_mean))
    c_mean_unit = c_mean / max(c_mean_norm, 1e-12)
    cam_spread_deg = np.degrees(np.arccos(np.clip((c_d * c_mean_unit[None]).sum(-1), -1.0, 1.0)))
    w_mean = w_d.mean(axis=0)
    w_mean_unit = w_mean / max(float(np.linalg.norm(w_mean)), 1e-12)
    world_spread_deg = np.degrees(np.arccos(np.clip((w_d * w_mean_unit[None]).sum(-1), -1.0, 1.0)))
    cam_step_deg = np.degrees(np.arccos(np.clip((c_d[1:] * c_d[:-1]).sum(-1), -1.0, 1.0)))
    world_step_deg = np.degrees(np.arccos(np.clip((w_d[1:] * w_d[:-1]).sum(-1), -1.0, 1.0)))

    # 球坐标插值（端点外由 np.interp 取最近 TRAIN 值，使用向量插值以避开 phi=±pi 跳变与极点奇异）
    q_f = np.asarray(query_frames, dtype=np.float64)
    q_c = np.stack([np.interp(q_f, t_f, c_d[:, k]) for k in range(3)], axis=-1)
    q_c_norm = np.linalg.norm(q_c, axis=-1, keepdims=True)
    # 若两点近似反向导致模长过小，回退至相机系均值方向
    q_c = np.where(q_c_norm > 1e-4, q_c / np.maximum(q_c_norm, 1e-12), c_mean_unit[None])
    r_q = np.stack([rots[int(f)] for f in query_frames], axis=0)
    q_w = np.einsum("tij,tj->ti", r_q, q_c)
    q_w = q_w / np.maximum(np.linalg.norm(q_w, axis=-1, keepdims=True), 1e-12)

    diag = dict(
        camera_frame_mean_dir=c_mean_unit.tolist(),
        camera_frame_resultant_length=c_mean_norm,
        camera_frame_spread_mean_deg=float(cam_spread_deg.mean()),
        camera_frame_spread_p90_deg=float(np.percentile(cam_spread_deg, 90)),
        world_frame_spread_mean_deg=float(world_spread_deg.mean()),
        camera_frame_step_mean_deg=float(cam_step_deg.mean()),
        world_frame_step_mean_deg=float(world_step_deg.mean()),
        train_cam_dirs=c_d.tolist(),
    )
    return q_w, diag


def interpolate_world_unwrapped(
    train_frames: list[int],
    train_world_dirs: np.ndarray,
    query_frames: list[int],
) -> np.ndarray:
    """纯世界系球坐标展开插值对照（不依赖相机旋转；跨 DEV18 空窗时按中位角速度辅助展开）。"""
    order = np.argsort(np.asarray(train_frames))
    t_f = np.asarray(train_frames, dtype=np.float64)[order]
    w_d = np.asarray(train_world_dirs, dtype=np.float64)[order]
    w_d = w_d / np.maximum(np.linalg.norm(w_d, axis=-1, keepdims=True), 1e-12)
    az = np.arctan2(w_d[:, 1], w_d[:, 0])
    el = np.arcsin(np.clip(w_d[:, 2], -1.0, 1.0))

    # 利用相邻 1 帧间隔的中位角速度辅助展开大空窗
    dt = np.diff(t_f)
    d_az_raw = (np.diff(az) + np.pi) % (2.0 * np.pi) - np.pi
    unit_steps = d_az_raw[dt == 1]
    omega = float(np.median(unit_steps)) if len(unit_steps) >= 5 else 0.0
    az_unwrapped = np.empty_like(az)
    az_unwrapped[0] = az[0]
    for i in range(1, len(az)):
        pred = az_unwrapped[i - 1] + omega * (t_f[i] - t_f[i - 1])
        diff = ((az[i] - pred) + np.pi) % (2.0 * np.pi) - np.pi
        az_unwrapped[i] = pred + diff

    q_f = np.asarray(query_frames, dtype=np.float64)
    q_az = np.interp(q_f, t_f, az_unwrapped)
    # 端点外按中位角速度线性外推（解决帧 150 滞后）
    right = q_f > t_f[-1]
    if right.any():
        q_az[right] = az_unwrapped[-1] + omega * (q_f[right] - t_f[-1])
    left = q_f < t_f[0]
    if left.any():
        q_az[left] = az_unwrapped[0] + omega * (q_f[left] - t_f[0])
    q_el = np.interp(q_f, t_f, el)
    q_w = np.stack([np.cos(q_el) * np.cos(q_az), np.cos(q_el) * np.sin(q_az), np.sin(q_el)], axis=-1)
    return q_w / np.maximum(np.linalg.norm(q_w, axis=-1, keepdims=True), 1e-12)


def write_direction_json(path: Path, frames: list[int], dirs: np.ndarray, meta: dict) -> str:
    payload = dict(
        coordinate_space="world",
        gt_directions_used=False,
        gt_read=False,
        **meta,
        frames={
            f"{int(f):04d}": dict(
                light_dir_world=[float(x) for x in (dirs[i] / np.linalg.norm(dirs[i]))],
                intensity=1.0,
                type="directional",
                source_type="SUN",
            )
            for i, f in enumerate(frames)
        },
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_nogt_plot(
    out_path: Path,
    train_frames: list[int],
    world_dirs: np.ndarray,
    cam_dirs: np.ndarray,
    history: list[dict],
    baseline_loss: float,
    actual_loss: float,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.asarray(train_frames)
    az = np.degrees(np.unwrap(np.arctan2(world_dirs[:, 1], world_dirs[:, 0])))
    el = np.degrees(np.arcsin(np.clip(world_dirs[:, 2], -1.0, 1.0)))
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"P2 Zero-GT Light Estimation (actual={actual_loss:.5f} vs no-sun={baseline_loss:.5f})")

    axs[0, 0].plot(x, az, "o-", ms=2.5, label="World Azimuth (unwrapped)")
    axs[0, 0].set_ylabel("Azimuth (deg)")
    axs[0, 0].set_title("Estimated World Azimuth (TRAIN)")
    axs[0, 0].grid(alpha=0.25)
    axs[0, 0].legend()

    axs[0, 1].plot(x, el, "o-", ms=2.5, color="tab:orange", label="World Elevation")
    axs[0, 1].set_ylabel("Elevation (deg)")
    axs[0, 1].set_title("Estimated World Elevation (TRAIN)")
    axs[0, 1].grid(alpha=0.25)
    axs[0, 1].legend()

    axs[1, 0].plot(x, cam_dirs[:, 0], label="l_cam.x")
    axs[1, 0].plot(x, cam_dirs[:, 1], label="l_cam.y")
    axs[1, 0].plot(x, cam_dirs[:, 2], label="l_cam.z")
    axs[1, 0].set_ylabel("Camera-frame unit vector")
    axs[1, 0].set_xlabel("TRAIN Frame")
    axs[1, 0].set_title("Projected into Known Camera Frame (Zero-GT Diagnostic)")
    axs[1, 0].set_ylim(-1.05, 1.05)
    axs[1, 0].grid(alpha=0.25)
    axs[1, 0].legend()

    blocks = [h["block"] for h in history]
    losses = [h["full_train_censored"] for h in history]
    axs[1, 1].plot(blocks, losses, "o-", label="Block Censored Loss")
    axs[1, 1].axhline(baseline_loss, color="r", ls="--", label=f"Without Direct ({baseline_loss:.5f})")
    axs[1, 1].axhline(actual_loss, color="g", ls=":", label=f"Final Actual BVH ({actual_loss:.5f})")
    axs[1, 1].set_xlabel("Block")
    axs[1, 1].set_ylabel("Censored Photometric Loss")
    axs[1, 1].set_title("Zero-GT Photometric Convergence")
    axs[1, 1].grid(alpha=0.25)
    axs[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    source = args.source.resolve()
    parent = args.parent.resolve()
    stats_path = args.stats.resolve()
    cam_json = args.camera_json.resolve()
    manifest = json.loads((source / "no_gt_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] in ALLOWED_DATASETS and not manifest["gt_read"], manifest["dataset"]
    assert args.iteration == 35000
    assert not (set(manifest["train_frames"]) & set(manifest["dev_frames"] + manifest["test_frames"]))

    install_no_gt_guard([source, parent, out, stats_path, cam_json])
    torch.set_num_threads(4)
    torch.manual_seed(1019)
    np.random.seed(1019)

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    cameras = load_train_cameras(source)
    times = torch.tensor([float(c.fid) for c in cameras])
    initial = dict(
        times=times, directions=torch.tensor([[0.0, 0.0, 1.0]]).repeat(len(times), 1), intensity=math.pi
    )
    model = DynamicSurfaceModel(parent, args.iteration, initial, stats)

    started = time.monotonic()
    orientation = model.initialize_orientation(cameras)
    observations = build_observations(model, cameras, out / "observations", maximum=2048, transport=True)
    device = model.pc.get_xyz.device
    ids = observations["ids"].to(device)
    candidate_count = 256
    candidates = fibonacci_directions(candidate_count, device)

    cache = []
    with torch.no_grad():
        for index, camera in enumerate(cameras):
            camera.load2device()
            geometry = model.effective(camera)
            model.visibility.build(geometry)
            parts = []
            for start in range(0, candidate_count, 16):
                parts.append(model.visibility.trace(geometry.get_xyz[ids], candidates[start : start + 16]).T.cpu())
            cache.append(torch.cat(parts))
            if index % 10 == 0 or index == len(cameras) - 1:
                print(
                    json.dumps(
                        dict(
                            visibility_frame=observations["frames"][index]["frame"],
                            index=index + 1,
                            total=len(cameras),
                            candidate_count=candidate_count,
                        )
                    ),
                    flush=True,
                )
            camera.load2device("cpu")

    visibility = torch.stack(cache).to(device)
    normals = observations["world_normals"].to(device)
    cosine = torch.einsum("tni,ki->tkn", normals, candidates).clamp_min(0.0)
    shading = visibility * cosine
    target = observations["observed"].to(device)
    saturated = observations["saturated"].to(device)
    valid = observations["valid"].to(device).float()

    count = len(ids)
    raw_rho = torch.nn.Parameter(torch.zeros(count, 3, device=device))
    intensity_raw = torch.nn.Parameter(torch.tensor(math.log((math.pi - 0.1) / (20.0 - math.pi)), device=device))
    coefficients = torch.nn.Parameter(torch.zeros(9, 3, device=device))
    env_scale = float(model.radiance.environment_scale)
    basis = sh2_basis(normals)
    indices = torch.argmax((shading * valid[:, None]).sum(-1), dim=-1)
    history = []

    def appearances():
        rho = 0.03 + 0.94 * (raw_rho - raw_rho.median().detach()).sigmoid()
        intensity = 0.1 + 19.9 * intensity_raw.sigmoid()
        environment = env_scale * F.softplus(basis @ (0.5 * coefficients.tanh()) + math.log(math.expm1(1.0)))
        return rho, intensity, environment

    def optimize_appearance(selected, steps, extra=None):
        parameters = [raw_rho, intensity_raw, coefficients] + ([] if extra is None else [extra])
        optimizer = torch.optim.Adam(parameters, lr=0.01)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            rho, intensity, environment = appearances()
            direct = selected() if callable(selected) else selected
            prediction = rho[None] / math.pi * (environment + intensity * direct[..., None])
            photo = censored_frame_loss(prediction, target, saturated, valid).mean()
            regular = 0.0001 * (raw_rho.square().mean() + coefficients.square().mean())
            if extra is not None:
                directions = F.normalize(extra, dim=-1)
                regular = regular + 0.01 * (directions[1:] - directions[:-1]).square().sum(-1).mean()
            loss = photo + regular
            assert torch.isfinite(loss), "估光损失非有限"
            loss.backward()
            optimizer.step()
        return float(photo.detach())

    rounds = 4
    appearance_steps = 200
    for block in range(rounds):
        selected = shading[torch.arange(len(cameras), device=device), indices]
        photo = optimize_appearance(selected, appearance_steps)
        with torch.no_grad():
            rho, intensity, environment = appearances()
            cost = []
            for t in range(len(cameras)):
                prediction = rho[None] / math.pi * (environment[t][None] + intensity * shading[t, :, :, None])
                cost.append(censored_frame_loss(prediction, target[t][None], saturated[t][None], valid[t][None]))
            cost = torch.stack(cost)
            indices = smooth_path(cost, candidates)
        history.append(dict(block=block + 1, full_train_censored=photo, selected_indices=indices.tolist()))
        print(json.dumps(dict(block=block + 1, full_train_censored=photo)), flush=True)

    coarse = candidates[indices].detach()
    direction_raw = torch.nn.Parameter(coarse.clone())
    selected_visibility = visibility[torch.arange(len(cameras), device=device), indices].detach()

    def continuous():
        directions = F.normalize(direction_raw, dim=-1)
        return selected_visibility * (normals * directions[:, None]).sum(-1).clamp_min(0.0)

    approximate_loss = optimize_appearance(continuous, 200, direction_raw)
    with torch.no_grad():
        estimated = F.normalize(direction_raw, dim=-1).detach()
        actual = []
        for t, camera in enumerate(cameras):
            camera.load2device()
            geometry = model.effective(camera)
            model.visibility.build(geometry)
            actual.append(model.visibility.trace(geometry.get_xyz[ids], estimated[t : t + 1])[:, 0].cpu())
            camera.load2device("cpu")
        actual_visibility = torch.stack(actual).to(device)
        actual_shading = actual_visibility * (normals * estimated[:, None]).sum(-1).clamp_min(0.0)
    actual_loss = optimize_appearance(actual_shading, 100)

    with torch.no_grad():
        rho, intensity, environment = appearances()
        without_direct = rho[None] / math.pi * environment
        baseline_loss = float(censored_frame_loss(without_direct, target, saturated, valid).mean())
        direction_margin = []
        for row in cost:
            values = row.sort().values
            direction_margin.append(float(values[1] - values[0]))

    train_frames = [r["frame"] for r in observations["frames"]]
    est_np = estimated.cpu().numpy().astype(np.float64)
    rots = load_camera_rotations(cam_json)
    dev_frames = list(manifest["dev_frames"])
    test_frames = list(manifest["test_frames"])
    dev_dirs_cam, cam_diag = interpolate_camera_frame(train_frames, est_np, dev_frames, rots)
    test_dirs_cam, _ = interpolate_camera_frame(train_frames, est_np, test_frames, rots)
    test_dirs_world = interpolate_world_unwrapped(train_frames, est_np, test_frames)

    meta_common = dict(
        dataset=manifest["dataset"],
        method="p2_dynamic_v3_estimate_light_bvh_lambertian",
        parent=str(parent),
        parent_iteration=args.iteration,
        smoke=False,
    )
    dir_shas = dict(
        train=write_direction_json(
            out / "train_directions.json", train_frames, est_np, dict(meta_common, split="train")
        ),
        dev=write_direction_json(
            out / "dev_directions.json",
            dev_frames,
            dev_dirs_cam,
            dict(meta_common, split="dev", interpolation="camera_frame_vector_interp_via_known_R_c2w"),
        ),
        test=write_direction_json(
            out / "test_directions.json",
            test_frames,
            test_dirs_cam,
            dict(meta_common, split="test", interpolation="camera_frame_vector_interp_via_known_R_c2w"),
        ),
        test_world_interp=write_direction_json(
            out / "test_directions_world_interp.json",
            test_frames,
            test_dirs_world,
            dict(meta_common, split="test_world_interp_ref", interpolation="world_unwrapped_az_el_omega_assisted"),
        ),
    )

    save_nogt_plot(
        out / "01_estimated_light_nogt.png",
        train_frames,
        est_np,
        np.asarray(cam_diag["train_cam_dirs"]),
        history,
        baseline_loss,
        actual_loss,
    )

    assets = dict(
        format_version=1,
        status="TRAIN_ESTIMATED_NOT_GT",
        dataset=manifest["dataset"],
        source_split="TRAIN",
        gt_read=False,
        source=str(source),
        parent=str(parent),
        parent_iteration=args.iteration,
        train_frames=train_frames,
        times=times.tolist(),
        directions=estimated.cpu().tolist(),
        intensity=float(intensity.detach()),
        world_fixed=False,
        global_intensity=True,
        per_frame_exposure=False,
        candidate_count=candidate_count,
        appearance_rounds=rounds,
        appearance_steps=appearance_steps,
        continuous_steps=200,
        actual_visibility_refit_steps=100,
        visibility="完整当前G_t每帧重建；候选全BVH，连续细化固定V近似，终点重算真实V并固定方向重拟合",
        smoke=False,
        orientation=orientation,
        history=history,
        approximate_photo=approximate_loss,
        actual_photo=actual_loss,
        without_direction_photo=baseline_loss,
        photo_improvement=baseline_loss - actual_loss,
        camera_frame_diagnostic={k: v for k, v in cam_diag.items() if k != "train_cam_dirs"},
        candidate_second_best_margin=direction_margin,
        valid_observations_per_frame=observations["valid"].sum(-1).tolist(),
        exported_direction_sha256=dir_shas,
        elapsed_seconds=time.monotonic() - started,
        source_sha256={
            str(p): sha(p)
            for p in [
                source / "no_gt_manifest.json",
                source.parent / "input_audit_v1/radiometry_v1.json",
                parent / f"point_cloud/iteration_{args.iteration}/point_cloud.ply",
                parent / f"deform/iteration_{args.iteration}/deform.pth",
                stats_path,
                cam_json,
                Path(__file__).resolve(),
            ]
        },
    )
    (out / "lighting.json").write_text(
        json.dumps(assets, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    torch.save(
        dict(
            rho=rho.detach().cpu(),
            environment_coefficients=coefficients.detach().cpu(),
            ids=ids.cpu(),
            candidate_directions=candidates.cpu(),
            candidate_visibility=visibility.cpu(),
            final_actual_visibility=actual_visibility.cpu(),
            initial_indices=indices.cpu(),
        ),
        out / "lighting_diagnostics.pt",
    )
    print(
        json.dumps(
            dict(
                status=assets["status"],
                intensity=assets["intensity"],
                actual_photo=actual_loss,
                without_direction_photo=baseline_loss,
                photo_improvement=baseline_loss - actual_loss,
                cam_spread_mean_deg=cam_diag["camera_frame_spread_mean_deg"],
                cam_resultant_length=cam_diag["camera_frame_resultant_length"],
                world_spread_mean_deg=cam_diag["world_frame_spread_mean_deg"],
                elapsed_seconds=assets["elapsed_seconds"],
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
