"""1218-70 的阴影投影，1220-10 共用相机系固定方向的联合估计。"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .observations import DynamicSurfaceModel, load_train_cameras, build_observations
from .photometric import (
    ALLOWED_DATASETS,
    interpolate_camera_frame,
    interpolate_world_unwrapped,
    load_camera_rotations,
    write_direction_json,
)
from scripts.fit_dl_shadow_tracks import project_shadow, sample_shadow
from utils.no_gt_guard import install_no_gt_guard


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path: Path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def path_dp(costs, candidates, frames):
    """按帧间隔归一化转场代价的动态规划，兼容 DEV18 连续 22 帧空窗。"""
    current = costs[0].astype(np.float64)
    back = []
    for i in range(1, len(costs)):
        transition = (
            0.05
            * (1.0 - np.clip(candidates[i - 1] @ candidates[i].T, -1.0, 1.0))
            / max(frames[i] - frames[i - 1], 1)
        )
        total = current[:, None] + transition
        parent = total.argmin(0)
        current = costs[i] + total[parent, np.arange(len(parent))]
        back.append(parent)
    path = [int(current.argmin())]
    for parent in reversed(back):
        path.append(int(parent[path[-1]]))
    path.reverse()
    return np.stack([c[p] for c, p in zip(candidates, path)]), float(current.min()), path


def save_proj_nogt_plot(
    out_path: Path,
    train_frames: list[int],
    world_dirs: np.ndarray,
    cam_dirs: np.ndarray,
    frame_errors: np.ndarray,
    usable_mask: np.ndarray,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.asarray(train_frames)
    az = np.degrees(np.unwrap(np.arctan2(world_dirs[:, 1], world_dirs[:, 0])))
    el = np.degrees(np.arcsin(np.clip(world_dirs[:, 2], -1.0, 1.0)))
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(
        f"P2 T05 Shadow-Projection Zero-GT Light Estimation (usable={int(usable_mask.sum())}/{len(x)}, "
        f"mean_shadow_err={float(frame_errors[usable_mask].mean()):.4f})"
    )

    axs[0, 0].plot(x, az, "o-", ms=2.5, label="World Azimuth (unwrapped)")
    axs[0, 0].set_ylabel("Azimuth (deg)")
    axs[0, 0].set_title("Estimated World Azimuth (TRAIN)")
    axs[0, 0].grid(alpha=0.25)
    axs[0, 0].legend()

    axs[0, 1].plot(x, el, "o-", ms=2.5, color="tab:orange", label="World Elevation")
    axs[0, 1].set_ylabel("Elevation (deg)")
    axs[0, 1].set_title("Estimated World Elevation (TRAIN, Upper Hemisphere)")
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

    axs[1, 1].plot(
        x[usable_mask], frame_errors[usable_mask], "o-", ms=3, color="tab:green", label="Balanced Shadow Error"
    )
    axs[1, 1].set_xlabel("TRAIN Frame")
    axs[1, 1].set_ylabel("Balanced Shadow Error")
    axs[1, 1].set_title("Zero-GT Shadow Alignment Error per Usable Frame")
    axs[1, 1].grid(alpha=0.25)
    axs[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def run(args):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(1015)
    np.random.seed(1015)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    source = args.source.resolve()
    parent = args.parent.resolve()
    stats_path = args.stats.resolve()
    cam_json = args.camera_json.resolve()
    manifest = json.loads((source / "no_gt_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] in ALLOWED_DATASETS and not manifest["gt_read"], manifest["dataset"]
    assert len(manifest["train_frames"]) == 117
    assert not (set(manifest["train_frames"]) & set(manifest["dev_frames"] + manifest["test_frames"]))

    install_no_gt_guard([source, parent, out, stats_path, cam_json])
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    cameras = load_train_cameras(source)
    frames = [int(c.image_name_train_light.split("_")[-1]) for c in cameras]
    assert frames == manifest["train_frames"]
    times = torch.tensor([float(c.fid) for c in cameras], device="cuda")

    dummy = dict(
        times=times,
        directions=torch.tensor([[0.0, 0.0, 1.0]], device="cuda").repeat(len(times), 1),
        intensity=math.pi,
    )
    model = DynamicSurfaceModel(parent, args.iteration, dummy, stats)
    orientation = model.initialize_orientation(cameras)
    write(out / "orientation.json", orientation)

    data = build_observations(model, cameras, out / "observations", maximum=16384, transport=False)
    xyz = data["canonical_xyz"].cuda()
    positions = data["positions"].cuda()
    valid = data["valid"].cuda()
    support = valid.sum(0) >= 10
    cloud = xyz[support]
    assert len(cloud) >= 100, "平面拟合支持不足"

    extent = float((cloud.amax(0) - cloud.amin(0)).norm())
    generator = torch.Generator(device="cuda").manual_seed(1015)
    triples = cloud[torch.randint(len(cloud), (512, 3), device="cuda", generator=generator)]
    normals = F.normalize(
        torch.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0], dim=-1), dim=-1
    )
    distance = (cloud @ normals.T - (triples[:, 0] * normals).sum(-1)[None]).abs()
    scores = (distance < extent * 0.005).sum(0)
    scores[normals.norm(dim=-1) < 0.9] = 0
    inliers = distance[:, int(scores.argmax())] < extent * 0.005
    origin = cloud[inliers].mean(0)
    _, _, vectors = torch.linalg.svd(cloud[inliers] - origin, full_matrices=False)
    normal = vectors[-1]
    if ((cloud - origin) @ normal).mean() < 0:
        normal = -normal
    first = F.normalize(vectors[0] - (vectors[0] @ normal) * normal, dim=0)
    basis = torch.stack([first, F.normalize(torch.cross(normal, first, dim=0), dim=0)])
    motion = (positions - positions.mean(0)[None]).square().sum(-1).mean(0).sqrt()
    receiver = support & (((xyz - origin) @ normal).abs() < extent * 0.01) & (motion < extent * 0.01)
    assert receiver.sum() >= 100, "稳定平面不足 100 点"

    uv = (xyz[receiver] - origin) @ basis.T
    lower = uv.amin(0)
    span = (uv.amax(0) - lower).clamp_min(0.01)
    lower = lower - 0.05 * span
    span = span * 1.1

    blockers, counts = [], []
    for camera in cameras:
        camera.load2device()
        geometry = model.effective(camera)
        chosen = (((geometry.get_xyz - origin) @ normal) > extent * 0.015) & (geometry.get_opacity[:, 0] > 0.1)
        points = geometry.get_xyz[chosen].detach().cpu()
        blockers.append(points)
        counts.append(len(points))
        camera.load2device("cpu")
    assert min(counts) >= 32

    lum = data["observed"].cuda().mean(-1)
    quantiles = torch.nanquantile(
        torch.where(valid, lum, torch.nan), torch.tensor([0.1, 0.9], device="cuda"), dim=0
    )
    low, high = quantiles
    eligible = valid & receiver[None] & (((positions - origin) @ normal).abs() < extent * 0.015)

    variants = {}
    for name in ("original", "ambient_contrast"):
        good = torch.isfinite(high) & (high > 0.05)
        if name == "original":
            ratio = lum / high.clamp_min(0.05)[None]
        else:
            amplitude = high - low
            good = good & (amplitude > torch.maximum(torch.full_like(high, 0.03), 0.1 * high))
            ratio = (lum - low[None]) / amplitude.clamp_min(1e-6)[None]
        positive = eligible & good[None] & (ratio < 0.2)
        negative = eligible & good[None] & (ratio > 0.65)
        usable = (positive.sum(-1) >= 8) & (negative.sum(-1) >= 32)
        variants[name] = dict(
            positive=positive,
            negative=negative,
            usable=usable,
            positive_counts=positive.sum(-1).tolist(),
            negative_counts=negative.sum(-1).tolist(),
            good_receivers=int((receiver & good).sum()),
        )

    write(
        out / "support.json",
        dict(
            frames=frames,
            receivers=int(receiver.sum()),
            blocker_counts=counts,
            plane_normal=normal.tolist(),
            plane_origin=origin.tolist(),
            scene_extent=extent,
            variants={
                k: {x: y for x, y in v.items() if not isinstance(y, torch.Tensor)}
                | dict(usable_train=int(v["usable"].sum()))
                for k, v in variants.items()
            },
        ),
    )

    k_idx = torch.arange(512, device="cuda")
    z = 0.05 + 0.95 * (k_idx + 0.5) / 512.0
    phi = k_idx * math.pi * (3.0 - math.sqrt(5.0))
    r = (1.0 - z * z).sqrt()
    candidates = (r * phi.cos())[:, None] * basis[0] + (r * phi.sin())[:, None] * basis[1] + z[:, None] * normal

    def score(index, directions, variant, return_grid=False):
        grids = []
        for chunk in directions.split(32):
            grids.append(project_shadow(blockers[index].cuda(), chunk, origin, normal, basis, lower, span))
        grid = torch.cat(grids)
        pred, inside = sample_shadow(grid, positions[index], origin, basis, lower, span)
        pos = variant["positive"][index] & inside
        neg = variant["negative"][index] & inside
        error = 0.5 * ((1.0 - pred) * pos[None]).sum(-1) / pos.sum().clamp_min(1) + 0.5 * (pred * neg[None]).sum(
            -1
        ) / neg.sum().clamp_min(1)
        return (error, grid, pred) if return_grid else error

    all_cost = {name: [] for name in variants}
    for index in range(len(frames)):
        _, grid, pred = score(index, candidates, variants["ambient_contrast"], True)
        _, inside = sample_shadow(grid, positions[index], origin, basis, lower, span)
        for name, v in variants.items():
            v["positive"][index] &= inside
            v["negative"][index] &= inside
            v["usable"][index] = (v["positive"][index].sum() >= 8) & (v["negative"][index].sum() >= 32)
            p_m, n_m = v["positive"][index], v["negative"][index]
            error = 0.5 * ((1.0 - pred) * p_m[None]).sum(-1) / p_m.sum().clamp_min(1) + 0.5 * (
                pred * n_m[None]
            ).sum(-1) / n_m.sum().clamp_min(1)
            all_cost[name].append(error.cpu())
        if index % 15 == 0 or index == len(frames) - 1:
            print(
                json.dumps(
                    dict(projected_frame=frames[index], index=index + 1, total=len(frames), blockers=counts[index])
                ),
                flush=True,
            )

    coarse_np = candidates.cpu().numpy()
    variant_outputs = {}
    for name, v in variants.items():
        cost = torch.stack(all_cost[name])
        indices = torch.where(v["usable"])[0].tolist()
        folder = out / name
        folder.mkdir()
        if len(indices) < 10:
            write(folder / "result.json", dict(status="FAILED_INSUFFICIENT_SHADOW_SUPPORT", usable=len(indices)))
            continue
        supported_frames = [frames[i] for i in indices]
        seeds, objective, path = path_dp(
            [cost[i].numpy() for i in indices], [coarse_np] * len(indices), supported_frames
        )
        chosen = torch.tensor(seeds, device="cuda")
        refine_info = {}
        if name == "ambient_contrast" or args.refine_all:
            offsets = (
                torch.tensor(
                    [(x, y) for x in range(-6, 7) for y in range(-6, 7) if x * x + y * y <= 36],
                    device="cuda",
                    dtype=torch.float32,
                )
                * math.pi
                / 180.0
            )
            local_candidates, local_costs = [], []
            for i, center in zip(indices, chosen):
                tangent1 = F.normalize(basis[0] - (basis[0] @ center) * center, dim=0)
                tangent2 = F.normalize(torch.cross(center, tangent1, dim=0), dim=0)
                tangent = offsets[:, 0, None] * tangent1 + offsets[:, 1, None] * tangent2
                angle = tangent.norm(dim=-1, keepdim=True)
                local = F.normalize(angle.cos() * center + torch.sinc(angle / math.pi) * tangent, dim=-1)
                local = torch.cat([center[None], local])
                local = local[(local @ normal) >= 0.05]
                local_candidates.append(local.cpu().numpy())
                local_costs.append(score(i, local, v).cpu().numpy())
            refined, new_objective, _ = path_dp(local_costs, local_candidates, supported_frames)
            accepted = new_objective < objective - 1e-6
            if accepted:
                chosen = torch.tensor(refined, device="cuda")
            refine_info = dict(
                radius_deg=6,
                step_deg=1,
                accepted_by_train=accepted,
                coarse_objective=objective,
                refined_objective=new_objective,
            )

        # 用已知相机系球面插值填充非 usable 的 TRAIN 帧，避免大空窗线性插值失真
        rots = load_camera_rotations(cam_json)
        est_supported = chosen.cpu().numpy().astype(np.float64)
        pred_full, _ = interpolate_camera_frame(supported_frames, est_supported, frames, rots)
        # usable 帧保留精确估计值
        for idx_pos, f_i in enumerate(indices):
            pred_full[f_i] = est_supported[idx_pos]
        pred_tensor = torch.tensor(pred_full, dtype=torch.float32, device="cuda")
        frame_errs = np.array(
            [float(score(i, pred_tensor[i : i + 1], v)[0]) for i in range(len(frames))], dtype=np.float64
        )
        usable_np = v["usable"].cpu().numpy()

        write(
            folder / "result.json",
            dict(
                gt_read=False,
                method=name,
                usable_train_count=len(indices),
                train_balanced_shadow_error=float(frame_errs[usable_np].mean()),
                refinement=refine_info,
                directions=pred_full.tolist(),
            ),
        )
        print(
            json.dumps(
                dict(
                    variant=name,
                    usable=len(indices),
                    train_shadow_error=float(frame_errs[usable_np].mean()),
                    refinement=refine_info,
                )
            ),
            flush=True,
        )
        variant_outputs[name] = (pred_full, frame_errs, usable_np, float(frame_errs[usable_np].mean()))

    if args.method == "rig":
        # 1220-04：灯固定在相机支架上 → 全部可用帧共用一个相机系方向，最小化同一阴影误差（零 GT；阈值与观测沿用 original 变体）
        v = variants["original"]
        rig_idx = torch.where(v["usable"])[0].tolist()
        assert len(rig_idx) >= 10, len(rig_idx)
        rig_R = load_camera_rotations(cam_json)
        R_all = torch.tensor(np.stack([rig_R[int(f)] for f in frames]), dtype=torch.float32, device="cuda")

        def rig_cost(cam_dirs):
            total = torch.zeros(len(cam_dirs), device="cuda")
            for i in rig_idx:
                w = cam_dirs @ R_all[i].T
                e = score(i, w, v)
                total += torch.where((w @ normal) >= 0.05, e, torch.ones_like(e))
            return total / len(rig_idx)

        n_c = 2048
        kk = torch.arange(n_c, device="cuda")
        zz = 1.0 - 2.0 * (kk + 0.5) / n_c
        pp = kk * math.pi * (3.0 - math.sqrt(5.0))
        rr = (1.0 - zz * zz).sqrt()
        grid_c = torch.stack([rr * pp.cos(), rr * pp.sin(), zz], -1)
        stages = []
        cst = rig_cost(grid_c)
        best = grid_c[cst.argmin()]
        stages.append(dict(stage="sphere2048", cost=float(cst.min()), cam_dir=best.tolist()))
        for rad, step in ((6.0, 1.0), (1.5, 0.25)):
            m = int(round(rad / step))
            off = (
                torch.tensor(
                    [(x, y) for x in range(-m, m + 1) for y in range(-m, m + 1) if x * x + y * y <= m * m],
                    device="cuda",
                    dtype=torch.float32,
                )
                * step
                * math.pi
                / 180.0
            )
            ref = torch.eye(3, device="cuda")[int(best.abs().argmin())]
            t1 = F.normalize(ref - (ref @ best) * best, dim=0)
            t2 = torch.cross(best, t1, dim=0)
            tan = off[:, 0, None] * t1 + off[:, 1, None] * t2
            ang = tan.norm(dim=-1, keepdim=True)
            loc = F.normalize(ang.cos() * best + torch.sinc(ang / math.pi) * tan, dim=-1)
            cst = rig_cost(loc)
            # 平台期取最小值集合的均值方向，避免阴影栅格量化造成的任意选点
            sel = loc[cst <= cst.min() + 1e-6]
            best = F.normalize(sel.mean(0), dim=0)
            stages.append(
                dict(stage=f"local_{rad}_{step}", cost=float(cst.min()), ties=len(sel), cam_dir=best.tolist())
            )
        rig_pred = (best[None] @ R_all.transpose(1, 2)).squeeze(1).cpu().numpy().astype(np.float64)
        rig_t = torch.tensor(rig_pred, dtype=torch.float32, device="cuda")
        rig_err = np.array([float(score(i, rig_t[i : i + 1], v)[0]) for i in range(len(frames))], dtype=np.float64)
        us = v["usable"].cpu().numpy()
        (out / "rig").mkdir()
        write(
            out / "rig" / "result.json",
            dict(
                gt_read=False,
                method="rig_constant_camera_direction",
                base_variant="original",
                usable_train_count=len(rig_idx),
                stages=stages,
                cam_dir=best.tolist(),
                per_frame_error=rig_err.tolist(),
                train_balanced_shadow_error=float(rig_err[us].mean()),
                per_frame_dp_shadow_error=variant_outputs["original"][3],
                directions=rig_pred.tolist(),
            ),
        )
        print(
            json.dumps(dict(rig=stages, rig_err=float(rig_err[us].mean()), dp_err=variant_outputs["original"][3])),
            flush=True,
        )
        variant_outputs = {"rig": (rig_pred, rig_err, us, float(rig_err[us].mean()))}
        args.select_by_shadow_error = True
    assert variant_outputs, "所有变体阴影支持不足"
    if args.select_by_shadow_error:
        selected_variant = min(variant_outputs, key=lambda k: variant_outputs[k][3])
    else:
        selected_variant = (
            "ambient_contrast" if "ambient_contrast" in variant_outputs else next(iter(variant_outputs))
        )
    primary_pred, primary_errors, primary_usable, _ = variant_outputs[selected_variant]
    rots = load_camera_rotations(cam_json)
    dev_frames = list(manifest["dev_frames"])
    test_frames = list(manifest["test_frames"])
    dev_dirs_cam, cam_diag = interpolate_camera_frame(frames, primary_pred, dev_frames, rots)
    test_dirs_cam, _ = interpolate_camera_frame(frames, primary_pred, test_frames, rots)
    test_dirs_world = interpolate_world_unwrapped(frames, primary_pred, test_frames)

    meta_common = dict(
        dataset=manifest["dataset"],
        method=f"p2_t05_dynamic_shadow_projection_{selected_variant}",
        selected_variant=selected_variant,
        parent=str(parent),
        parent_iteration=args.iteration,
        smoke=False,
    )
    dir_shas = dict(
        train=write_direction_json(
            out / "train_directions.json", frames, primary_pred, dict(meta_common, split="train")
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

    save_proj_nogt_plot(
        out / "01_proj_light_nogt.png",
        frames,
        primary_pred,
        np.asarray(cam_diag["train_cam_dirs"]),
        primary_errors,
        primary_usable,
    )

    assets = dict(
        format_version=1,
        status="TRAIN_ESTIMATED_NOT_GT",
        dataset=manifest["dataset"],
        method=f"T05_shadow_projection_{selected_variant}",
        selected_variant=selected_variant,
        source_split="TRAIN",
        gt_read=False,
        source=str(source),
        parent=str(parent),
        parent_iteration=args.iteration,
        train_frames=frames,
        times=times.cpu().tolist(),
        directions=primary_pred.tolist(),
        intensity=math.pi,
        smoke=False,
        usable_train_count=int(primary_usable.sum()),
        train_balanced_shadow_error=float(primary_errors[primary_usable].mean()),
        camera_frame_diagnostic={k: v for k, v in cam_diag.items() if k != "train_cam_dirs"},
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
    write(out / "lighting.json", assets)
    print(
        json.dumps(
            dict(
                status=assets["status"],
                usable_train_count=assets["usable_train_count"],
                train_shadow_error=assets["train_balanced_shadow_error"],
                cam_mean_dir=cam_diag["camera_frame_mean_dir"],
                cam_spread_mean_deg=cam_diag["camera_frame_spread_mean_deg"],
                cam_resultant_length=cam_diag["camera_frame_resultant_length"],
                world_spread_mean_deg=cam_diag["world_frame_spread_mean_deg"],
                elapsed_seconds=assets["elapsed_seconds"],
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
