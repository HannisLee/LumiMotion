"""hotdog 全帧观测提取，E1/E2 投票、E3 初值与 E4 广义仰角带搜索。"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scene.pbr_rasterizer import native_module
from argparse import Namespace
import cv2
import torch.nn.functional as F
from scene import GaussianModel
from scene.dataset_readers import readCamerasFromTransforms
from utils.camera_utils import cameraList_from_camInfos
from utils.general_utils import build_rotation
from gaussian_renderer import render


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(p)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def sub(n, ids):
    return n[:, ids] if n.ndim == 3 else n[ids]


def shade(n, l):
    return np.einsum("tgc,tc->tg", n, l) if n.ndim == 3 else l @ n.T


def compare(a, b):
    deg = np.rad2deg(np.arccos(np.clip(np.sum(unit(a) * unit(b), axis=1), -1, 1)))
    return dict(
        mean_deg=float(deg.mean()),
        median_deg=float(np.median(deg)),
        p90_deg=float(np.quantile(deg, 0.9)),
        dz=float(abs(a[:, 2].mean() - b[:, 2].mean())),
    )


def ols_score(n, y, w, l):
    """1-based奇数帧无约束OLS标定，偶数帧加权截断MAE；留出不优化方向。"""
    x = np.maximum(shade(n, l), 0)
    yy = np.nan_to_num(y)
    valid = np.isfinite(y) & (w > 0)
    cal = valid & (np.arange(len(y))[:, None] % 2 == 0)
    test = valid & ~cal
    ww = np.where(cal, w, 0)
    s = ww.sum(0)
    sx = (ww * x).sum(0)
    sy = (ww * yy).sum(0)
    xc = x - sx / np.maximum(s, 1e-12)
    yc = yy - sy / np.maximum(s, 1e-12)
    sxx = (ww * xc * xc).sum(0)
    sxy = (ww * xc * yc).sum(0)
    rho = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=sxx > 1e-12)
    b = (sy - rho * sx) / np.maximum(s, 1e-12)
    residual = x * rho + b - yy
    weights = np.where(test & (cal.sum(0)[None] >= 3) & (sxx[None] > 1e-12), w, 0)
    assert (weights.sum(1) > 0).all() if len(y) < 4 else (weights.sum(1) > 0).sum() >= len(y) // 2
    assert weights.sum() > 0
    return float((weights * np.minimum(abs(residual), 0.2)).sum() / weights.sum())


def voting(n, y, w, relative, kind, p):
    """每个调用仅用自身支撑点，白化水平票与自身terminator仰角。"""
    val = y if kind == "E1" else relative
    us = []
    counts = []
    for t in range(len(y)):
        nt = n[t] if n.ndim == 3 else n
        ok = np.isfinite(val[t]) & (w[t] > 0)
        if ok.sum() < 32:
            raise RuntimeError(f"第{t + 1}帧投票少于32点")
        wt = w[t, ok]
        nt = nt[ok]
        v = val[t, ok]
        sw = wt.sum()
        mn = (nt * wt[:, None]).sum(0) / sw
        mv = (v * wt).sum() / sw
        centered = nt[:, :2] - mn[:2]
        cov = (centered.T * wt) @ centered / sw + 0.05 * np.eye(2)
        high = v >= np.quantile(v, 1 - p)
        vec = np.linalg.solve(cov, (centered[high] * (wt[high] * np.maximum(v[high] - mv, 0))[:, None]).sum(0))
        if np.linalg.norm(vec) < 1e-12:
            raise RuntimeError("白化票退化")
        us.append(unit(vec))
        counts.append(int(high.sum()))
    u = np.asarray(us)
    if kind == "E2":
        u = unit(np.stack([u[max(0, t - 1) : min(len(u), t + 2)].mean(0) for t in range(len(u))]))
    nx = shade(n, np.column_stack([u, np.zeros(len(u))]))
    nz = n[..., 2] if n.ndim == 3 else np.broadcast_to(n[:, 2], y.shape)
    locus = (w > 0) & np.isfinite(relative) & (relative >= 0.10) & (relative <= 0.25) & (nx < -0.15) & (nz > 0.25)
    if locus.sum() < 1:
        raise RuntimeError("交界线支撑不足")
    cot = np.median((-nx / np.maximum(nz, 1e-12))[locus])
    z = float(np.clip(cot / np.sqrt(1 + cot * cot), 0.25, 0.90))
    l = np.column_stack([np.sqrt(1 - z * z) * u, np.full(len(u), z)])
    return l, dict(
        top=p, terminator_count=int(locus.sum()), terminator_cot=float(cot), z_est=z, vote_counts=counts
    )


def initial(n, y, w, relative, kind, scoredata=None):
    candidates = []
    for p in [0.10, 0.20, 0.30]:
        l, info = voting(n, y, w, relative, kind, p)
        sn, sy, sw = scoredata if scoredata is not None else (n, y, w)
        info["selection_mae"] = ols_score(sn, sy, sw, l)
        candidates.append((l, info))
    best = min(candidates, key=lambda c: (c[1]["selection_mae"], c[1]["top"]))
    return best[0], dict(selected=best[1], candidates=[c[1] for c in candidates])


def kkt(x, y, w):
    """严格执行预注册1e-6分母稳定项与三个非负KKT活跃分支。"""
    s = w.sum(0).clamp_min(1e-15)
    mx = (w * x).sum(0) / s
    my = (w * y).sum(0) / s
    xc = x - mx
    yc = y - my
    rho = (w * xc * yc).sum(0) / ((w * xc.square()).sum(0) + 1e-6)
    b = my - rho * mx
    rb = ((w * x * y).sum(0) / ((w * x.square()).sum(0) + 1e-6)).clamp_min(0)
    r = torch.where(rho <= 0, torch.zeros_like(rho), torch.where(b <= 0, rb, rho))
    bb = torch.where(rho <= 0, my.clamp_min(0), torch.where(b <= 0, torch.zeros_like(b), b))
    return r, bb


def fit_e3(n, y, w, init, out, label, steps=250):
    """E4 只使用 E3 的第一阶段，联合估计方位与共享仰角。"""
    dest = out / "runs" / label
    dest.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nt = torch.as_tensor(n, dtype=torch.float64, device=device)
    yt = torch.as_tensor(np.nan_to_num(y), dtype=torch.float64, device=device)
    ww = torch.as_tensor(np.where(np.isfinite(y), w, 0), dtype=torch.float64, device=device)
    rawu = torch.nn.Parameter(torch.as_tensor(unit(init[:, :2]), dtype=torch.float64, device=device).clone())
    z0 = float(init[:, 2].mean())
    rawz = torch.nn.Parameter(torch.tensor(np.log(z0 / (1 - z0)), dtype=torch.float64, device=device))
    hist = []
    stage = 1
    opt = torch.optim.Adam([rawu, rawz], lr=0.03)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        u = F.normalize(rawu, dim=1)
        z = torch.sigmoid(rawz)
        l = torch.cat([torch.sqrt(1 - z * z) * u, z.expand(len(u), 1)], 1)
        x = torch.relu(torch.einsum("tgc,tc->tg", nt, l) if nt.ndim == 3 else l @ nt.T)
        rho, b = kkt(x, yt, ww)
        res = x * rho + b - yt
        reg = 1e-5 * (rho.square().mean() + b.square().mean())
        loss = (ww * 0.5 * res.square()).sum() / ww.sum() + reg
        if not torch.isfinite(loss):
            raise RuntimeError("非有限loss")
        loss.backward()
        opt.step()
        if step == 150:
            for group in opt.param_groups:
                group["lr"] *= 0.3
        if step % 25 == 0 or step == 1:
            entry = dict(stage=stage, step=step, loss=float(loss.detach()), z=float(z.detach()))
            hist.append(entry)
            print(json.dumps(dict(run=label, **entry)), flush=True)
            write(
                out / "progress.json",
                dict(
                    pid=os.getpid(),
                    run=label,
                    **entry,
                    updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                ),
            )
    with torch.no_grad():
        u = F.normalize(rawu, dim=1)
        z = torch.sigmoid(rawz)
        end = torch.cat([torch.sqrt(1 - z * z) * u, z.expand(len(u), 1)], 1).cpu().numpy()
    np.savez_compressed(
        dest / f"stage{stage}_checkpoint.npz",
        direction=end,
        rawu=rawu.detach().cpu().numpy(),
        rawz=rawz.detach().cpu().numpy(),
    )
    write(dest / "history.json", hist)
    np.save(dest / "direction.npy", end)
    write(
        dest / "config.json",
        dict(
            balanced=False,
            delta=0.03,
            geo_smooth=0.0,
            steps=steps,
            stage2=False,
            device=device,
            dtype="float64",
            support_count=y.shape[1],
        ),
    )
    return end


def cameras(source, split):
    source = source.resolve()
    info = readCamerasFromTransforms(str(source), f"transforms_{split}.json", "images", False, no_bg=True)
    args = Namespace(resolution=2, data_device="cpu", load2gpu_on_the_fly=True)
    return cameraList_from_camInfos(info, 1, args)


def load(model, iteration):
    g = GaussianModel(3, no_binary_separation=False, fea_dim=1)
    g.load_ply(str(model / f"point_cloud/iteration_{iteration}/point_cloud.ply"), og_number_points=100000)
    g.active_sh_degree = 3
    return g


PIPE = Namespace(
    pbr_rasterizer_backend="lumimotion",
    compute_cov3D_python=False,
    convert_SHs_python=False,
    depth_ratio=1.0,
    debug=False,
)


def image(path, array):
    x = np.asarray(array)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=-1)
    cv2.imwrite(str(path), np.uint8(np.clip(x[..., ::-1], 0, 1) * 255))


def sample(value, grid):
    return F.grid_sample(value[None], grid[None, None], mode="bilinear", align_corners=False)[0, :, 0].T


@torch.no_grad()
def extract(source, model, iteration, out, limit):
    out.mkdir(parents=True, exist_ok=False)
    g = load(model, iteration)
    cams = cameras(source, "all")
    from scene.deform_model import DeformModel

    deformation = DeformModel(deform_type="mlp", is_blender=True, hyper_dim=1, pred_color=True)
    assert deformation.load_weights(str(model), iteration), "缺少冻结形变权重"
    deformation.deform.eval()
    frame_ids = [int(c.image_name_train_light.split("_")[-1]) for c in cams]
    assert frame_ids == list(range(1, 151)), "相机帧号必须逐个完整对应1..150"
    xyz = g.get_xyz
    rng = np.random.default_rng(1030)
    ids = np.sort(rng.choice(len(xyz), min(limit, len(xyz)), replace=False))
    ids = torch.as_tensor(ids, device="cuda")
    frame_normals = []
    frame_xyz = []
    obs = []
    diagnostics = []
    signvotes = torch.zeros(len(ids), device="cuda")
    signmass = torch.zeros_like(signvotes)
    for t, c in enumerate(cams):
        c.load2device()
        d = deformation.step(
            g.get_xyz,
            c.fid.unsqueeze(0).expand(len(g.get_xyz), -1),
            iteration=iteration,
            feature=g.get_binary_feature(),
            camera_center=c.camera_center,
        )
        r = render(
            c,
            g,
            PIPE,
            torch.zeros(3, device="cuda"),
            d["d_xyz"],
            d["d_rotation"],
            d["d_scaling"],
            d_opacity=d["d_opacity"],
            d_color=d["d_color"],
        )
        xyz = (g.get_xyz + d["d_xyz"])[ids]
        n = build_rotation(g.get_rotation_bias(d["d_rotation"]))[ids, :, 2]
        hom = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)
        frame_normals.append(n.cpu().numpy())
        frame_xyz.append(xyz.cpu().numpy())
        clip = hom @ c.full_proj_transform
        grid = clip[:, :2] / clip[:, 3:4]
        z = (hom @ c.world_view_transform)[:, 2]
        val = sample(c.original_image_train_light, grid)
        depth = sample(r["surf_depth"], grid)[:, 0]
        alpha = sample(r["rend_alpha"], grid)[:, 0]
        rn = F.normalize(sample(r["rend_normal"], grid), dim=1)
        sn = F.normalize(sample(r["surf_normal"], grid), dim=1)
        fg = c.gt_alpha_mask.cuda()
        interior = F.avg_pool2d(fg[None], 7, 1, 3)[0]
        fgval = sample(interior, grid)[:, 0]
        ray = F.normalize(c.camera_center[None] - xyz, dim=1)
        facing = (n * ray).sum(1)
        similarity = (n * rn).sum(1)
        depth_delta = (z - depth).abs()
        ok = (grid.abs().max(1).values < 0.98) & (z > 0) & (alpha > 0.95) & (fgval > 0.999)
        ok &= (depth_delta < (0.005 * z + 0.005)) & (similarity.abs() > 0.9) & (facing.abs() > 0.15)
        ok &= ((rn * sn).sum(1) > 0.8) & (val.max(1).values < 0.98) & (val.min(1).values > 0.002)
        confidence = (similarity.abs() * facing.abs()).clamp(0, 1)
        signvotes += torch.where(ok, similarity.sign() * confidence, torch.zeros_like(confidence))
        signmass += torch.where(ok, confidence, torch.zeros_like(confidence))
        index = torch.nonzero(ok).flatten()
        obs.append(
            dict(
                t=t,
                ids=index.cpu().numpy(),
                rgb=val[index].cpu().numpy(),
                sign=similarity[index].sign().cpu().numpy(),
                weight=confidence[index].cpu().numpy(),
                uv=grid[index].cpu().numpy(),
            )
        )
        diagnostics.append(
            dict(
                frame=t + 1,
                reliable=int(ok.sum()),
                projected=int((grid.abs().max(1).values < 1).sum()),
                depth_median=float(depth_delta[ok].median()) if ok.any() else None,
                normal_second_moment_eigenvalues=torch.linalg.eigvalsh(n[ok].T @ n[ok] / ok.sum()).cpu().tolist()
                if ok.sum() >= 3
                else None,
            )
        )
        if t in [0, 29, 59, 89, 119, 149]:
            pic = c.original_image_train_light.permute(1, 2, 0).cpu().numpy().copy()
            for uv in grid[index][:: max(1, len(index) // 1000)].cpu().numpy():
                xy = np.rint((uv + 1) * np.array([c.image_width, c.image_height]) / 2 - 0.5).astype(int)
                cv2.circle(pic, tuple(xy), 1, (0, 1, 0), -1)
            image(out / f"correspondence_{t + 1:04d}.png", pic)
            image(
                out / f"rgb_{t + 1:04d}.png",
                np.concatenate(
                    [
                        c.original_image_train_light.permute(1, 2, 0).cpu(),
                        r["render"].clamp(0, 1).permute(1, 2, 0).cpu(),
                    ],
                    axis=1,
                ),
            )
            image(
                out / f"normal_{t + 1:04d}.png",
                np.concatenate(
                    [
                        (F.normalize(r["rend_normal"], dim=0).permute(1, 2, 0).cpu() + 1) / 2,
                        (F.normalize(r["surf_normal"], dim=0).permute(1, 2, 0).cpu() + 1) / 2,
                    ],
                    axis=1,
                ),
            )
        c.load2device("cpu")
    signs = torch.where(signvotes >= 0, 1.0, -1.0).cpu().numpy()
    sign_consistency = (signvotes.abs() / signmass.clamp_min(1e-8)).cpu().numpy()
    intensity = np.full((150, len(ids)), np.nan, dtype=np.float32)
    weights = np.zeros_like(intensity)
    rgb = np.full((150, len(ids), 3), np.nan, dtype=np.float32)
    projection_uv = np.full((150, len(ids), 2), np.nan, dtype=np.float32)
    for o in obs:
        keep = (o["sign"] == signs[o["ids"]]) & (sign_consistency[o["ids"]] > 0.8)
        jj = o["ids"][keep]
        rr = o["rgb"][keep]
        linear = np.where(rr <= 0.04045, rr / 12.92, ((rr + 0.055) / 1.055) ** 2.4)
        intensity[o["t"], jj] = linear @ np.array([0.2126, 0.7152, 0.0722])
        weights[o["t"], jj] = o["weight"][keep]
        rgb[o["t"], jj] = rr
        projection_uv[o["t"], jj] = o["uv"][keep]
    normals = np.stack(frame_normals) * signs[None, :, None]
    np.savez_compressed(
        out / "observations.npz",
        frames=np.asarray(frame_ids),
        gaussian_ids=ids.cpu().numpy(),
        xyz=g.get_xyz[ids].cpu().numpy(),
        frame_xyz=np.stack(frame_xyz),
        normals=normals,
        intensity=intensity,
        weights=weights,
        rgb=rgb,
        projection_uv=projection_uv,
        sign_consistency=sign_consistency,
    )
    write(
        out / "extraction.json",
        dict(
            model=str(model),
            iteration=iteration,
            checkpoint_sha256=sha(model / f"point_cloud/iteration_{iteration}/point_cloud.ply"),
            direction_convention="surface_to_light",
            coordinate_system="world",
            gt_read=False,
            deform_enabled=True,
            normal_layout="frame,gaussian,xyz",
            stage1_frozen="PLY及MLP参数固定；若开启形变，逐帧确定性前向，不优化Stage1",
            sampling_seed=1030,
            max_gaussians=limit,
            gaussians=len(ids),
            observations=int(np.isfinite(intensity).sum()),
            rasterizer_provenance=native_module().provenance,
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            quantile_assumption="仅原RGB逆sRGB变换；不访问导出灯光及材质配置",
            per_frame=diagnostics,
        ),
    )
    print("对应提取完成", int(np.isfinite(intensity).sum()), flush=True)


TEST_FRAMES = list(range(10, 151, 10))
DEV_FRAMES = [i for i in range(61, 80) if i % 10]
FIT_FRAMES = sorted(set(range(1, 151)) - set(TEST_FRAMES) - set(DEV_FRAMES))

E_C = np.deg2rad(45.0)
E_MAX = np.deg2rad(40.0)  # 物理上半球广义带 [5°, 85°]，零数据集先验
LAM_REV = 0.1
LAM_A = [1e-2, 1e-1, 1.0]
LAM_E = [1e-2, 1e-1, 1.0, 10.0]
STEPS = 1000
LR_PHI = 0.01
LR_A = 0.05
DROPS = (600, 850)
BOOT = [120801, 120802]
OUTER = 200
OUTER_EXT = 400
LB_ITER = 20
WIN = 5
TC_STEPS = 4000
TC_LR = 3e-3
TC_OUTER = 60


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def elev(a):
    return E_C + E_MAX * torch.tanh(a)


def compose(u, e):
    return torch.cat([torch.cos(e)[:, None] * u, torch.sin(e)[:, None]], 1)


def dphi_of(phi):
    return phi[1:] - phi[:-1]


def penalties(phi, e, s):
    d = dphi_of(phi)
    de = e[1:] - e[:-1]
    return dict(
        a1=(d - d.mean()).square().mean(),
        a2=(d[1:] - d[:-1]).square().mean(),
        e1=de.square().mean(),
        e2=(de[1:] - de[:-1]).square().mean(),
        rev=torch.relu(-s * d).square().mean(),
    )


def orbit_sign(l):
    d = np.diff(np.unwrap(np.arctan2(l[:, 1], l[:, 0])))
    return 1.0 if d.sum() >= 0 else -1.0


def a_from_z(z):
    return float(np.arctanh(np.clip((np.arcsin(np.clip(z, -1.0, 1.0)) - E_C) / E_MAX, -0.9, 0.9)))


def ang_deg(l1, l2):
    return np.rad2deg(np.arccos(np.clip((l1 * l2).sum(1), -1.0, 1.0)))


def elev_deg(l):
    return np.rad2deg(np.arcsin(np.clip(l[:, 2], -1.0, 1.0)))


def traj_stats(l, s):
    phi = np.arctan2(l[:, 1], l[:, 0])
    d = np.angle(np.exp(1j * np.diff(phi)))
    e = elev_deg(l)
    return dict(
        saturation_frac=float((abs(e - 45.0) >= 38.0).mean()),
        reversal_count=int((s * d < 0).sum()),
        elev_min_deg=float(e.min()),
        elev_max_deg=float(e.max()),
        elev_std_deg=float(e.std()),
        max_dphi_dev_deg=float(np.rad2deg(abs(d - d.mean()).max())),
        max_delev_deg=float(abs(np.diff(e)).max()),
        mean_dphi_deg=float(np.rad2deg(d.mean())),
    )


def fit_traj(n, y, w, init, a0, lam_a, lam_e, out: Path, label: str, steps=STEPS):
    dest = out / "runs" / label
    dest.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nt = torch.as_tensor(n, dtype=torch.float64, device=device)
    yt = torch.as_tensor(np.nan_to_num(y), dtype=torch.float64, device=device)
    ww = torch.as_tensor(np.where(np.isfinite(y), w, 0.0), dtype=torch.float64, device=device)
    phi0 = np.unwrap(np.arctan2(init[:, 1], init[:, 0]))
    s = orbit_sign(init)
    if abs(np.diff(phi0).sum()) < np.pi:
        raise RuntimeError(f"环绕先验不成立：|sum dphi|={abs(np.diff(phi0).sum())}")
    phi = torch.nn.Parameter(torch.as_tensor(phi0, dtype=torch.float64, device=device).clone())
    a = torch.nn.Parameter(
        torch.as_tensor(np.broadcast_to(a0, (len(init),)).copy(), dtype=torch.float64, device=device)
    )

    def objective(phi_=None, a_=None):
        phi_ = phi if phi_ is None else phi_
        a_ = a if a_ is None else a_
        e = elev(a_)
        u = torch.stack([torch.cos(phi_), torch.sin(phi_)], 1)
        l = compose(u, e)
        x = torch.relu(torch.einsum("tgc,tc->tg", nt, l) if nt.ndim == 3 else l @ nt.T)
        rho, b = kkt(x, yt, ww)
        res = x * rho + b - yt
        data = (ww * 0.5 * res.square()).sum() / ww.sum() + 1e-5 * (rho.square().mean() + b.square().mean())
        p = penalties(phi_, e, s)
        return data + lam_a * (p["a1"] + p["a2"]) + lam_e * (p["e1"] + p["e2"]) + LAM_REV * p["rev"], data, p, e

    def direction(phi_=None, a_=None):
        phi_ = phi if phi_ is None else phi_
        a_ = a if a_ is None else a_
        with torch.no_grad():
            return compose(torch.stack([torch.cos(phi_), torch.sin(phi_)], 1), elev(a_)).cpu().numpy()

    T_ = len(init)
    D1 = torch.diff(torch.eye(T_, dtype=torch.float64, device=device), dim=0)
    D2 = torch.diff(D1, dim=0) if T_ > 2 else D1

    def precond(lam, w_):
        L2 = lam / (T_ * 1e-4 * w_)
        M = torch.eye(T_, dtype=torch.float64, device=device) + L2 * D1.T @ D1 + (L2**2) * D2.T @ D2
        ev, U = torch.linalg.eigh(M)
        return U @ torch.diag(ev.rsqrt()) @ U.T

    Pphi = precond(lam_a, 0.5)
    Pa = precond(lam_e, 1.0)

    def state():
        return phi.detach().clone(), a.detach().clone()

    def restore(st):
        with torch.no_grad():
            phi.copy_(st[0])
            a.copy_(st[1])

    hist = []
    opt = torch.optim.Adam([dict(params=[phi], lr=LR_PHI), dict(params=[a], lr=LR_A)])
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, data, p, e = objective()
        if not torch.isfinite(loss):
            raise RuntimeError("非有限 loss (Adam)")
        loss.backward()
        opt.step()
        if step in DROPS:
            for g in opt.param_groups:
                g["lr"] *= 0.3
        if step % 200 == 0 or step == 1:
            hist.append(
                dict(
                    stage="TA",
                    step=step,
                    loss=float(loss.detach()),
                    data=float(data.detach()),
                    e_min_deg=float(torch.rad2deg(e.min())),
                    e_max_deg=float(torch.rad2deg(e.max())),
                )
            )

    def run_lbfgs(max_outer, start=0):
        x0p = phi.detach().clone()
        x0a = a.detach().clone()
        qp = torch.nn.Parameter(torch.zeros_like(x0p))
        qa = torch.nn.Parameter(torch.zeros_like(x0a))
        lb = torch.optim.LBFGS(
            [qp, qa],
            lr=1,
            history_size=50,
            line_search_fn="strong_wolfe",
            max_iter=LB_ITER,
            tolerance_grad=1e-12,
            tolerance_change=1e-15,
        )
        eff = lambda: (x0p + Pphi @ qp, x0a + Pa @ qa)

        def closure():
            lb.zero_grad()
            l = objective(*eff())[0]
            l.backward()
            return l

        trace, dirs = [], []

        def sync():
            with torch.no_grad():
                pe, ae = eff()
                phi.copy_(pe)
                a.copy_(ae)

        for k in range(start, max_outer):
            lb.step(closure)
            with torch.no_grad():
                pe, ae = eff()
                l = objective(pe, ae)[0]
            if not torch.isfinite(l):
                raise FloatingPointError("非有限 loss (LBFGS)")
            trace.append(float(l))
            dirs.append(direction(pe, ae))
            if len(trace) > WIN:
                rel = abs(trace[-1 - WIN] - trace[-1]) / max(abs(trace[-1 - WIN]), 1e-12)
                mx = float(ang_deg(dirs[-1 - WIN], dirs[-1]).max())
                if rel < 1e-9 and mx < 0.005:
                    sync()
                    return trace, dirs, True, rel, mx
        sync()
        rel = abs(trace[-1 - WIN] - trace[-1]) / max(abs(trace[-1 - WIN]), 1e-12)
        mx = float(ang_deg(dirs[-1 - WIN], dirs[-1]).max())
        return trace, dirs, False, rel, mx

    def probe():
        base = direction()
        st = state()
        lb0 = float(objective()[0].detach())
        o = torch.optim.Adam([dict(params=[phi], lr=1e-4), dict(params=[a], lr=1e-3)])
        for _ in range(300):
            o.zero_grad()
            l = objective()[0]
            l.backward()
            o.step()
        d1 = direction()
        l1 = float(objective()[0].detach())
        disp = float(ang_deg(base, d1).max())
        drop = (lb0 - l1) / max(abs(lb0), 1e-12)
        restore(st)
        return disp, drop

    cert = dict(path="lbfgs")
    try:
        trace, dirs, ok, rel, mx = run_lbfgs(OUTER)
        ext = False
        if not ok:
            ext = True
            t2, d2, ok, rel, mx = run_lbfgs(OUTER_EXT, len(trace))
            trace += t2
        disp, drop = probe()
        cert.update(
            C1_rel=rel,
            C1_ok=bool(rel < 1e-9),
            C2_max_deg=mx,
            C2_ok=bool(mx < 0.005),
            extended=ext,
            outer_iters=len(trace),
            C3_disp_deg=disp,
            C3_drop=drop,
            C3_ok=bool(disp < 0.1 and drop < 1e-4),
        )
        cert["converged"] = bool(cert["C1_ok"] and cert["C2_ok"] and cert["C3_ok"])
        if not cert["converged"]:
            pre = dict(cert)
            x0p = phi.detach().clone()
            x0a = a.detach().clone()
            qp = torch.nn.Parameter(torch.zeros_like(x0p))
            qa = torch.nn.Parameter(torch.zeros_like(x0a))
            oc = torch.optim.Adam([qp, qa], lr=TC_LR)
            sc = torch.optim.lr_scheduler.CosineAnnealingLR(oc, TC_STEPS, eta_min=0)
            for _ in range(TC_STEPS):
                oc.zero_grad()
                l = objective(x0p + Pphi @ qp, x0a + Pa @ qa)[0]
                if not torch.isfinite(l):
                    raise FloatingPointError("非有限 loss (LBFGS-TC)")
                l.backward()
                oc.step()
                sc.step()
            with torch.no_grad():
                phi.copy_(x0p + Pphi @ qp)
                a.copy_(x0a + Pa @ qa)
            t3, _, _, rel3, mx3 = run_lbfgs(TC_OUTER)
            trace += t3
            disp, drop = probe()
            cert = dict(
                path="lbfgs+TC",
                pre_TC=pre,
                C1_rel=rel3,
                C1_ok=bool(rel3 < 1e-9),
                C2_max_deg=mx3,
                C2_ok=bool(mx3 < 0.005),
                extended=ext,
                outer_iters=len(trace),
                C3_disp_deg=disp,
                C3_drop=drop,
                C3_ok=bool(disp < 0.1 and drop < 1e-4),
            )
            cert["converged"] = bool(cert["C1_ok"] and cert["C2_ok"] and cert["C3_ok"])
    except (FloatingPointError, RuntimeError) as exc:
        if "LBFGS" not in str(exc):
            raise
        restore(
            (
                torch.as_tensor(phi0, dtype=torch.float64, device=device),
                torch.as_tensor(np.broadcast_to(a0, (len(init),)).copy(), dtype=torch.float64, device=device),
            )
        )
        o = torch.optim.Adam([dict(params=[phi], lr=LR_PHI), dict(params=[a], lr=LR_A)])
        N = 4000 + steps
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(o, N, eta_min=0)
        fl = []
        for _ in range(N):
            o.zero_grad()
            l = objective()[0]
            l.backward()
            o.step()
            sched.step()
            fl.append(float(l.detach()))
        rel = abs(fl[-501] - fl[-1]) / max(abs(fl[-501]), 1e-12)
        disp, drop = probe()
        cert = dict(
            path="adam_fallback",
            reason=str(exc),
            C1_rel=rel,
            C3_disp_deg=disp,
            C3_drop=drop,
            converged=bool(rel < 1e-7 and disp < 0.1 and drop < 1e-4),
        )

    with torch.no_grad():
        loss, data, p, e = objective()
        end = direction()
        pp = {k: float(v) for k, v in p.items()}
    info = dict(penalties=pp, orbit_sign=s, final_loss=float(loss), certificate=cert, converged=cert["converged"])
    np.save(dest / "direction.npy", end)
    write(dest / "certificate.json", cert)
    return end, info


GATES = dict(
    G0=lambda r: r["converged"],
    G1=lambda r: r["split_mean_deg"] <= 3.5 and r["split_p90_deg"] <= 6.0,
    G2=lambda r: r["hilo_mean_deg"] <= 0.5,
    G3=lambda r: r["boot_mean_deg"] <= 2.0,
    G4=lambda r: r["body_heldout_mae"] <= 1.015 * r["E3_body_heldout_mae"],
    G5=lambda r: r["saturation_frac"] <= 0.2,
    G6=lambda r: r["reversal_count"] <= 2,
)


def select(rows):
    def pick(pool):
        if not pool:
            return None
        m = min(r["J"] for r in pool)
        tied = [r for r in pool if r["J"] <= m + 0.02]
        return min(tied, key=lambda r: (r["body_heldout_mae"], -r["lam_e"], -r["lam_a"], r["name"]))

    t1 = pick([r for r in rows if all(r["gates"].values())])
    if t1:
        return t1, "tier1"
    t2 = pick(
        [
            r
            for r in rows
            if all(r["gates"][g] for g in ["G0", "G1", "G3", "G4", "G5", "G6"])
            and r["hilo_mean_deg"] <= 0.5 * max(r["split_mean_deg"], 1.0)
        ]
    )
    if t2:
        return t2, "tier2_G2prime"
    # 广义回退：选满足收敛且 body_heldout_mae 优于 E3 的最小 J
    t3 = pick([r for r in rows if r["gates"]["G4"] and r["gates"]["G6"]])
    if t3:
        return t3, "tier3_best_G4_G6"
    return pick(rows), "tier4_min_J"


def write_direction_json(path: Path, frames, dirs: np.ndarray, meta: dict) -> str:
    payload = dict(
        coordinate_space="world",
        gt_directions_used=False,
        gt_read=False,
        **meta,
        frames={
            f"{f:04d}": dict(
                light_dir_world=[float(x) for x in (dirs[f - 1] / np.linalg.norm(dirs[f - 1]))],
                intensity=1.0,
                type="directional",
                source_type="SUN",
            )
            for f in sorted(frames)
        },
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def run_fit(obs_path: Path, out: Path, z_min: float, dataset: str):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(120801)
    np.random.seed(120801)
    t0 = time.time()

    d = np.load(obs_path)
    n = d["normals"].astype(np.float64)
    y = d["intensity"].astype(np.float64)
    w = d["weights"].astype(np.float64)
    xyz = d["xyz"]
    ids = d["gaussian_ids"]
    frames = d["frames"]
    assert np.array_equal(frames, np.arange(1, 151)) and y.shape == w.shape == (150, len(ids))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q20 = np.nanquantile(y, 0.2, axis=0)
        q95 = np.nanquantile(y, 0.95, axis=0)
    eligible = (np.isfinite(y).sum(0) >= 8) & (q95 - q20 > 0.015)
    mn = n.mean(0) if n.ndim == 3 else n
    body = (xyz[:, 2] >= z_min) & (abs(mn[:, 2]) <= 0.85)
    cells = np.floor(xyz * 20).astype(np.int64)
    hval = cells[:, 0] * 73856093 ^ cells[:, 1] * 19349663 ^ cells[:, 2] * 83492791
    held = (hval % 5) == 0
    fi = np.flatnonzero(eligible & body & ~held)
    vi = np.flatnonzero(eligible & body & held)
    allvi = np.flatnonzero(eligible & held)
    A = fi[(hval[fi] // 5) % 2 == 0]
    B = fi[(hval[fi] // 5) % 2 != 0]
    print(
        f"[stage2] support counts: eligible={eligible.sum()}, body={body.sum()}, fit={len(fi)}, val={len(vi)}, A={len(A)}, B={len(B)}",
        flush=True,
    )
    assert len(fi) >= 200 and len(vi) >= 40, (len(fi), len(vi))

    relative = np.clip((y - q20) / (q95 - q20 + 0.001), 0.0, 1.5)
    relative[:, ~eligible] = np.nan
    np.savez_compressed(
        out / "support.npz",
        body_fit=fi,
        body_val=vi,
        all_val=allvi,
        split_A=A,
        split_B=B,
        gaussian_ids=ids,
        hval=hval,
        body_mask=body,
    )
    scoredata = (sub(n, vi), y[:, vi], w[:, vi])
    results = {"E0": np.tile([0.0, 0.0, 1.0], (150, 1))}
    voteinfo = {}
    for k in ["E1", "E2"]:
        results[k], voteinfo[k] = initial(sub(n, fi), y[:, fi], w[:, fi], relative[:, fi], k, scoredata)
    results["E3"] = fit_e3(sub(n, fi), y[:, fi], w[:, fi], results["E2"], out, "E3")
    e3mae = ols_score(*scoredata, results["E3"])
    e2mae = ols_score(*scoredata, results["E2"])
    print(f"[stage2] E2_val_mae={e2mae:.5f} E3_val_mae={e3mae:.5f}", flush=True)

    supports = {"full": (fi, results["E3"])}
    for key, idx in [("A", A), ("B", B)]:
        init, _ = initial(sub(n, idx), y[:, idx], w[:, idx], relative[:, idx], "E2")
        supports[key] = (
            idx,
            fit_e3(sub(n, idx), y[:, idx], w[:, idx], init, out, f"stage1_{key}"),
        )
    for seed in BOOT:
        pick = np.random.default_rng(seed).choice(fi, len(fi), replace=True)
        init, _ = initial(sub(n, pick), y[:, pick], w[:, pick], relative[:, pick], "E2")
        supports[f"boot{seed}"] = (
            pick,
            fit_e3(sub(n, pick), y[:, pick], w[:, pick], init, out, f"stage1_boot{seed}"),
        )

    rows = []
    ends_all = {}
    for lam_a, lam_e in itertools.product(LAM_A, LAM_E):
        name = f"a{lam_a:.0e}_e{lam_e:.0e}"
        ends, infos = {}, {}
        for key, (idx, s1) in supports.items():
            ends[key], infos[key] = fit_traj(
                sub(n, idx),
                y[:, idx],
                w[:, idx],
                s1,
                a_from_z(s1[:, 2].mean()),
                lam_a,
                lam_e,
                out,
                f"{name}_{key}",
            )
        s1 = results["E3"]
        for key, a0 in [
            ("hi", a_from_z(math.sin(math.radians(70.0)))),
            ("lo", a_from_z(math.sin(math.radians(20.0)))),
        ]:
            ends[key], infos[key] = fit_traj(
                sub(n, fi), y[:, fi], w[:, fi], s1, a0, lam_a, lam_e, out, f"{name}_{key}"
            )
        full = ends["full"]
        sp = compare(ends["A"], ends["B"])
        hl = compare(ends["hi"], ends["lo"])
        row = dict(
            name=name,
            lam_a=lam_a,
            lam_e=lam_e,
            lam_rev=LAM_REV,
            split_mean_deg=sp["mean_deg"],
            split_median_deg=sp["median_deg"],
            split_p90_deg=sp["p90_deg"],
            split_el_mae_deg=float(abs(elev_deg(ends["A"]) - elev_deg(ends["B"])).mean()),
            hilo_mean_deg=hl["mean_deg"],
            boot_each_mean_deg=[compare(ends[f"boot{s}"], full)["mean_deg"] for s in BOOT],
            body_heldout_mae=ols_score(*scoredata, full),
            all_heldout_mae=ols_score(sub(n, allvi), y[:, allvi], w[:, allvi], full),
            E3_body_heldout_mae=e3mae,
            converged=all(v["converged"] for v in infos.values()),
            **traj_stats(full, infos["full"]["orbit_sign"]),
        )
        row["boot_mean_deg"] = float(np.mean(row["boot_each_mean_deg"]))
        row["J"] = (
            row["split_mean_deg"]
            + 0.5 * row["split_p90_deg"]
            + row["split_el_mae_deg"]
            + row["boot_mean_deg"]
            + row["hilo_mean_deg"]
        )
        row["gates"] = {g: bool(f(row)) for g, f in GATES.items()}
        row["all_gates"] = all(row["gates"].values())
        rows.append(row)
        ends_all[name] = ends
        np.savez_compressed(out / "runs" / f"{name}_ends.npz", **ends)
        print(
            f"[stage2] {name}: body_mae={row['body_heldout_mae']:.5f} split={row['split_mean_deg']:.2f} "
            f"hilo={row['hilo_mean_deg']:.2f} boot={row['boot_mean_deg']:.2f} el=[{row['elev_min_deg']:.1f},{row['elev_max_deg']:.1f}] "
            f"J={row['J']:.3f} gates={row['all_gates']}",
            flush=True,
        )

    selected, tier = select(rows)
    selected_name = selected["name"]
    results["E4"] = ends_all[selected_name]["full"].copy()
    for k, v in results.items():
        assert (
            v.shape == (150, 3) and np.isfinite(v).all() and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-9)
        )
    np.savez_compressed(out / "predictions.npz", frames=frames, **results)

    meta = dict(dataset=dataset, method=f"E4_wideband({selected_name})", selection_tier=tier)
    shas = dict(
        train=write_direction_json(
            out / "e4_train_directions.json", FIT_FRAMES, results["E4"], dict(meta, split="train_117")
        ),
        dev=write_direction_json(
            out / "e4_dev_directions.json", DEV_FRAMES, results["E4"], dict(meta, split="dev_18")
        ),
        test=write_direction_json(
            out / "e4_test_directions.json", TEST_FRAMES, results["E4"], dict(meta, split="test_15")
        ),
        all=write_direction_json(
            out / "e4_all_directions.json", range(1, 151), results["E4"], dict(meta, split="all_150")
        ),
    )

    # 诊断图（无 GT）
    ends = ends_all[selected_name]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"Hotdog Stage2 E4 Wideband ({selected_name}, {tier})")
    for k in ["E1", "E2", "E3", "E4"]:
        ll = results[k]
        axs[0, 0].plot(np.rad2deg(np.unwrap(np.arctan2(ll[:, 1], ll[:, 0]))), label=k)
        axs[0, 1].plot(elev_deg(ll), label=k)
    for k in ["A", "B", "hi", "lo"]:
        axs[1, 0].plot(np.rad2deg(np.unwrap(np.arctan2(ends[k][:, 1], ends[k][:, 0]))), label=k)
        axs[1, 1].plot(elev_deg(ends[k]), label=k)
    for ax in axs.flat:
        ax.legend()
        ax.grid(alpha=0.25)
        ax.set_xlabel("Frame index")
    axs[0, 0].set_ylabel("Unwrapped Azimuth (deg)")
    axs[0, 1].set_ylabel("Elevation (deg)")
    axs[1, 0].set_ylabel("Split/HiLo Azimuth (deg)")
    axs[1, 1].set_ylabel("Split/HiLo Elevation (deg)")
    fig.tight_layout()
    fig.savefig(out / "01_stage2_trajectories_nogt.png", dpi=150)
    plt.close(fig)

    summary = dict(
        status="STAGE2_E4_FROZEN",
        gt_read=False,
        selected=selected_name,
        selection_tier=tier,
        selected_row=selected,
        elevation_band_deg=[5.0, 85.0],
        z_min=z_min,
        support_counts=dict(
            eligible=int(eligible.sum()), body=int(body.sum()), fit=len(fi), val=len(vi), A=len(A), B=len(B)
        ),
        photometric_val_mae={k: ols_score(*scoredata, l) for k, l in results.items() if k != "E0"},
        candidates=rows,
        directions_sha256=shas,
        predictions_sha256=sha256_file(out / "predictions.npz"),
        observations_sha256=sha256_file(obs_path),
        wall_seconds=time.time() - t0,
    )
    write(out / "stage2_summary_nogt.json", summary)
    print(f"[stage2] DONE selected={selected_name} ({tier}) wall={summary['wall_seconds']:.1f}s", flush=True)
