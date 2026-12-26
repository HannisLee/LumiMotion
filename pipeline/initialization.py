"""hotdog 静态联合搜索初值与四元数往返校验。"""

import hashlib
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """将四元数 [w, x, y, z] (..., 4) 转为旋转矩阵 (..., 3, 3)，第 3 列为 2DGS 法线。"""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def log_map_to_tangent(
    n: torch.Tensor,
    t1: torch.Tensor,
    t2: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """球面逆指数映射 Log_n(target) -> (..., 2) 切平面坐标 (u1, u2)（弧度）。
    使用 atan2(sin_a, cos_a) 保证小角度 float32 机器精度。
    """
    n_u = F.normalize(n, dim=-1)
    tgt = F.normalize(target, dim=-1)
    cos_a = (n_u * tgt).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    proj = tgt - cos_a * n_u
    proj_norm = torch.linalg.norm(proj, dim=-1, keepdim=True)
    ang = torch.atan2(proj_norm, cos_a)
    dir_u = torch.where(proj_norm > 1e-7, proj / proj_norm.clamp_min(1e-12), torch.zeros_like(proj))
    u1 = (dir_u * t1).sum(dim=-1) * ang[..., 0]
    u2 = (dir_u * t2).sum(dim=-1) * ang[..., 0]
    return torch.stack((u1, u2), dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """四元数哈密顿乘积 [w, x, y, z]，支持广播。"""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """四元数共轭 [w, -x, -y, -z]。"""
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def local_tangent_swing_quat(u_rad: torch.Tensor) -> torch.Tensor:
    """由搜索切平面偏移 u_rad (..., 2)，
    构造高斯局部坐标系下的纯摆动（zero-twist swing）右乘单位四元数 δq_loc：
      - 旋转轴完全位于局部切平面（z 分量严格为 0，零绕法线扭转）；
      - R(q ⊗ δq_loc) 的第 3 列严格等于偏移后法线，且第 1、2 列沿最短测地线平行移动。
    """
    u1 = u_rad[..., 0]
    u2 = u_rad[..., 1]
    rho2 = u1 * u1 + u2 * u2
    rho = torch.sqrt(rho2.clamp_min(0.0))
    half = 0.5 * rho
    # sin(rho/2) / rho = 0.5 * sinc(rho/2)
    half_sinc = torch.where(rho > 1e-4, torch.sin(half) / rho.clamp_min(1e-12), 0.5 - rho2 / 48.0)
    w = torch.cos(half)
    qx = -u2 * half_sinc
    qy = u1 * half_sinc
    qz = torch.zeros_like(w)
    return F.normalize(torch.stack((w, qx, qy, qz), dim=-1), dim=-1)


def swing_rotate_quat_to_normal(
    q_orig: torch.Tensor,
    n_target: torch.Tensor,
) -> torch.Tensor:
    """静态最小摆动旋转：只将 q_orig 的法线（第 3 列）转到目标单位法线 n_target，
    严格保留切向朝向（零绕法线扭转），并可保持原始四元数范数 ||q_orig||。
    自动对齐双面法线符号（若 n_orig · n_target < 0，目标取 -n_target 使旋转角 <= 90°）。
    """
    orig_norm = torch.linalg.norm(q_orig, dim=-1, keepdim=True).clamp_min(1e-8)
    q_unit = q_orig / orig_norm
    R = quat_to_rotmat(q_unit)  # (..., 3, 3)
    t1 = R[..., :, 0]
    t2 = R[..., :, 1]
    n0 = R[..., :, 2]

    nt = F.normalize(n_target, dim=-1)
    # 2DGS 双面法线对齐至同半球，防止 180° 翻转破坏切向
    nt = nt * torch.where((n0 * nt).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    u_loc = log_map_to_tangent(n0, t1, t2, nt)
    dq = local_tangent_swing_quat(u_loc)
    q_new = F.normalize(quat_mul(q_unit, dq), dim=-1)
    # 保持四元数符号连续
    q_new = q_new * torch.where((q_new * q_unit).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    q_new = q_new * orig_norm
    return q_new


def unit_angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """精确计算两单位向量的夹角（度），采用 2*atan2(||a-b||, ||a+b||) 避免小角度 arccos 精度损失。"""
    au = F.normalize(a, dim=-1)
    bu = F.normalize(b, dim=-1)
    return torch.rad2deg(2.0 * torch.atan2(torch.linalg.norm(au - bu, dim=-1), torch.linalg.norm(au + bu, dim=-1)))


def measure_swing_twist_deg(q_before: torch.Tensor, q_after: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """分解相对局部旋转 δq = q_before^{-1} ⊗ q_after = δq_swing ⊗ δq_twist，
    返回 (normal_angle_deg, twist_angle_deg) 用于验证“只改法线、保留切向朝向”。
    """
    qb = F.normalize(q_before, dim=-1)
    qa = F.normalize(q_after, dim=-1)
    dq = quat_mul(quat_conj(qb), qa)
    dq = dq * torch.where(dq[..., 0:1] >= 0.0, 1.0, -1.0)
    # 绕局部 z 轴（法线）的 twist 分量：tan(twist/2) = |z| / |w|
    twist_deg = torch.rad2deg(2.0 * torch.atan2(dq[..., 3].abs(), dq[..., 0].abs().clamp_min(1e-12)))

    Rb = quat_to_rotmat(qb)
    Ra = quat_to_rotmat(qa)
    nb = Rb[..., :, 2]
    na = Ra[..., :, 2]
    norm_deg = unit_angle_deg(nb, na)
    return norm_deg, twist_deg


@torch.no_grad()
def apply_joint_init(trainer, args):
    t0 = time.time()
    npz_path = Path(args.joint_init_npz).resolve()
    with np.load(npz_path) as npz:
        for req_k in ("r_final", "n_final", "accept", "u_final_rad", "flip_sign", "q_canon_orig"):
            if req_k not in npz.files:
                raise KeyError(f"{npz_path} 缺少必需字段 {req_k}，现有: {npz.files}")

        r_arr = np.asarray(npz["r_final"], dtype=np.float32).reshape(-1)
        n_final_arr = np.asarray(npz["n_final"], dtype=np.float32).reshape(-1, 3)
        accept_arr = np.asarray(npz["accept"], dtype=bool).reshape(-1)
        u_final_arr = np.asarray(npz["u_final_rad"], dtype=np.float32).reshape(-1, 2)
        is_dyn_npz = bool(int(npz["is_dynamic"].reshape(-1)[0])) if "is_dynamic" in npz.files else False
    if is_dyn_npz:
        raise ValueError("仅支持静态联合初值")

    if len(r_arr) != trainer.N:
        raise ValueError(f"点数不匹配: npz={len(r_arr)} vs model N={trainer.N}")
    assert np.isfinite(r_arr).all() and np.isfinite(n_final_arr).all() and np.isfinite(u_final_arr).all()

    g = trainer.gaussians
    dev = g._roughness.device

    # 1. 粗糙度初始化 + logit 往返校验
    r_clamped = np.clip(r_arr, float(args.rough_init_clamp_min), float(args.rough_init_clamp_max))
    r_t = torch.from_numpy(r_clamped).to(device=dev, dtype=g._roughness.dtype).reshape_as(g._roughness.data)
    g._roughness.data.copy_(g.inverse_roughness_activation(r_t))
    r_check = g.get_rough.detach().reshape(-1).cpu().numpy()
    rough_rt_err = float(np.abs(r_check - r_clamped).max())
    assert rough_rt_err < 1e-5, f"roughness logit 往返误差过大: {rough_rt_err}"

    # 2. 法线初始化（只改法线方向，保留切向朝向）
    q_load_before = g._rotation.detach().clone()
    u_final_t = torch.from_numpy(u_final_arr).to(device=dev, dtype=torch.float32)
    accept_t = torch.from_numpy(accept_arr).to(device=dev, dtype=torch.bool)
    moved_t = accept_t & (torch.linalg.norm(u_final_t, dim=-1) > 1e-6)
    n_moved = int(moved_t.sum().item())

    normal_rt_stats = dict(enabled=True, is_dynamic=False, n_accept=int(accept_arr.sum()), n_moved=n_moved)
    if n_moved > 0:
        moved_idx = torch.where(moved_t)[0]
        # 静态场景：将当前加载模型的旋转做纯摆动对齐到目标世界法线 n_final
        n_tgt = torch.from_numpy(n_final_arr).to(device=dev, dtype=torch.float32)[moved_idx]
        q_old_sub = q_load_before[moved_idx].to(torch.float32)
        q_new_sub = swing_rotate_quat_to_normal(q_old_sub, n_tgt)
        g._rotation.data[moved_idx] = q_new_sub.to(dtype=g._rotation.dtype)

        # 静态往返测试
        q_after_sub = g._rotation.detach()[moved_idx].to(torch.float32)
        n_after = quat_to_rotmat(q_after_sub)[:, :, 2]
        # 与对齐半球后的目标法线比对
        n_old = quat_to_rotmat(q_old_sub)[:, :, 2]
        n_tgt_aligned = F.normalize(n_tgt, dim=-1)
        n_tgt_aligned = n_tgt_aligned * torch.where(
            (n_old * n_tgt_aligned).sum(-1, keepdim=True) >= 0.0, 1.0, -1.0
        )
        rt_norm_deg = unit_angle_deg(n_after, n_tgt_aligned)
        applied_deg, rt_twist_deg = measure_swing_twist_deg(q_old_sub, q_after_sub)
        norm_rel = ((q_after_sub.norm(dim=-1) - q_old_sub.norm(dim=-1)).abs() / q_old_sub.norm(dim=-1)).max()

        normal_rt_stats.update(
            dict(
                applied_normal_delta_deg_p50=float(torch.quantile(applied_deg, 0.5).item()),
                applied_normal_delta_deg_p90=float(torch.quantile(applied_deg, 0.9).item()),
                roundtrip_normal_err_deg_p50=float(torch.quantile(rt_norm_deg, 0.5).item()),
                roundtrip_normal_err_deg_p90=float(torch.quantile(rt_norm_deg, 0.9).item()),
                roundtrip_normal_err_deg_max=float(rt_norm_deg.max().item()),
                roundtrip_twist_deg_p50=float(torch.quantile(rt_twist_deg, 0.5).item()),
                roundtrip_twist_deg_max=float(rt_twist_deg.max().item()),
                q_norm_rel_diff_max=float(norm_rel.item()),
                roundtrip_passed=bool(
                    float(rt_norm_deg.max().item()) < 0.05 and float(rt_twist_deg.max().item()) < 0.05
                ),
            )
        )
        assert normal_rt_stats["roundtrip_passed"], f"静态法线往返测试失败: {normal_rt_stats}"

    setup = dict(
        tag=args.joint_tag,
        joint_base="r17",
        joint_init_npz=str(npz_path),
        joint_init_npz_sha256=_sha256_file(npz_path),
        clamp_range=[float(args.rough_init_clamp_min), float(args.rough_init_clamp_max)],
        n_gaussians=int(trainer.N),
        rough_init_mean=float(r_check.mean()),
        rough_init_p10_p50_p90=[float(x) for x in np.percentile(r_check, [10, 50, 90])],
        rough_init_lt035=float((r_check < 0.35).mean()),
        rough_roundtrip_err_max=rough_rt_err,
        normal_init=normal_rt_stats,
        init_wall_seconds=time.time() - t0,
        gt_read=False,
    )
    Path(args.model_path, "joint_init_setup.json").write_text(
        json.dumps(setup, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[joint_init] setup " + json.dumps(setup, ensure_ascii=False), flush=True)
