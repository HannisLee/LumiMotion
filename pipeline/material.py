"""粗糙度、旋转与法线一致性。"""

import torch
import torch.nn.functional as F


def setup_material(g, args):
    with torch.no_grad():
        g._roughness.copy_(g.inverse_roughness_activation(torch.full_like(g._roughness, float(args.rough_init))))
    # E2 联合训练从第一步起只放开旋转，跨预热边界时清空几何梯度。
    g._xyz.requires_grad_(False)
    g._rotation.requires_grad_(True)
    for group in g.optimizer.param_groups:
        if group["name"] == "roughness":
            group["lr"] *= args.rough_lr_mult
        elif group["name"] == "rotation":
            group["lr"] = args.rot_lr
        elif group["name"] == "xyz":
            group["lr"] = 0.0


def compute_normal_depth_loss(pkg: dict) -> torch.Tensor:
    """2DGS 渲染法线与深度法线一致性 mean(1 - n_rend·n_depth)，在 Alpha>0.5 内部区域计算。"""
    rn = pkg["rend_normal"]
    sn = pkg["surf_normal"]
    alpha = pkg["rend_alpha"]
    valid = (
        (alpha.detach() > 0.5)
        & (rn.detach().norm(dim=0, keepdim=True) > 1e-6)
        & (sn.detach().norm(dim=0, keepdim=True) > 1e-6)
    )
    # 3×3 腐蚀排除前景边界处深度有限差分混入背景深度 0 产生的伪法线（对齐原生 pbr_geometry.py）
    valid = (F.avg_pool2d(valid.float()[None], 3, stride=1, padding=1)[0] >= 1.0).detach()
    n_rend = F.normalize(rn, dim=0)
    n_depth = F.normalize(sn, dim=0)
    dot = (n_rend * n_depth).sum(dim=0, keepdim=True).clamp(-1.0, 1.0)
    return ((1.0 - dot) * valid).sum() / valid.sum().clamp_min(1.0)


@torch.no_grad()
def knn_scale(xyz: torch.Tensor, floor_quantile=0.10):
    """B00 源点 3-NN 均方距离开方（simple_knn.distCUDA2），以全点 P10 为下限，避免重合点除零。"""
    from simple_knn._C import distCUDA2

    d = distCUDA2(xyz.detach().float().contiguous()).clamp_min(1e-14).sqrt()
    floor = torch.quantile(d[torch.randperm(len(d), device=d.device)[: min(len(d), 200000)]], floor_quantile)
    return d.clamp_min(floor), float(floor)
