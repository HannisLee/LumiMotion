"""每步独立的射线采样和混合光镜面项。"""

import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
from gaussian_renderer.render_ir import GGX_specular
from utils.light_utils import latlong_to_cubemap, cubemap_mip
from scene import renderutils as ru


def build_linear_mips(env):
    """与 EnvLight.build_mips 相同的金字塔，但在线性辐亮度上预滤波（保留梯度）。"""
    base_lin = env.activation(env.base)
    cube = latlong_to_cubemap(base_lin, [env.max_res, env.max_res], env.device)
    spec = [cube]
    while spec[-1].shape[1] > env.min_res:
        spec.append(cubemap_mip.apply(spec[-1]))
    n = len(spec)
    for i in range(n - 1):
        r = (i / max(n - 2, 1)) * (env.max_roughness - env.min_roughness) + env.min_roughness
        spec[i] = ru.specular_cubemap(spec[i], r, 0.99)
    spec[-1] = ru.specular_cubemap(spec[-1], 1.0, 0.99)
    return spec


def lookup(env, spec, l, rough):
    l = l.reshape(1, 1, -1, 3)
    if env.transform is not None:
        l = l @ env.transform.T
    rough = rough.reshape(1, 1, -1, 1)
    lo, hi, n = env.min_roughness, env.max_roughness, len(spec)
    mip = torch.where(
        rough < hi,
        (rough.clamp(lo, hi) - lo) / (hi - lo) * (n - 2),
        (rough.clamp(hi, 1.0) - hi) / (1.0 - hi) + n - 2,
    )
    out = dr.texture(
        spec[0][None],
        l.contiguous(),
        mip=[m[None] for m in spec[1:]],
        mip_level_bias=mip[..., 0].contiguous(),
        filter_mode="linear-mipmap-linear",
        boundary_mode="cube",
    )
    return out.reshape(-1, 3).clamp_min(0.0)


def splitsum_specular(roughness, normals, viewdirs, pc, env, spec):
    n = F.normalize(normals, dim=-1)
    v = F.normalize(viewdirs, dim=-1)
    nov = (n * v).sum(-1, keepdim=True)
    refl = F.normalize(2.0 * nov * n - v, dim=-1)
    r = roughness[..., :1]  # 渲染器传入 3 通道重复粗糙度
    uv = torch.cat([nov.clamp(0, 1), r.clamp(0, 1)], -1)
    fg = dr.texture(
        pc.FG_LUT, uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear", boundary_mode="clamp"
    ).reshape(-1, 2)
    return lookup(env, spec, refl, r) * (0.04 * fg[:, 0:1] + fg[:, 1:2])


class Shading:
    def __init__(self, env, args):
        self.spec = build_linear_mips(env)
        self.floor = args.ggx_r_floor
        self.detach = args.env_rough_detach

    def ggx(self, normals, viewdirs, incident, roughness, fresnel):
        return GGX_specular(
            normals, viewdirs, incident, roughness.clamp_min(self.floor), fresnel, denominator_min=1e-12
        )

    def environment(self, roughness, normals, viewdirs, pc, env):
        return splitsum_specular(roughness, normals, viewdirs, pc, env, self.spec)
