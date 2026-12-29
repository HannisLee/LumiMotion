"""每步独立的射线采样和混合光镜面项。"""

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import nvdiffrast.torch as dr
from gaussian_renderer.render_ir import GGX_specular
from utils.light_utils import latlong_to_cubemap, cubemap_mip
from scene import renderutils as ru

from .config import SUN_DEFAULTS
from .lighting import tangent_basis


def disk_directions(centers, radius_deg, samples):
    """单位灯向 [L,3] 周围的球冠。每个等立体角环带取一个点，方位按黄金角递进。"""
    u, v = tangent_basis(centers)
    i = torch.arange(samples, dtype=centers.dtype, device=centers.device)
    # dΩ = dφ d(1-cosθ)。用半角公式避免小半径时 1-cosθ 消减为零。
    height = 2 * math.sin(math.radians(radius_deg) / 2) ** 2
    h = ((i + 0.5) * (height / samples))[:, None]
    phi = (i * (math.pi * (3 - math.sqrt(5))))[:, None]
    radial = phi.cos() * u[:, None] + phi.sin() * v[:, None]
    return (1 - h) * centers[:, None] + (h * (2 - h)).sqrt() * radial


def disk_directions_per_ray(centers, radius_rad, samples):
    """逐着色点、逐灯的球冠采样方向。centers: [..., 3], radius_rad: [...] -> [..., samples, 3]。"""
    u, v = tangent_basis(centers)
    i = torch.arange(samples, dtype=centers.dtype, device=centers.device)
    height = 2.0 * torch.sin(radius_rad * 0.5).square()
    h = height[..., None] * ((i + 0.5) / samples)
    phi = i * (math.pi * (3.0 - math.sqrt(5.0)))
    radial = phi.cos()[:, None] * u[..., None, :] + phi.sin()[:, None] * v[..., None, :]
    sin_t = torch.where(h > 0.0, (h * (2.0 - h)).clamp_min(1e-24).sqrt(), torch.zeros_like(h))
    return (1.0 - h[..., None]) * centers[..., None, :] + sin_t[..., None] * radial


# 每块最多算多少个 法线 × 灯 × 采样点。分块只切法线，保留每个像素的归约顺序。
# 2^22 约占 360 MiB 显存；块太小会慢十倍以上。
DISK_PAIR_BUDGET = 2**22
# 逐像素方向的点光圆盘需要额外保存 [B, K*S, 3] 方向张量，采用更小块预算以控显存。
POINT_DISK_PAIR_BUDGET = 2**19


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
        self.radius = getattr(args, "sun_angular_radius_deg", SUN_DEFAULTS["sun_angular_radius_deg"])
        self.samples = getattr(args, "sun_disk_samples", SUN_DEFAULTS["sun_disk_samples"])

    def ggx(self, normals, viewdirs, incident, roughness, fresnel):
        return GGX_specular(
            normals, viewdirs, incident, roughness.clamp_min(self.floor), fresnel, denominator_min=1e-12
        )

    def sun_ggx(self, normals, viewdirs, incident, roughness, fresnel):
        if self.radius == 0:
            return self.ggx(normals, viewdirs, incident, roughness, fresnel)

        # 近似：只平均太阳的 GGX，漫反射、外部 cos 和 BVH 可见性仍用圆盘中心。
        # 渲染器将同一组单位灯向 expand 到每条射线，取一份即可，保留光向梯度。
        num_lights = incident.shape[1]
        dirs = disk_directions(incident[0], self.radius, self.samples).flatten(0, 1)
        chunk = max(1, DISK_PAIR_BUDGET // len(dirs))

        def average(n, v, r, lights):
            brdf = self.ggx(n, v, lights[None], r, fresnel)
            return brdf.unflatten(1, (num_lights, self.samples)).mean(2)

        if len(normals) <= chunk:
            return average(normals, viewdirs, roughness, dirs)
        parts = []
        for start in range(0, len(normals), chunk):
            sl = slice(start, start + chunk)
            args = normals[sl], viewdirs[sl], roughness[sl], dirs
            # 反传时按块重算，避免所有块的 GGX 中间量同时留在显存里。
            if torch.is_grad_enabled():
                parts.append(checkpoint(average, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                parts.append(average(*args))
        return torch.cat(parts)

    def point_ggx(self, normals, viewdirs, incident, radius_rad, roughness, fresnel):
        """逐像素方向与角半径的点光圆盘 GGX（分块并用 checkpoint 控显存）。"""
        if self.samples <= 1 or bool((radius_rad <= 0).all()):
            return self.ggx(normals, viewdirs, incident, roughness, fresnel)

        num_lights = incident.shape[1]
        chunk = max(1, POINT_DISK_PAIR_BUDGET // (num_lights * self.samples))

        def average(n, v, r, inc, rad):
            dirs = disk_directions_per_ray(inc, rad, self.samples).flatten(1, 2)
            brdf = self.ggx(n, v, dirs, r, fresnel)
            return brdf.unflatten(1, (num_lights, self.samples)).mean(2)

        if len(normals) <= chunk and not torch.is_grad_enabled():
            return average(normals, viewdirs, roughness, incident, radius_rad)
        parts = []
        for start in range(0, len(normals), chunk):
            sl = slice(start, start + chunk)
            args = normals[sl], viewdirs[sl], roughness[sl], incident[sl], radius_rad[sl]
            if torch.is_grad_enabled():
                parts.append(checkpoint(average, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                parts.append(average(*args))
        return torch.cat(parts)

    def environment(self, roughness, normals, viewdirs, pc, env):
        return splitsum_specular(roughness, normals, viewdirs, pc, env, self.spec)
