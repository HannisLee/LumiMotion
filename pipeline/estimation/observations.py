"""P2 估光使用的形变表面、全场景光源可见度与 TRAIN 对应关系。"""

import math
import numpy as np
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from scene import GaussianModel, DeformModel
from scene.stage2_photometric import DirectionalLightTable
from scripts.probe_dynamic_dl_selfcal import read_config
from utils.general_utils import build_rotation, build_scaling_rotation


class EffectiveSurface:
    """同一份当前形变同时用于光栅、法线和BVH，不丢弃XYZ输入导数。"""

    def __init__(self, pc, values):
        self.pc, self.values = pc, values

    def __getattr__(self, key):
        return getattr(self.pc, key)

    @property
    def get_xyz(self):
        return self.pc.get_xyz + self.values["d_xyz"]

    @property
    def get_rotation(self):
        return self.pc.get_rotation_bias(self.values["d_rotation"])

    def get_rotation_bias(self, bias=None):
        if bias is None or (isinstance(bias, (int, float)) and bias == 0):
            return self.get_rotation
        return F.normalize(self.get_rotation + bias, dim=-1)

    @property
    def get_scaling(self):
        return self.pc.get_scaling + self.values["d_scaling"]

    @property
    def get_opacity(self):
        value = self.values["d_opacity"]
        return self.pc.get_opacity + (0.0 if value is None else value)


def load_train_cameras(source, frame_ids=None):
    """先移除TRAIN核验的固定背景透射项，再AREA；保留物体环境照明。"""
    import cv2
    import numpy as np
    from scene.dataset_readers import readCamerasFromTransforms
    from utils.camera_utils import loadCam

    radiometry_path = Path(source).parent / "input_audit_v1/radiometry_v1.json"
    radiometry = json.loads(radiometry_path.read_text())
    assert radiometry["status"] == "PASS_TRAIN_FIXED_BACKGROUND" and not radiometry["gt_read"]
    assert (
        hashlib.sha256((Path(source) / "no_gt_manifest.json").read_bytes()).hexdigest()
        == radiometry["input_manifest_sha256"]
    )
    infos = readCamerasFromTransforms(str(source), "transforms_train.json", "images", False, no_bg=False)
    config = SimpleNamespace(resolution=2, data_device="cpu", load2gpu_on_the_fly=True)
    cameras = []
    for i, info in enumerate(infos):
        if frame_ids is not None and int(info.image_name_train_light.split("_")[-1]) not in frame_ids:
            continue
        camera = loadCam(config, i, info, 1.0)
        assert hasattr(info.image_train_light, "array"), "Stage2只接受登记的16位输入"
        rgb = info.image_train_light.array[..., :3]
        alpha = info.image_train_light.array[..., 3]
        linear = black_observation(rgb, alpha, radiometry["background_linear"])
        resized = cv2.resize(linear, (camera.image_width, camera.image_height), interpolation=cv2.INTER_AREA)
        camera.observed_linear = torch.from_numpy(resized.astype(np.float32)).permute(2, 0, 1)
        cameras.append(camera)
    return cameras


class FullDynamicVisibility:
    """每个调用重建完整当前几何；固定V近似梯度，不按点数/迭代误用跨时刻缓存。"""

    def __init__(self, bias):
        assert math.isfinite(bias) and bias > 0
        self.bias = bias
        self.build_count = 0

    @torch.no_grad()
    def build(self, geometry):
        xyz, scale, rotation, opacity = (
            geometry.get_xyz,
            geometry.get_scaling,
            geometry.get_rotation,
            geometry.get_opacity,
        )
        assert torch.isfinite(xyz).all() and torch.isfinite(rotation).all()
        assert torch.isfinite(scale).all() and (scale > 0).all()
        assert torch.isfinite(opacity).all() and (opacity >= 0).all() and (opacity <= 1).all()
        scale3 = torch.cat([scale, torch.full_like(scale[:, :1], 1e-6)], -1)
        transform = build_scaling_rotation(scale3, rotation)
        radius = (2 * (opacity.clamp_min(1e-12) / geometry.alpha_min).log().clamp_min(0)).sqrt()[:, None]
        vertices = radius * (geometry.unit_icosahedron_vertices[None] @ transform.transpose(-1, -2)) + xyz[:, None]
        faces = (
            geometry.unit_icosahedron_faces[None] + torch.arange(len(xyz), device=xyz.device)[:, None, None] * 12
        )
        ids = torch.arange(len(xyz), device=xyz.device)[:, None].expand(-1, faces.shape[1])
        assert torch.isfinite(vertices).all()
        geometry.gaussian_tracer.build_bvh(vertices.reshape(-1, 3), faces.reshape(-1, 3), ids.reshape(-1))
        self.geometry = geometry
        self.build_count += 1

    @torch.no_grad()
    def trace(self, points, directions):
        geometry = self.geometry
        if directions.ndim == 2:
            directions = directions[None].expand(len(points), -1, -1)
        directions = F.normalize(directions, dim=-1).contiguous()
        origins = (points[:, None] + directions * self.bias).contiguous()
        result = geometry.trace(
            origins,
            directions,
            features=torch.zeros(len(geometry.get_xyz), 4, device=points.device),
            xyz=geometry.get_xyz,
            scales=geometry.get_scaling,
            rotation=geometry.get_rotation,
            opacity=geometry.get_opacity,
            use_zeros=True,
        )
        visibility = (1 - result["alpha"]).clamp(0, 1)
        assert torch.isfinite(visibility).all()
        return visibility

    def __call__(self, geometry, directions):
        self.build(geometry)
        return self.trace(geometry.get_xyz, directions.detach())


def sh2_basis(n):
    """法线上的9项实SH；不接受视线或Gaussian ID。"""
    x, y, z = n.unbind(-1)
    return torch.stack(
        [
            torch.ones_like(x) * 0.28209479177387814,
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (3 * z * z - 1),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
        ],
        -1,
    )


class SharedRadiance(torch.nn.Module):
    def __init__(self, count, times, directions, initial_intensity, environment_scale, device="cuda"):
        super().__init__()
        assert 0.1 < initial_intensity < 20 and environment_scale > 0
        self.raw_rho = torch.nn.Parameter(torch.zeros(count, 3, device=device))
        self.register_buffer("gauge_support", torch.ones(count, dtype=torch.bool, device=device))
        self.raw_intensity = torch.nn.Parameter(
            torch.tensor(math.log((initial_intensity - 0.1) / (20 - initial_intensity)), device=device)
        )
        self.environment_coefficients = torch.nn.Parameter(torch.zeros(9, 3, device=device))
        self.register_buffer("environment_scale", torch.tensor(environment_scale, device=device))
        self.lights = DirectionalLightTable(times.to(device), directions.to(device), learned=False)


class DynamicSurfaceModel:
    def __init__(self, parent, iteration, lighting, stats):
        assert iteration == 35000
        self.parent, self.iteration = Path(parent), iteration
        self.cfg = read_config(self.parent / "cfg_args")
        self.pc = GaussianModel(
            self.cfg.sh_degree, no_binary_separation=self.cfg.no_binary_separation, fea_dim=self.cfg.hyper_dim
        )
        self.pc.load_ply(str(self.parent / f"point_cloud/iteration_{iteration}/point_cloud.ply"))
        self.pc.active_sh_degree = min(self.cfg.sh_degree, iteration // 1000)
        self.deform = DeformModel(
            deform_type=self.cfg.deform_type,
            is_blender=self.cfg.is_blender,
            hyper_dim=self.cfg.hyper_dim,
            pred_color=self.cfg.pred_color,
        )
        assert self.deform.load_weights(str(self.parent), iteration)
        self.deform.deform.eval()
        for value in vars(self.pc).values():
            if isinstance(value, torch.Tensor):
                value.requires_grad_(False)
        self.deform.deform.requires_grad_(False)
        self.pipe = SimpleNamespace(
            pbr_rasterizer_backend="lumimotion",
            compute_cov3D_python=False,
            convert_SHs_python=False,
            depth_ratio=0.0,
        )
        self.radiance = SharedRadiance(
            len(self.pc.get_xyz),
            lighting["times"],
            lighting["directions"],
            lighting["intensity"],
            math.pi * min(stats["mean_linear_luminance"], stats["q_base"]) / 0.5,
        )
        self.normal_sign = torch.ones(len(self.pc.get_xyz), 1, device="cuda")
        self.normal_sign_valid = torch.zeros(len(self.pc.get_xyz), dtype=torch.bool, device="cuda")
        with torch.no_grad():
            extent = (
                torch.quantile(self.pc.get_xyz, 0.99, dim=0) - torch.quantile(self.pc.get_xyz, 0.01, dim=0)
            ).norm()
        self.visibility = FullDynamicVisibility(float(extent) * 0.003)

    def effective(self, camera):
        values = self.deform.step(
            self.pc.get_xyz,
            camera.fid.reshape(1, 1).expand(len(self.pc.get_xyz), 1),
            iteration=35000,
            feature=self.pc.get_binary_feature(),
            camera_center=camera.camera_center,
            is_training=False,
        )
        return EffectiveSurface(
            self.pc, {k: values[k] for k in ("d_xyz", "d_rotation", "d_scaling", "d_opacity", "d_color")}
        )

    @torch.no_grad()
    def initialize_orientation(self, cameras):
        """相机可见时确定canonical轴符号，之后着色不按查询相机翻转。"""
        from gaussian_renderer import render

        score = torch.zeros_like(self.normal_sign[:, 0])
        count = torch.zeros_like(score)
        background = self.pc.get_xyz.new_zeros(3)
        for camera in cameras:
            camera.load2device()
            geometry = self.effective(camera)
            package = render(
                camera,
                geometry,
                self.pipe,
                background,
                0.0,
                0.0,
                0.0,
                override_color=torch.zeros_like(geometry.get_xyz),
            )
            points = torch.cat([geometry.get_xyz, torch.ones_like(geometry.get_xyz[:, :1])], -1)
            clip = points @ camera.full_proj_transform
            h, w = camera.image_height, camera.image_width
            projected = clip[:, :2] / clip[:, 3:].clamp_min(1e-8)
            u = ((projected[:, 0] + 1) * w / 2 - 0.5).round().long()
            v = ((projected[:, 1] + 1) * h / 2 - 0.5).round().long()
            inside = (clip[:, 3] > 0) & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
            depth = (points @ camera.world_view_transform)[:, 2]
            error = (depth - package["surf_depth"][0, v, u]).abs() / depth.clamp_min(1e-6)
            alpha = camera.gt_alpha_mask.cuda()[0]
            interior = -F.max_pool2d(-alpha[None, None], 3, stride=1, padding=1)[0, 0]
            valid = inside & (error < 0.01) & (interior[v, u] > 0.99) & (package["rend_alpha"][0, v, u] > 0.95)
            normal = build_rotation(geometry.get_rotation)[:, :, 2]
            cosine = (normal * F.normalize(camera.camera_center - geometry.get_xyz, dim=-1)).sum(-1)
            valid &= cosine.abs() > 0.1
            score += cosine * valid
            count += valid
            camera.load2device("cpu")
        self.normal_sign = torch.where(score[:, None] >= 0, 1.0, -1.0)
        self.normal_sign_valid = count > 0
        self.radiance.gauge_support.copy_(self.normal_sign_valid)
        assert self.normal_sign_valid.any(), "无法从TRAIN可见几何确定有向法线"
        return dict(
            visible_surfaces=int(self.normal_sign_valid.sum()),
            total_surfaces=len(score),
            flipped_surfaces=int((self.normal_sign < 0).sum()),
            unobserved_surfaces=int((count == 0).sum()),
            sign_is_query_camera_independent=True,
        )


def pick_surface_ids(model, maximum=2048, seed=1019):
    """固定canonical体素，每体素优先高opacity；动态/静态各半，不读取图像颜色。"""
    xyz = model.pc.get_xyz.detach().cpu().numpy()
    lower, upper = np.quantile(xyz, [0.001, 0.999], axis=0)
    cells = np.floor((xyz - lower) / np.maximum(upper - lower, 1e-6) * 63).clip(0, 63).astype(np.int64)
    keys = cells[:, 0] + 64 * cells[:, 1] + 4096 * cells[:, 2]
    opacity = model.pc.get_opacity[:, 0].detach().cpu().numpy()
    supported = model.normal_sign_valid.detach().cpu().numpy()
    order = np.argsort(-opacity, kind="stable")
    order = order[supported[order]]
    _, first = np.unique(keys[order], return_index=True)
    pool = order[first]
    gate = model.pc.get_binary_feature()[:, 0].detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    chosen = []
    for dynamic in (True, False):
        part = pool[(gate[pool] > 0.5) == dynamic]
        if len(part) > maximum // 2:
            part = rng.choice(part, maximum // 2, replace=False)
        chosen.extend(part.tolist())
    if len(chosen) < min(maximum, len(pool)):
        remaining = np.setdiff1d(pool, np.array(chosen, dtype=np.int64))
        take = min(maximum - len(chosen), len(remaining))
        chosen.extend(rng.choice(remaining, take, replace=False).tolist())
    assert chosen, "TRAIN可见canonical表面为空"
    return torch.tensor(sorted(chosen), device=model.pc.get_xyz.device, dtype=torch.long)


def sample_correspondences(model, camera, geometry, package, ids):
    """相机可见度仅用于对应；与光源BVH可见度独立。"""
    with torch.no_grad():
        xyz = geometry.get_xyz[ids]
        homogeneous = torch.cat([xyz, torch.ones_like(xyz[:, :1])], -1)
        clip = homogeneous @ camera.full_proj_transform
        h, w = camera.image_height, camera.image_width
        ndc = clip[:, :2] / clip[:, 3:].clamp_min(1e-8)
        u = ((ndc[:, 0] + 1) * w / 2 - 0.5).round().long()
        v = ((ndc[:, 1] + 1) * h / 2 - 0.5).round().long()
        inside = (clip[:, 3] > 0) & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
        u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
        depth = (homogeneous @ camera.world_view_transform)[:, 2]
        error = (depth - package["surf_depth"][0, v, u]).abs() / depth.clamp_min(1e-6)
        alpha = camera.gt_alpha_mask.cuda()[0]
        interior = -F.max_pool2d(-alpha[None, None], 3, stride=1, padding=1)[0, 0]
        normal = build_rotation(geometry.get_rotation)[ids, :, 2] * model.normal_sign[ids]
        rendered = F.normalize(package["rend_normal"][:, v, u].T, dim=-1)
        agreement = (normal * rendered).sum(-1)
        facing = (normal * F.normalize(camera.camera_center - xyz, dim=-1)).sum(-1)
        valid = inside & (error < 0.01) & (interior[v, u] > 0.99) & (package["rend_alpha"][0, v, u] > 0.95)
        valid &= (agreement > 0.8) & (facing > 0.1)
        before = int(valid.sum())
        good = torch.where(valid)[0].cpu().numpy()
        ranking = good[np.argsort(error[good].cpu().numpy(), kind="stable")]
        pixels = (v * w + u).cpu().numpy()
        _, unique = np.unique(pixels[ranking], return_index=True)
        valid.zero_()
        valid[torch.as_tensor(ranking[unique], device=ids.device)] = True
        observed = camera.observed_linear.to(ids.device)[:, v, u].T
        saturated = camera.observed_saturation_mask.to(ids.device)[:, v, u].T
        return dict(
            valid=valid,
            pixels=torch.stack([u, v], -1),
            depth_error=error,
            normal_agreement=agreement,
            facing=facing,
            world_normals=normal,
            observed=observed,
            saturated=saturated,
            before_unique=before,
        )


def transport_audit(model, camera, ids, geometry):
    """固定feature延拓的XYZ Jacobian与有限surfel弦；不把独立旋转头冒充它。"""
    with torch.enable_grad():
        xyz = model.pc.get_xyz[ids].detach().clone().requires_grad_(True)
        feature = model.pc.get_binary_feature()[ids].detach()
        time = camera.fid.reshape(1, 1).expand(len(ids), 1)
        values = model.deform.step(xyz, time, iteration=35000, feature=feature, camera_center=camera.camera_center)
        world = xyz + values["d_xyz"]
        jacobian = torch.stack(
            [torch.autograd.grad(world[:, k].sum(), xyz, retain_graph=k < 2)[0].detach() for k in range(3)], 1
        )
    with torch.no_grad():
        basis = build_rotation(model.pc.get_rotation)[ids]
        u = (jacobian @ basis[:, :, 0, None]).squeeze(-1)
        v = (jacobian @ basis[:, :, 1, None]).squeeze(-1)
        transported = F.normalize(torch.cross(u, v, dim=-1), dim=-1) * model.normal_sign[ids]
        actual = build_rotation(geometry.get_rotation)[ids, :, 2] * model.normal_sign[ids]
        cosine = (transported * actual).sum(-1)
        singular = torch.linalg.svdvals(jacobian)
        condition = singular[:, 0] / singular[:, -1].clamp_min(1e-8)
        determinant = torch.linalg.det(jacobian)
        # 实际surfel尺度上的有限弦，避免只在无穷小处吻合。
        scales = model.pc.get_scaling[ids].clamp_min(1e-4)
        probe = torch.cat(
            [
                xyz.detach() + basis[:, :, 0] * scales[:, :1],
                xyz.detach() - basis[:, :, 0] * scales[:, :1],
                xyz.detach() + basis[:, :, 1] * scales[:, 1:2],
                xyz.detach() - basis[:, :, 1] * scales[:, 1:2],
            ],
            0,
        )
        ds = model.deform.step(
            probe,
            camera.fid.reshape(1, 1).expand(len(probe), 1),
            iteration=35000,
            feature=feature.repeat(4, 1),
            camera_center=camera.camera_center,
        )
        displaced = probe + ds["d_xyz"]
        a, b, c, d = displaced.chunk(4)
        exact_u = (a - b) / 2
        exact_v = (c - d) / 2
        linear_u = u * scales[:, :1]
        linear_v = v * scales[:, 1:2]
        chord_error = torch.maximum(
            (exact_u - linear_u).norm(dim=-1) / exact_u.norm(dim=-1).clamp_min(1e-8),
            (exact_v - linear_v).norm(dim=-1) / exact_v.norm(dim=-1).clamp_min(1e-8),
        )
        valid = torch.isfinite(jacobian).all((-1, -2)) & (determinant > 0) & (condition < 20)
        valid &= (
            (singular[:, -1] > 0.1)
            & (singular[:, 0] < 10)
            & (cosine > math.cos(math.radians(20)))
            & (chord_error < 0.2)
        )
        world_basis = build_rotation(geometry.get_rotation)[ids]
        initialization_map = world_basis @ basis.transpose(-1, -2)
        return dict(
            valid=valid,
            jacobian=jacobian,
            condition=condition,
            determinant=determinant,
            head_tangent_cosine=cosine,
            chord_relative_error=chord_error,
            initialization_normal_map=initialization_map,
            rotation_delta=geometry.values["d_rotation"][ids].detach(),
        )


def build_observations(model, cameras, output, ids=None, maximum=2048, transport=True):
    from gaussian_renderer import render

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    ids = pick_surface_ids(model, maximum) if ids is None else ids.to(model.pc.get_xyz.device)
    assert ids.ndim == 1 and len(ids) > 0 and len(torch.unique(ids)) == len(ids)
    arrays = {
        k: [] for k in ("observed", "saturated", "valid", "pixels", "depth_error", "world_normals", "positions")
    }
    extra = {
        k: []
        for k in (
            "transport_valid",
            "jacobian",
            "condition",
            "determinant",
            "head_tangent_cosine",
            "chord_relative_error",
            "initialization_normal_map",
            "rotation_delta",
        )
    }
    frames = []
    for camera in cameras:
        camera.load2device()
        with torch.no_grad():
            geometry = model.effective(camera)
            package = render(
                camera,
                geometry,
                model.pipe,
                ids.new_zeros(3, dtype=torch.float32),
                0.0,
                0.0,
                0.0,
                override_color=torch.zeros_like(geometry.get_xyz),
            )
            sample = sample_correspondences(model, camera, geometry, package, ids)
            sample["positions"] = geometry.get_xyz[ids]
            for key in arrays:
                arrays[key].append(sample[key].detach().cpu())
        if transport:
            check = transport_audit(model, camera, ids, geometry)
            for key in extra:
                extra[key].append(check["valid" if key == "transport_valid" else key].detach().cpu())
        frames.append(
            dict(
                frame=int(camera.image_name_train_light.split("_")[-1]),
                time=float(camera.fid),
                camera_valid=int(sample["valid"].sum()),
                before_unique=sample["before_unique"],
                transport_valid=int((sample["valid"] & check["valid"]).sum()) if transport else None,
            )
        )
        print(json.dumps(frames[-1]), flush=True)
        camera.load2device("cpu")
        del package, geometry, sample
    data = {key: torch.stack(value) for key, value in arrays.items()}
    if transport:
        data.update({key: torch.stack(value) for key, value in extra.items()})
    data.update(
        ids=ids.cpu(),
        frames=frames,
        canonical_xyz=model.pc.get_xyz[ids].detach().cpu(),
        canonical_raw_quaternion=model.pc._rotation[ids].detach().cpu(),
        sign=model.normal_sign[ids].detach().cpu(),
        dynamic=(model.pc.get_binary_feature()[ids, 0] > 0.5).detach().cpu(),
    )
    torch.save(data, out / "observations.pt")
    summary = dict(
        status="PASS_OBSERVATION_CACHE",
        gt_read=False,
        source_split="TRAIN",
        surfaces=len(ids),
        frames=len(cameras),
        camera_valid_observations=int(data["valid"].sum()),
        transport_valid_observations=int((data["valid"] & data["transport_valid"]).sum()) if transport else None,
        observation_sha256=hashlib.sha256((out / "observations.pt").read_bytes()).hexdigest(),
        scope="真实TRAIN图像采样与当前几何对应；尚非PS目标或几何准确率",
    )
    summary["by_model_gate"] = {}
    for name, dynamic in [("dynamic", True), ("static", False)]:
        chosen = data["dynamic"] == dynamic
        camera_valid = data["valid"][:, chosen]
        item = dict(
            surfaces=int(chosen.sum()),
            camera_valid_observations=int(camera_valid.sum()),
            tracks_with_six_camera_observations=int((camera_valid.sum(0) >= 6).sum()),
        )
        if transport:
            joined = camera_valid & data["transport_valid"][:, chosen]
            item.update(
                transport_valid_observations=int(joined.sum()),
                tracks_with_six_transport_observations=int((joined.sum(0) >= 6).sum()),
            )
            for key in ["condition", "head_tangent_cosine", "chord_relative_error"]:
                values = data[key][:, chosen][camera_valid]
                item[key] = (
                    None
                    if not values.numel()
                    else dict(min=float(values.min()), median=float(values.median()), max=float(values.max()))
                )
        summary["by_model_gate"][name] = item
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return data


def linearize(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def black_observation(rgb, alpha, background_linear):
    """I=alpha*C+(1-alpha)*B；仅移除背景B，物体上的环境照明保留。"""
    observed = linearize(np.asarray(rgb, dtype=np.float64))
    return np.maximum(0.0, observed - (1 - np.asarray(alpha))[..., None] * np.asarray(background_linear))
