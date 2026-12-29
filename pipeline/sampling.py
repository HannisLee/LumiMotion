"""按训练帧预计算半精度可见性，每步按当前旋转重算采样权重。"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from gaussian_renderer.render_ir import apply_shading_normal, render_ir
from scene.stage2_photometric import frame_key


class SunSampler:
    def __init__(self, trainer):
        self.gaussians, self.deform, self.N = trainer.gaussians, trainer.deform, trainer.N
        self.pipe, self.opt = trainer.pipe, trainer.opt
        self.background, self.env_light = trainer.background, trainer.env_light
        self.sun, self.load_iter = trainer.sun, trainer.load_iter
        self.visibility = {}
        self.cameras = trainer.original_train_cameras
        self.on_demand = trainer.dataset.load2gpu_on_the_fly
        self.args = trainer.args
        self.oracle_normals = getattr(trainer, "oracle_normals", None)
        self.refresh()

    def weights(self, cam):
        key = frame_key(cam.image_name_train_light)
        _, info = self._cam_info(cam, self.args, self.visibility[key])
        return info["w"]

    @torch.no_grad()
    def full_sun_vis_and_mu(self, pkg, camera, d, direction, fg_hw):
        g = self.gaussians
        alpha = pkg["rend_alpha"][0]
        valid = fg_hw & (alpha > 0.5)
        points = pkg["surf_depth"].permute(1, 2, 0) * camera.rays_d_hw_unnormalized + camera.camera_center
        normal = pkg["rend_normal"].permute(1, 2, 0) / alpha[..., None].clamp_min(1e-6)
        normal = F.normalize(normal, dim=-1)
        pts = points[valid]
        vis = torch.ones_like(alpha)
        mu = torch.zeros_like(alpha)
        if len(pts):
            xyz = g.get_xyz + d["d_xyz"]
            scales = g.get_scaling + d["d_scaling"]
            rotations = g.get_rotation_bias(d["d_rotation"])
            opacity = g.get_opacity if d["d_opacity"] is None else g.get_opacity + d["d_opacity"]
            l_unit = F.normalize(direction.reshape(1, 3), dim=-1)
            l_ray = l_unit.unsqueeze(1).expand(len(pts), 1, 3).contiguous()
            traced = g.trace(
                pts.unsqueeze(1) + l_ray * self.pipe.light_t_min,
                l_ray,
                camera_center=camera.camera_center,
                xyz=xyz,
                scales=scales,
                rotation=rotations,
                opacity=opacity,
                use_zeros=True,
            )
            vis[valid] = (1.0 - traced["alpha"].reshape(-1)).clamp(0.0, 1.0)
            mu[valid] = (normal[valid] * l_unit).sum(-1)
        return vis, mu, valid

    @torch.no_grad()
    def _cam_info(self, cam, args, vis_cache=None):
        """单相机：当前几何下的 α>阈值 像素表、SUN 瓣权重（零 GT）；vis_cache 为 None 时重新追踪 V_sun。"""
        g = self.gaussians
        thr = getattr(self.opt, "pbr_sampling_alpha_threshold", 0.9)
        orig_fg = getattr(self.opt, "pbr_sample_original_foreground", False)
        sig = math.radians(args.sun_is_sigma_deg)
        key = frame_key(cam.image_name_train_light)
        t_in = cam.fid.unsqueeze(0).expand(self.N, -1)
        d = self.deform.step(
            g.get_xyz.detach(),
            t_in,
            iteration=self.load_iter,
            feature=g.get_binary_feature(),
            camera_center=cam.camera_center,
        )
        pkg = render_ir(
            viewpoint_camera=cam,
            pc=g,
            pipe=self.pipe,
            bg_color=self.background,
            d_xyz=d["d_xyz"],
            d_rotation=d["d_rotation"],
            d_scaling=d["d_scaling"],
            d_opacity=d["d_opacity"],
            d_color=d["d_color"],
            material_only=True,
            env_light=self.env_light,
            opt=self.opt,
        )
        alpha = pkg["rend_alpha"][0]
        mask_alpha = alpha > thr
        if orig_fg:
            mask_alpha = mask_alpha & (cam.gt_alpha_mask[0].to(alpha.device) > 0.5)
        idx = torch.nonzero(mask_alpha.reshape(-1), as_tuple=False).squeeze(1)
        info = dict(n=int(idx.numel()), idx=idx, w=None)
        n = F.normalize(pkg["rend_normal"].permute(1, 2, 0) / alpha[..., None].clamp_min(1e-6), dim=-1)
        if self.oracle_normals is not None:
            n, _ = apply_shading_normal(n, self.oracle_normals[key])
        v = F.normalize(-cam.rays_d_hw, dim=-1)
        l = F.normalize(self.sun.direction(key).detach().reshape(1, 1, 3), dim=-1)
        n = n * torch.sign((n * v).sum(-1, keepdim=True))
        hv = F.normalize(l + v, dim=-1)
        th = torch.arccos((n * hv).sum(-1).clamp(-1, 1))
        lobe = torch.exp(-((th / sig) ** 2)) * ((n * l).sum(-1) > 0.02).float()
        if args.sun_is_use_vis:
            if vis_cache is None:
                fg = (cam.gt_alpha_mask[0].to(alpha.device) > 0.5) & (alpha > 0.5)
                g.build_bvh(d_rotation=d["d_rotation"], d_xyz=d["d_xyz"], d_scaling=d["d_scaling"])
                vis, _, _ = self.full_sun_vis_and_mu(pkg, cam, d, l.reshape(3), fg)
                info["vis"] = vis.half()
            else:
                vis = vis_cache.float()
                info["vis"] = vis_cache
            lobe = lobe * vis
        lw = lobe.reshape(-1)[idx]
        if args.sun_is_beta > 0 and float(lw.sum()) > 0:
            u = torch.full_like(lw, 1.0 / len(lw))
            info["w"] = (1 - args.sun_is_beta) * u + args.sun_is_beta * lw / lw.sum()
        info["lobe_frac"] = float((lw > math.exp(-1)).float().mean()) if len(lw) else 0.0
        return key, info

    @torch.no_grad()
    def refresh(self):
        """对每个 FIT 相机预计算像素表与瓣权重（含 V_sun）。"""
        lobe_fracs, ns = [], []
        for cam in self.cameras:
            if self.on_demand:
                cam.load2device()
            key, info = self._cam_info(cam, self.args)
            lobe_fracs.append(info["lobe_frac"])
            ns.append(info["n"])
            self.visibility[key] = info["vis"]
            if self.on_demand:
                cam.load2device("cpu")
        print(f"刷新可见性，共 {len(ns)} 帧，平均瓣占比 {np.mean(lobe_fracs):.6f}", flush=True)


def update_bvh(g, d, step, interval, reset):
    rebuild = reset or (interval > 0 and (step - 1) % interval == 0)
    update = g.build_bvh if rebuild else g.update_bvh
    update(d_rotation=d["d_rotation"], d_xyz=d["d_xyz"], d_scaling=d["d_scaling"])
    return rebuild
