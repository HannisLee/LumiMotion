"""固定估计光向的 Stage 3 训练入口。"""

import json
import math
from pathlib import Path
import random
import shutil
import time

from .config import config_args, configure, runtime

if __name__ == "__main__":
    config = config_args()
    runtime()

import numpy as np
import torch
from gaussian_renderer.render_ir import render_ir
from scene.stage2_photometric import frame_key
from scripts import train_stage2 as stage2
from .initialization import apply_joint_init
from .lighting import SunDirectionTable, read_direction_table
from .material import compute_normal_depth_loss, knn_scale, setup_material
from .sampling import SunSampler, update_bvh
from .shading import Shading


def load_gt_normal(root: Path, key: str, height: int, width: int) -> torch.Tensor:
    """【ORACLE】读取单帧世界系真值法线（Normal 通道组），缩放后重新归一化；无效像素置零。"""
    import cv2
    import pyexr

    path = root / "normal_exr" / f"normal_{key}.exr"
    if not path.is_file():
        raise FileNotFoundError(f"缺少训练帧真值法线：{path}")
    nrm = np.asarray(pyexr.open(str(path)).get("Normal"), dtype=np.float64)
    if nrm.ndim != 3 or nrm.shape[2] != 3:
        raise ValueError(f"真值法线通道异常：{path} shape={nrm.shape}")
    nrm = np.where(np.isfinite(nrm), nrm, 0.0)
    if nrm.shape[:2] != (height, width):
        nrm = cv2.resize(nrm, (width, height), interpolation=cv2.INTER_AREA)
    norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(norm > 0.5, nrm / np.maximum(norm, 1e-12), 0.0)
    return torch.from_numpy(nrm.astype(np.float32))


def _srgb_to_linear_np(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def read_gt_albedo_png(path: Path, height: int, width: int):
    """【ORACLE】读取 16-bit/8-bit sRGB Albedo PNG，转线性后按 alpha 预乘 AREA 缩小再除回 alpha。"""
    import cv2

    if not path.is_file():
        raise FileNotFoundError(f"缺少训练帧真值反照率：{path}")
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(f"真值反照率读取失败或缺少 alpha 通道：{path} shape={None if raw is None else raw.shape}")
    scale = 65535.0 if raw.dtype == np.uint16 else 255.0
    srgb = raw[..., [2, 1, 0]].astype(np.float64) / scale
    alpha = raw[..., 3].astype(np.float64) / scale
    lin = _srgb_to_linear_np(srgb)
    premul = lin * alpha[..., None]
    if premul.shape[:2] != (height, width):
        premul_ds = cv2.resize(premul, (width, height), interpolation=cv2.INTER_AREA)
        alpha_ds = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA)
    else:
        premul_ds = premul
        alpha_ds = alpha
    albedo_lin = np.zeros_like(premul_ds)
    valid = alpha_ds > 1e-6
    np.divide(premul_ds, alpha_ds[..., None], out=albedo_lin, where=valid[..., None])
    return np.clip(albedo_lin, 0.0, 1.0).astype(np.float32), alpha_ds.astype(np.float32)


def load_gt_albedo(root: Path, key: str, height: int, width: int) -> torch.Tensor:
    """【ORACLE】读取单帧线性真值反照率；无效像素（alpha <= 0.5）标成 NaN，着色时回退到学到的反照率。"""
    albedo_lin, alpha_ds = read_gt_albedo_png(root / "albedo" / f"albedo_{key}.png", height, width)
    albedo_lin = albedo_lin.copy()
    albedo_lin[alpha_ds <= 0.5] = np.nan
    return torch.from_numpy(albedo_lin)


class Stage3Trainer(stage2.Trainer):
    def __init__(self, args, **kwargs):
        super().__init__(args=args, **kwargs)
        self.testing_iterations = []
        self.pipe.pbr_detach_sun_visibility = True
        self.pipe.wo_indirect = True
        self.env_light.mixed_log_intensity = torch.nn.Parameter(torch.tensor(0.0, device="cuda"))
        self.env_light.optimizer.add_param_group(
            {"params": [self.env_light.mixed_log_intensity], "lr": 0.001, "name": "sun_intensity"}
        )
        # 旧入口即使关闭 kNN 锚定也会在这里执行一次 CUDA randperm。
        knn_scale(self.pbr_geometry.source_xyz)
        self.test_records = read_direction_table(args.init_test_directions)
        self.sun = SunDirectionTable(
            read_direction_table(args.pbr_mixed_lights_path),
            [frame_key(c.image_name_train_light) for c in self.original_train_cameras],
            lambda_dir=0.01,
            max_delta=math.radians(15.0),
        )
        setup_material(self.gaussians, args)
        self.rebuilds = 0
        self.current_phase = None
        self.oracle_normals = None
        self._oracle_valid_px = None
        self._oracle_total_px = None
        if args.oracle_normal_dir:
            root = Path(args.oracle_normal_dir)
            self.oracle_normals = {}
            for cam in self.original_train_cameras:
                key = frame_key(cam.image_name_train_light)
                h, w = int(cam.image_height), int(cam.image_width)
                if key in self.oracle_normals:
                    if tuple(self.oracle_normals[key].shape[:2]) != (h, w):
                        raise ValueError(f"训练帧 {key} 分辨率不一致")
                    continue
                self.oracle_normals[key] = load_gt_normal(root, key, h, w)
            self._oracle_valid_px = torch.zeros((), dtype=torch.long, device="cuda")
            self._oracle_total_px = torch.zeros((), dtype=torch.long, device="cuda")
            print(
                f"[ORACLE] 已加载 {len(self.oracle_normals)} 帧训练真值法线：{root / 'normal_exr'}",
                flush=True,
            )
        self.oracle_albedos = None
        self._oracle_albedo_valid_px = None
        self._oracle_albedo_total_px = None
        if args.oracle_albedo_dir:
            root = Path(args.oracle_albedo_dir)
            self.oracle_albedos = {}
            for cam in self.original_train_cameras:
                key = frame_key(cam.image_name_train_light)
                h, w = int(cam.image_height), int(cam.image_width)
                if key in self.oracle_albedos:
                    if tuple(self.oracle_albedos[key].shape[:2]) != (h, w):
                        raise ValueError(f"训练帧 {key} 分辨率不一致")
                    continue
                self.oracle_albedos[key] = load_gt_albedo(root, key, h, w)
            self._oracle_albedo_valid_px = torch.zeros((), dtype=torch.long, device="cuda")
            self._oracle_albedo_total_px = torch.zeros((), dtype=torch.long, device="cuda")
            print(
                f"[ORACLE] 已加载 {len(self.oracle_albedos)} 帧训练真值反照率：{root / 'albedo'}",
                flush=True,
            )
        # 参照顺序很重要，首次缓存可见性在注入联合初值之前。
        self.sampler = SunSampler(self)
        if args.joint_init_npz:
            apply_joint_init(self, args)
        # 与旧入口的 P2S3_SEED、JOINT_SEED 一致：构造完成后重置；0 表示不重置，即参照实验的状态。
        if args.seed:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

    def sun_lights(self, key):
        record = self.sun.records[key]
        rgb = torch.tensor(record.get("light_rgb", [1.0, 1.0, 1.0]), dtype=torch.float32, device="cuda")
        irradiance = (rgb * float(record["intensity"]))[None] * self.env_light.mixed_log_intensity.exp()
        return self.sun.direction(key), irradiance

    def train_step(self):
        it = self.iteration
        step = it - self.load_iter
        g = self.gaussians
        refresh = step > 1 and step % self.args.is_refresh_every == 0
        if refresh:
            self.sampler.refresh()
        shading = Shading(self.env_light, self.args)
        phase = "E2_warmup" if step <= self.opt.pbr_geometry_warmup else "E2_geo"
        changed = phase != self.current_phase
        if changed:
            g._xyz.grad = g._rotation.grad = None
            self.current_phase = phase
        if not self.viewpoint_stack:
            self.viewpoint_stack = self.original_train_cameras.copy()
        cam = self.viewpoint_stack.pop(random.randint(0, len(self.viewpoint_stack) - 1))
        cam.load2device()
        key = frame_key(cam.image_name_train_light)
        weights = self.sampler.weights(cam)
        with torch.no_grad():
            d = self.deform.step(
                g.get_xyz.detach(),
                cam.fid.unsqueeze(0).expand(self.N, -1),
                iteration=it,
                feature=g.get_binary_feature(),
                camera_center=cam.camera_center,
            )
        self.rebuilds += update_bvh(g, d, step, self.args.dynamic_bvh_rebuild_every, changed or refresh)
        self.opt.train_ray = True
        shading_normal = None if self.oracle_normals is None else self.oracle_normals[key]
        shading_albedo = None if self.oracle_albedos is None else self.oracle_albedos[key]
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
            env_light=self.env_light,
            training=True,
            opt=self.opt,
            directional_lights=self.sun_lights(key),
            pixel_weights=weights,
            shading=shading,
            shading_normal=shading_normal,
            shading_albedo=shading_albedo,
        )
        if self.oracle_normals is not None:
            self._oracle_valid_px += pkg["oracle_normal_valid_px"]
            self._oracle_total_px += pkg["oracle_normal_total_px"]
        if self.oracle_albedos is not None:
            self._oracle_albedo_valid_px += pkg["oracle_albedo_valid_px"]
            self._oracle_albedo_total_px += pkg["oracle_albedo_total_px"]
        self.iters_only_diffuse_counter += 1
        image = pkg["render"] if self.iters_only_diffuse_counter > self.iters_only_diffuse else pkg["diffuse"]
        result = self.stage2_loss.compute(self, pkg, cam.original_image_train_light.cuda(), image)
        nd = compute_normal_depth_loss(pkg)
        result.terms["normal_depth"] = nd.detach()
        loss = result.total + self.args.lambda_normal_depth * nd
        if not torch.isfinite(loss):
            raise FloatingPointError(f"第 {it} 步损失非有限")
        loss.backward()
        cam.load2device("cpu")

        with torch.no_grad():
            self.ema_loss_for_log = 0.4 * loss.item() + 0.6 * self.ema_loss_for_log
            if it % 100 == 0:
                self._log(it, loss, result.terms)
            if it % 10 == 0:
                self.progress_bar.set_postfix({"Loss": f"{self.ema_loss_for_log:.6f}"})
                self.progress_bar.update(10)
            if it in self.saving_iterations:
                self._save(it)
            if it < self.opt.iterations and it % 4 == 0:
                for group in g.optimizer.param_groups:
                    for q in group["params"]:
                        if q.grad is not None and not torch.isfinite(q.grad).all():
                            raise FloatingPointError(f"第 {it} 步 {group['name']} 梯度非有限")
                for optimizer in (g.optimizer, self.env_light.optimizer, self.deform.optimizer):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        self.iteration += 1

    def _log(self, it, loss, terms):
        rough = self.gaussians.get_rough.reshape(-1).float()
        q = torch.quantile(rough[:200000], torch.tensor([0.1, 0.5, 0.9], device=rough.device))
        self.last = dict(
            iteration=it,
            phase=self.current_phase,
            total_loss=float(loss),
            **{k: float(v) for k, v in terms.items()},
            rough_mean=float(rough.mean()),
            rough_p10=float(q[0]),
            rough_p50=float(q[1]),
            rough_p90=float(q[2]),
            env_mean=float(self.env_light.activation(self.env_light.base).mean()),
            sun_intensity=float(self.env_light.mixed_log_intensity.exp()),
            bvh_rebuilds=self.rebuilds,
        )
        if self.oracle_normals is not None:
            valid = int(self._oracle_valid_px.item())
            total = int(self._oracle_total_px.item())
            ratio = valid / max(total, 1)
            self.last["oracle_normal_replace_ratio"] = ratio
            if it == self.load_iter + 100 or it % 1000 == 0 or it == self.opt.iterations:
                print(
                    f"[ORACLE] iter={it} shading_normal_replace_ratio={ratio:.4f} ({valid}/{total})",
                    flush=True,
                )
        if self.oracle_albedos is not None:
            valid = int(self._oracle_albedo_valid_px.item())
            total = int(self._oracle_albedo_total_px.item())
            ratio = valid / max(total, 1)
            self.last["oracle_albedo_replace_ratio"] = ratio
            if it == self.load_iter + 100 or it % 1000 == 0 or it == self.opt.iterations:
                print(
                    f"[ORACLE] iter={it} shading_albedo_replace_ratio={ratio:.4f} ({valid}/{total})",
                    flush=True,
                )
        with Path(self.args.model_path, "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(self.last) + "\n")

    def _save(self, it):
        model = Path(self.args.model_path)
        print(f"\n[ITER {it}] Saving Gaussians ({self.args.dataset_tag}_{self.args.arm})", flush=True)
        self.scene.save(it)
        self.deform.save_weights(self.args.model_path, it)
        self.env_light.save_weights(self.args.model_path, it)
        folder = model / "sun_directions" / f"iteration_{it}"
        meta = dict(
            direction_source=f"pipeline {self.args.dataset_tag}_{self.args.arm}",
            initial_train_directions=self.args.pbr_mixed_lights_path,
            initial_test_directions=self.args.init_test_directions,
            iteration=it,
            arm=self.args.arm,
            dataset=self.args.dataset_tag,
        )
        if self.args.gt_read:
            meta.update(
                gt_directions_used=True, gt_read=True, oracle_note="灯方向为真值【ORACLE】，仅作对照"
            )
        summary = self.sun.export(folder, self.test_records, meta)
        record = dict(
            iteration=it,
            effective_intensity=float(self.env_light.mixed_log_intensity.exp()),
            direction_source=str(folder / "refined_train_directions.json"),
            test_direction_source=str(folder / "refined_test_directions.json"),
            initial_direction_source=self.args.pbr_mixed_lights_path,
            environment_and_directional=True,
            gt_intensity_used=False,
            gt_directions_used=self.args.gt_read,
            gt_read=self.args.gt_read,
            hotdog_meta=dict(
                dataset=self.args.dataset_tag,
                arm=self.args.arm,
                phase=self.current_phase,
                sun_directions=summary,
                wo_indirect=bool(self.pipe.wo_indirect),
                lambda_env_wb=0.0,
            ),
        )
        (model / f"envmap/iteration_{it}/mixed.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        if it == self.opt.iterations:
            shutil.copy2(folder / "refined_test_directions.json", model.parent / "refined_test_directions.json")
            shutil.copy2(folder / "refined_train_directions.json", model.parent / "refined_train_directions.json")


def main(config):
    start = time.monotonic()
    trainer = stage2.main(
        argv=[], trainer_cls=Stage3Trainer, extend_parser=lambda parser: configure(parser, config)
    )
    summary = dict(
        dataset=trainer.args.dataset_tag,
        gt_read=trainer.args.gt_read,
        oracle_normal=bool(trainer.args.oracle_normal_dir),
        oracle_albedo=bool(trainer.args.oracle_albedo_dir),
        bvh_rebuilds=trainer.rebuilds,
        iterations=[trainer.load_iter, trainer.opt.iterations],
        last_metrics=getattr(trainer, "last", {}),
        wall_seconds=time.monotonic() - start,
    )
    if trainer.args.oracle_normal_dir:
        valid = int(trainer._oracle_valid_px.item())
        total = int(trainer._oracle_total_px.item())
        ratio = valid / max(total, 1)
        summary["oracle_normal_dir"] = trainer.args.oracle_normal_dir
        summary["oracle_normal_valid_px"] = valid
        summary["oracle_normal_total_px"] = total
        summary["oracle_normal_replace_ratio"] = ratio
        print(
            f"[ORACLE] final shading_normal_replace_ratio={ratio:.4f} ({valid}/{total})",
            flush=True,
        )
    if trainer.args.oracle_albedo_dir:
        valid = int(trainer._oracle_albedo_valid_px.item())
        total = int(trainer._oracle_albedo_total_px.item())
        ratio = valid / max(total, 1)
        summary["oracle_albedo_dir"] = trainer.args.oracle_albedo_dir
        summary["oracle_albedo_valid_px"] = valid
        summary["oracle_albedo_total_px"] = total
        summary["oracle_albedo_replace_ratio"] = ratio
        print(
            f"[ORACLE] final shading_albedo_replace_ratio={ratio:.4f} ({valid}/{total})",
            flush=True,
        )
    Path(trainer.args.model_path, "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(config)
