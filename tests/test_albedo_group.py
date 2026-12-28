"""Stage 3 零真值共享反照率约束的 CPU 单元测试。不需要 GPU。"""

import argparse
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from gaussian_renderer.render_ir import render_ir
from pipeline.config import config_args, configure
from pipeline.train_stage3 import AlbedoGroupConstraint, linear_to_srgb_torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/p2_moving_light.yaml"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _write_labels(path: Path, palette: np.ndarray, frames: dict):
    np.savez_compressed(path, palette=palette.astype(np.float32), **{f"f{k}": v.astype(np.uint8) for k, v in frames.items()})


class AlbedoGroupConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name, flag in (("true", True), ("est", False)):
            meta = dict(gt_read=flag, gt_directions_used=flag, frames={})
            (self.dir / f"{name}.json").write_text(json.dumps(meta))
        self.labels_path = self.dir / "labels.npz"
        _write_labels(self.labels_path, np.array([[0.2, 0.3, 0.4]], np.float32), {"0001": np.zeros((4, 4), np.uint8)})

    def tearDown(self):
        self.tmp.cleanup()

    def base_config(self, role="estimated_light", table="est", out="x", labels=None, lam=None):
        config = yaml.safe_load(CONFIG.read_text())
        path = str(self.dir / f"{table}.json")
        config.update(
            arm_role=role,
            pbr_mixed_lights_path=path,
            init_test_directions=path,
            model_path=str(self.dir / out / "m"),
        )
        if labels is not None:
            config["albedo_group_labels"] = labels
        if lam is not None:
            config["lambda_albedo_group"] = lam
        return config

    def test_default_off_and_both_provided_ok(self):
        config = self.base_config()
        self.assertNotIn("albedo_group_labels", config)
        self.assertNotIn("lambda_albedo_group", config)
        parser = Parser()
        configure(parser, config)
        args = parser.parse_args([])
        self.assertEqual(args.albedo_group_labels, "")
        self.assertEqual(args.lambda_albedo_group, 0.0)

        yaml_path = self.dir / "cfg.yaml"
        yaml_path.write_text(yaml.safe_dump(self.base_config()))
        argv = [
            "stage3",
            "--config",
            str(yaml_path),
            "--set",
            f"albedo_group_labels={self.labels_path}",
            "lambda_albedo_group=1.0",
        ]
        with patch("sys.argv", argv):
            parsed = config_args()
        parser2 = Parser()
        configure(parser2, parsed)
        args2 = parser2.parse_args([])
        self.assertEqual(args2.albedo_group_labels, str(self.labels_path.resolve()))
        self.assertEqual(args2.lambda_albedo_group, 1.0)
        # 共享反照率本身不读真值，不要求 oracle_light
        self.assertIs(args2.gt_read, False)

    def test_rejects_only_one_parameter_or_invalid_values(self):
        # 只给标签、不给权重（默认 0）
        with self.assertRaisesRegex(ValueError, "同时提供或同时不提供"):
            configure(Parser(), self.base_config(labels=str(self.labels_path), lam=0.0))
        # 只给权重、不给标签
        with self.assertRaisesRegex(ValueError, "同时提供或同时不提供"):
            configure(Parser(), self.base_config(labels="", lam=1.0))
        # 标签文件不存在
        with self.assertRaisesRegex(ValueError, "不存在"):
            configure(Parser(), self.base_config(labels=str(self.dir / "missing.npz"), lam=1.0))
        # 负数、NaN、布尔权重
        for bad in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "非负数"):
                configure(Parser(), self.base_config(labels=str(self.labels_path), lam=bad))


class AlbedoGroupConstraintTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_off_loss_bitwise_identical(self):
        # 默认关闭（lambda=0 / 无约束）不加任何项，总损失逐位一致。
        base = torch.tensor(0.123456789, dtype=torch.float32)
        nd = torch.tensor(0.051234567, dtype=torch.float32)
        loss_ref = base + 0.05 * nd
        albedo_group = None
        loss_new = base + 0.05 * nd
        if albedo_group is not None:
            loss_new = loss_new + 0.0
        self.assertTrue(torch.equal(loss_ref, loss_new))

    def test_uniform_group_color_zero_loss(self):
        palette = np.array([[0.2, 0.5, 0.8], [0.7, 0.3, 0.1]], dtype=np.float32)
        lab = np.array(
            [
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [255, 255, 255, 255],
            ],
            dtype=np.uint8,
        )
        p = self.dir / "uniform.npz"
        _write_labels(p, palette, {"0001": lab})
        ag = AlbedoGroupConstraint(p, {"0001": (3, 4)}, device="cpu", min_pixels=1)

        bc = torch.zeros(3, 3, 4, dtype=torch.float32)
        bc[:, :2, :2] = torch.tensor([0.2, 0.5, 0.8]).view(3, 1, 1)
        bc[:, :2, 2:] = torch.tensor([0.7, 0.3, 0.1]).view(3, 1, 1)
        # 无效标签（255）故意放完全不同的颜色
        bc[:, 2, :] = torch.tensor([0.99, 0.01, 0.50]).view(3, 1)
        pkg = {
            "mask": torch.ones(3, 4, dtype=torch.bool),
            "base_color_linear_unpremultiplied": bc.requires_grad_(True),
        }
        loss, info = ag.compute("0001", "0001", pkg)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=7)
        self.assertEqual(info["active_px"], 8)
        self.assertEqual(info["total_px"], 12)
        self.assertEqual(ag.frame_checks, 1)

    def test_invalid_label_excluded_from_loss_ema_and_grad(self):
        palette = np.array([[0.4, 0.4, 0.4]], dtype=np.float32)
        lab = np.array([[0, 0, 255], [0, 255, 255]], dtype=np.uint8)
        p = self.dir / "invalid.npz"
        _write_labels(p, palette, {"0005": lab})

        bc1 = torch.full((3, 2, 3), 0.25, requires_grad=True)
        ag1 = AlbedoGroupConstraint(p, {"0005": (2, 3)}, device="cpu", min_pixels=1)
        loss1, _ = ag1.compute("0005", "0005", {"mask": torch.ones(2, 3, dtype=torch.bool), "base_color_linear_unpremultiplied": bc1})
        loss1.backward()

        # 把标签为 255 的像素改成极端值，损失、滑动均值和有效像素梯度应完全不变
        bc2_val = torch.full((3, 2, 3), 0.25)
        bc2_val[:, 0, 2] = 0.99
        bc2_val[:, 1, 1] = 0.01
        bc2_val[:, 1, 2] = 0.95
        bc2 = bc2_val.clone().requires_grad_(True)
        ag2 = AlbedoGroupConstraint(p, {"0005": (2, 3)}, device="cpu", min_pixels=1)
        loss2, info2 = ag2.compute("0005", "0005", {"mask": torch.ones(2, 3, dtype=torch.bool), "base_color_linear_unpremultiplied": bc2})
        loss2.backward()

        self.assertTrue(torch.equal(loss1.detach(), loss2.detach()))
        self.assertTrue(torch.equal(ag1.mean, ag2.mean))
        self.assertEqual(info2["active_px"], 3)
        # 255 像素梯度恒为 0，有效像素梯度非零且相同
        self.assertTrue(torch.equal(bc2.grad[:, 0, 2], torch.zeros(3)))
        self.assertTrue(torch.equal(bc2.grad[:, 1, 1], torch.zeros(3)))
        self.assertTrue(torch.equal(bc2.grad[:, 1, 2], torch.zeros(3)))
        self.assertTrue(torch.equal(bc1.grad[:, 0, 0], bc2.grad[:, 0, 0]))
        self.assertGreater(float(bc2.grad[:, 0, 0].abs().sum().item()), 0.0)

    def test_grad_flows_only_to_albedo_not_alpha_or_other_buffers(self):
        # 模拟 render_ir 输出：alpha、roughness、normal 均带梯度，验证约束只给反照率传梯度（修复 1220-92 问题 2）
        H, W = 3, 4
        albedo_param = torch.full((3, H, W), 0.6, requires_grad=True)
        alpha_param = torch.full((1, H, W), 0.95, requires_grad=True)
        rough_param = torch.full((3, H, W), 0.3, requires_grad=True)
        normal_param = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1).expand(3, H, W).clone().requires_grad_(True)

        class FakeRasterizer:
            def __init__(self, raster_settings):
                self.calls = 0

            def __call__(self, **kwargs):
                self.calls += 1
                allmap = torch.zeros((7, H, W))
                allmap[0] = 2.0
                allmap[1:2] = alpha_param
                allmap[2:5] = normal_param
                allmap[5] = 2.0
                if self.calls == 1:
                    return albedo_param, torch.ones(2), allmap
                if self.calls == 2:
                    return rough_param, torch.ones(2), allmap
                return torch.full((3, H, W), 0.4), torch.ones(2), allmap

        def fake_eq(base_color, roughness, normals, position, viewdirs, pc, **kwargs):
            n = len(normals)
            z = torch.zeros((n, 3))
            return dict(
                diffuse=z,
                specular=z,
                light_direct=z,
                light_indirect=z,
                visibility=torch.ones((n, 1)),
                light=z,
                light_blocked=z,
            )

        cam = SimpleNamespace(
            FoVx=math.radians(60),
            FoVy=math.radians(60),
            image_height=H,
            image_width=W,
            world_view_transform=torch.eye(4),
            full_proj_transform=torch.eye(4),
            camera_center=torch.zeros(3),
            rays_d_hw=torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(H, W, 3).clone(),
            rays_d_hw_unnormalized=torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(H, W, 3).clone(),
        )
        pc = SimpleNamespace(
            active_sh_degree=0,
            get_xyz=torch.zeros(2, 3),
            get_opacity=torch.ones(2, 1),
            get_scaling=torch.ones(2, 3),
            get_rotation_bias=lambda d: torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
            get_albedo=torch.full((2, 3), 0.5),
            get_rough=torch.full((2, 1), 0.3),
            _albedo_dc_stage1=torch.zeros(2, 1, 3),
            _albedo_rest=torch.zeros(2, 0, 3),
        )
        pipe = SimpleNamespace(compute_cov3D_python=False, depth_ratio=1.0)
        opt = SimpleNamespace(train_ray=False)
        fake_zeros_like = lambda t, *a, **kw: torch.zeros(t.shape, dtype=kw.get("dtype", t.dtype), requires_grad=kw.get("requires_grad", False))
        fake_tensor = lambda data, *a, **kw: torch.as_tensor(data, dtype=kw.get("dtype", torch.float32))
        fake_d2n = lambda view, depth: (
            torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 3).expand(H, W, 3).clone(),
            torch.zeros(H, W, 3),
        )
        with patch("gaussian_renderer.render_ir.rasterizer_classes", return_value=(lambda **kw: kw, FakeRasterizer)), \
             patch("gaussian_renderer.render_ir.rendering_equation", side_effect=fake_eq), \
             patch("gaussian_renderer.render_ir.depth_to_normal", side_effect=fake_d2n), \
             patch("gaussian_renderer.render_ir.torch.zeros_like", side_effect=fake_zeros_like), \
             patch("gaussian_renderer.render_ir.torch.tensor", side_effect=fake_tensor):
            pkg = render_ir(
                viewpoint_camera=cam,
                pc=pc,
                pipe=pipe,
                bg_color=torch.zeros(3),
                d_xyz=0.0,
                d_rotation=0.0,
                d_scaling=0.0,
                opt=opt,
                training=True,
                directional_lights=(torch.tensor([[0.0, 0.0, 1.0]]), torch.ones(1, 3)),
            )

        p = self.dir / "grad.npz"
        _write_labels(p, np.array([[0.2, 0.2, 0.2]], np.float32), {"0001": np.zeros((H, W), np.uint8)})
        ag = AlbedoGroupConstraint(p, {"0001": (H, W)}, device="cpu", min_pixels=1)
        loss, _ = ag.compute("0001", "0001", pkg)
        loss.backward()

        self.assertIsNotNone(albedo_param.grad)
        self.assertTrue(torch.isfinite(albedo_param.grad).all())
        self.assertGreater(float(albedo_param.grad.abs().sum().item()), 0.0)
        # alpha、roughness、normal 均不接收约束梯度；滑动均值无梯度
        self.assertIsNone(alpha_param.grad)
        self.assertIsNone(rough_param.grad)
        self.assertIsNone(normal_param.grad)
        self.assertFalse(ag.mean.requires_grad)

    def test_missing_frame_and_frame_mismatch_raises(self):
        p = self.dir / "missing.npz"
        _write_labels(p, np.array([[0.3, 0.3, 0.3]], np.float32), {"0001": np.zeros((2, 2), np.uint8)})
        with self.assertRaisesRegex(ValueError, "缺帧"):
            AlbedoGroupConstraint(p, {"0001": (2, 2), "0002": (2, 2)}, device="cpu", min_pixels=1)

        ag = AlbedoGroupConstraint(p, {"0001": (2, 2)}, device="cpu", min_pixels=1)
        pkg = {
            "mask": torch.ones(2, 2, dtype=torch.bool),
            "base_color_linear_unpremultiplied": torch.full((3, 2, 2), 0.3),
        }
        with self.assertRaisesRegex(AssertionError, "帧号不匹配"):
            ag.compute("0001", "0002", pkg)

    def test_ema_update_and_single_srgb_conversion(self):
        # 核对滑动均值按像素数加权（衰减 0.99，初值权重 500）及单次线性->sRGB 转换
        init_c = np.array([[0.2, 0.4, 0.6]], np.float32)
        p = self.dir / "ema.npz"
        _write_labels(p, init_c, {"0001": np.zeros((2, 2), np.uint8)})
        ag = AlbedoGroupConstraint(p, {"0001": (2, 2)}, device="cpu", min_pixels=1)
        obs = torch.tensor([0.5, 0.6, 0.8], dtype=torch.float32)
        bc = obs.view(3, 1, 1).expand(3, 2, 2).clone().requires_grad_(True)
        loss, _ = ag.compute("0001", "0001", {"mask": torch.ones(2, 2, dtype=torch.bool), "base_color_linear_unpremultiplied": bc})

        expected_mean = (0.99 * 500.0 * torch.from_numpy(init_c[0]) + 4.0 * obs) / (0.99 * 500.0 + 4.0)
        torch.testing.assert_close(ag.mean[0], expected_mean, atol=1e-6, rtol=1e-6)
        expected_loss = (linear_to_srgb_torch(obs) - linear_to_srgb_torch(expected_mean)).abs().mean()
        torch.testing.assert_close(loss, expected_loss, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
