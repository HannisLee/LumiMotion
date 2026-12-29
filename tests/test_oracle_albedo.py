"""Stage 3 着色真值反照率（ORACLE）的 CPU 单元测试。不需要 GPU。"""

import argparse
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
import yaml

from gaussian_renderer.render_ir import apply_shading_albedo, render_ir
from pipeline.config import config_args, configure
from pipeline.train_stage3 import _srgb_to_linear_np, load_gt_albedo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/p2_moving_light.yaml"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


class OracleAlbedoConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name, flag in (("true", True), ("est", False)):
            meta = dict(gt_read=flag, gt_directions_used=flag, frames={})
            (self.dir / f"{name}.json").write_text(json.dumps(meta))
        self.albedo_root = self.dir / "raw_data"
        (self.albedo_root / "albedo").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def base_config(self, role="oracle_light", table="true", out="x_ORACLE", albedo_dir=""):
        config = yaml.safe_load(CONFIG.read_text())
        path = str(self.dir / f"{table}.json")
        config.update(
            arm_role=role,
            pbr_mixed_lights_path=path,
            init_test_directions=path,
            model_path=str(self.dir / out / "m"),
        )
        if albedo_dir is not None:
            config["oracle_albedo_dir"] = albedo_dir
        return config

    def test_old_yaml_default_empty_and_set_override(self):
        # 旧 YAML 不写 oracle_albedo_dir 时默认为空且可通过。
        config = self.base_config(role="estimated_light", table="est", out="x", albedo_dir=None)
        self.assertNotIn("oracle_albedo_dir", config)
        parser = Parser()
        configure(parser, config)
        args = parser.parse_args([])
        self.assertEqual(args.oracle_albedo_dir, "")
        self.assertIs(args.gt_read, False)

        # 通过 --set 开启 oracle_albedo_dir。
        yaml_path = self.dir / "cfg.yaml"
        yaml_path.write_text(yaml.safe_dump(self.base_config(role="oracle_light", table="true", out="x_ORACLE", albedo_dir=None)))
        argv = ["stage3", "--config", str(yaml_path), "--set", f"oracle_albedo_dir={self.albedo_root}"]
        with patch("sys.argv", argv):
            parsed = config_args()
        parser2 = Parser()
        configure(parser2, parsed)
        args2 = parser2.parse_args([])
        self.assertEqual(args2.oracle_albedo_dir, str(self.albedo_root.resolve()))
        self.assertIs(args2.gt_read, True)

    def test_rejects_missing_oracle_declaration(self):
        # arm_role != oracle_light
        with self.assertRaisesRegex(ValueError, "oracle_light"):
            configure(Parser(), self.base_config("estimated_light", "est", "x_ORACLE", str(self.albedo_root)))
        # 输出路径缺少 ORACLE
        with self.assertRaisesRegex(ValueError, "ORACLE"):
            configure(Parser(), self.base_config("oracle_light", "true", "x_plain", str(self.albedo_root)))
        # albedo 目录不存在
        with self.assertRaisesRegex(ValueError, "不存在"):
            configure(Parser(), self.base_config("oracle_light", "true", "x_ORACLE", str(self.dir / "missing")))
        # 非字符串类型
        for bad in (123, True, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "str"):
                cfg = self.base_config("oracle_light", "true", "x_ORACLE")
                cfg["oracle_albedo_dir"] = bad
                configure(Parser(), cfg)


class ApplyShadingAlbedoTest(unittest.TestCase):
    def test_valid_replaces_and_invalid_falls_back(self):
        learned = torch.tensor([
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            [[0.7, 0.8, 0.9], [0.2, 0.4, 0.6]],
        ], requires_grad=True)
        gt = torch.tensor([
            [[0.9, 0.1, 0.2], [float("nan"), 0.5, 0.5]],
            [[0.3, float("inf"), 0.1], [0.8, 0.7, 0.6]],
        ])
        out, valid = apply_shading_albedo(learned, gt)
        expected_valid = torch.tensor([[True, False], [False, True]])
        self.assertTrue(torch.equal(valid, expected_valid))
        torch.testing.assert_close(out[0, 0], torch.tensor([0.9, 0.1, 0.2]))
        torch.testing.assert_close(out[1, 1], torch.tensor([0.8, 0.7, 0.6]))
        # NaN / Inf 回退到 learned
        torch.testing.assert_close(out[0, 1], learned[0, 1])
        torch.testing.assert_close(out[1, 0], learned[1, 0])
        # 梯度：有效像素对 learned 无梯度，回退像素保留梯度且无 NaN
        out.sum().backward()
        self.assertTrue(torch.isfinite(learned.grad).all())
        torch.testing.assert_close(learned.grad[0, 0], torch.zeros(3))
        torch.testing.assert_close(learned.grad[1, 1], torch.zeros(3))
        torch.testing.assert_close(learned.grad[0, 1], torch.ones(3))
        torch.testing.assert_close(learned.grad[1, 0], torch.ones(3))

    def test_valid_mask_tuple_and_shape_mismatch(self):
        learned = torch.full((2, 2, 3), 0.25)
        gt = torch.full((2, 2, 3), 0.75)
        mask = torch.tensor([[True, False], [False, True]])
        out, valid = apply_shading_albedo(learned, (gt, mask))
        self.assertTrue(torch.equal(valid, mask))
        torch.testing.assert_close(out[0, 0], torch.full((3,), 0.75))
        torch.testing.assert_close(out[0, 1], torch.full((3,), 0.25))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            apply_shading_albedo(learned, torch.zeros(3, 3, 3))


class RenderAndSingleSrgbConversionTest(unittest.TestCase):
    def _run_render_ir(self, shading_albedo, training=True):
        H, W = 3, 4
        albedo = torch.full((3, H, W), 0.2)
        rough = torch.full((3, H, W), 0.3)
        sh_img = torch.full((3, H, W), 0.4)
        allmap = torch.zeros((7, H, W))
        allmap[0] = 2.0
        allmap[1] = 1.0
        allmap[2:5] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)
        allmap[5] = 2.0

        class FakeRasterizer:
            def __init__(self, raster_settings):
                self.calls = 0

            def __call__(self, **kwargs):
                self.calls += 1
                img = albedo if self.calls == 1 else (rough if self.calls == 2 else sh_img)
                return img, torch.ones(2), allmap

        captured = {}

        def fake_eq(base_color, roughness, normals, position, viewdirs, pc, **kwargs):
            captured["base_color"] = base_color.clone()
            captured["path"] = "train"
            n = len(normals)
            z = torch.zeros((n, 3))
            return dict(diffuse=z, specular=z, light_direct=z, light_indirect=z,
                        visibility=torch.ones((n, 1)), light=z, light_blocked=z)

        def fake_eq_chunk(base_color, roughness, normals, position, viewdirs, pc, **kwargs):
            captured["base_color"] = base_color.clone()
            captured["path"] = "chunk"
            n = len(normals)
            z = torch.zeros((n, 3))
            return dict(diffuse=z, specular=z, light_direct=z, light_indirect=z,
                        visibility=torch.ones((n, 1)), light=z, light_blocked=z)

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
             patch("gaussian_renderer.render_ir.rendering_equation_chunk", side_effect=fake_eq_chunk), \
             patch("gaussian_renderer.render_ir.depth_to_normal", side_effect=fake_d2n), \
             patch("gaussian_renderer.render_ir.torch.zeros_like", side_effect=fake_zeros_like), \
             patch("gaussian_renderer.render_ir.torch.tensor", side_effect=fake_tensor):
            res = render_ir(
                viewpoint_camera=cam, pc=pc, pipe=pipe, bg_color=torch.zeros(3),
                d_xyz=0.0, d_rotation=0.0, d_scaling=0.0, opt=opt, training=training,
                directional_lights=(torch.tensor([[0.0, 0.0, 1.0]]), torch.ones(1, 3)),
                shading_albedo=shading_albedo,
            )
        return res, captured

    def test_render_ir_default_unchanged_and_replaces_only_training_shading_albedo(self):
        res_none, cap_none = self._run_render_ir(None, training=True)
        self.assertNotIn("oracle_albedo_valid_px", res_none)
        self.assertNotIn("oracle_albedo_total_px", res_none)
        torch.testing.assert_close(cap_none["base_color"], torch.full((12, 3), 0.2))

        sa = torch.full((3, 4, 3), float("nan"))
        sa[0, 0] = torch.tensor([0.8, 0.4, 0.1])
        sa[2, 3] = torch.tensor([0.1, 0.9, 0.5])
        res_gt, cap_gt = self._run_render_ir(sa, training=True)
        # 返回值 base_color 与 base_color_linear 完全不变
        self.assertTrue(torch.equal(res_gt["base_color"], res_none["base_color"]))
        self.assertTrue(torch.equal(res_gt["base_color_linear"], res_none["base_color_linear"]))
        self.assertEqual(int(res_gt["oracle_albedo_valid_px"].item()), 2)
        self.assertEqual(int(res_gt["oracle_albedo_total_px"].item()), 12)
        bc_hw = cap_gt["base_color"].view(3, 4, 3)
        torch.testing.assert_close(bc_hw[0, 0], torch.tensor([0.8, 0.4, 0.1]))
        torch.testing.assert_close(bc_hw[2, 3], torch.tensor([0.1, 0.9, 0.5]))
        torch.testing.assert_close(bc_hw[1, 1], torch.full((3,), 0.2))

        # 非训练（chunk）路径绝不替换
        res_eval, cap_eval = self._run_render_ir(sa, training=False)
        self.assertEqual(cap_eval["path"], "chunk")
        self.assertNotIn("oracle_albedo_valid_px", res_eval)
        torch.testing.assert_close(cap_eval["base_color"], torch.full((12, 3), 0.2))

    def test_load_gt_albedo_single_srgb_to_linear_and_alpha_fallback(self):
        # 构造 16-bit RGBA sRGB PNG：上半前景 sRGB=(0.5, 0.7, 0.3), alpha=1.0；下半透明 alpha=0.25。
        # 确认 load_gt_albedo + render_ir 仅做一次 sRGB->线性转换（不二次 gamma）。
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "albedo").mkdir()
            srgb_rgb = np.array([0.5, 0.7, 0.3], dtype=np.float64)
            img = np.zeros((6, 8, 4), dtype=np.uint16)
            # OpenCV 写 PNG 使用 BGRA 通道顺序
            bgr_u16 = np.round(srgb_rgb[::-1] * 65535.0).astype(np.uint16)
            img[:4, :, :3] = bgr_u16
            img[:4, :, 3] = 65535
            img[4:, :, :3] = bgr_u16
            img[4:, :, 3] = int(round(0.25 * 65535.0))
            cv2.imwrite(str(root / "albedo" / "albedo_0001.png"), img)

            loaded = load_gt_albedo(root, "0001", 3, 4)
            self.assertEqual(tuple(loaded.shape), (3, 4, 3))
            # 前 2 行 alpha=1.0 > 0.5 有效；第 3 行 alpha=0.25 <= 0.5 应为 NaN
            self.assertTrue(torch.isfinite(loaded[:2]).all())
            self.assertTrue(torch.isnan(loaded[2:]).all())

            expected_lin = _srgb_to_linear_np(bgr_u16[::-1].astype(np.float64) / 65535.0).astype(np.float32)
            double_lin = _srgb_to_linear_np(expected_lin).astype(np.float32)

            res, cap = self._run_render_ir(loaded, training=True)
            bc_hw = cap["base_color"].view(3, 4, 3)
            # 前景传进 rendering_equation 的正好是一次转换后的线性值，而非二次转换值
            torch.testing.assert_close(bc_hw[0, 0], torch.from_numpy(expected_lin), atol=1e-5, rtol=1e-5)
            self.assertGreater(float((bc_hw[0, 0] - torch.from_numpy(double_lin)).abs().max()), 0.05)
            # 无效像素（alpha <= 0.5）回退到学到的 0.2
            torch.testing.assert_close(bc_hw[2, 0], torch.full((3,), 0.2))
            self.assertEqual(int(res["oracle_albedo_valid_px"].item()), 8)
            self.assertEqual(int(res["oracle_albedo_total_px"].item()), 12)


if __name__ == "__main__":
    unittest.main()
