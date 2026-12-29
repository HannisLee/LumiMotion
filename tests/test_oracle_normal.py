"""Stage 3 着色真值法线（ORACLE）的 CPU 单元测试。不需要 GPU。"""

import argparse
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

from gaussian_renderer.render_ir import apply_shading_normal, render_ir
from pipeline.config import config_args, configure
from pipeline.sampling import SunSampler

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/p2_moving_light.yaml"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


class OracleNormalConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name, flag in (("true", True), ("est", False)):
            meta = dict(gt_read=flag, gt_directions_used=flag, frames={})
            (self.dir / f"{name}.json").write_text(json.dumps(meta))
        self.normal_root = self.dir / "raw_data"
        (self.normal_root / "normal_exr").mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def base_config(self, role="oracle_light", table="true", out="x_ORACLE", normal_dir=""):
        config = yaml.safe_load(CONFIG.read_text())
        path = str(self.dir / f"{table}.json")
        config.update(
            arm_role=role,
            pbr_mixed_lights_path=path,
            init_test_directions=path,
            model_path=str(self.dir / out / "m"),
        )
        if normal_dir is not None:
            config["oracle_normal_dir"] = normal_dir
        return config

    def test_old_yaml_default_empty_and_set_override(self):
        # 旧 YAML 不写 oracle_normal_dir 时默认为空且可通过。
        config = self.base_config(role="estimated_light", table="est", out="x", normal_dir=None)
        self.assertNotIn("oracle_normal_dir", config)
        parser = Parser()
        configure(parser, config)
        args = parser.parse_args([])
        self.assertEqual(args.oracle_normal_dir, "")
        self.assertIs(args.gt_read, False)

        # 通过 --set 开启 oracle_normal_dir。
        yaml_path = self.dir / "cfg.yaml"
        yaml_path.write_text(yaml.safe_dump(self.base_config(role="oracle_light", table="true", out="x_ORACLE", normal_dir=None)))
        argv = ["stage3", "--config", str(yaml_path), "--set", f"oracle_normal_dir={self.normal_root}"]
        with patch("sys.argv", argv):
            parsed = config_args()
        parser2 = Parser()
        configure(parser2, parsed)
        args2 = parser2.parse_args([])
        self.assertEqual(args2.oracle_normal_dir, str(self.normal_root.resolve()))
        self.assertIs(args2.gt_read, True)

    def test_rejects_missing_oracle_declaration(self):
        # arm_role != oracle_light
        with self.assertRaisesRegex(ValueError, "oracle_light"):
            configure(Parser(), self.base_config("estimated_light", "est", "x_ORACLE", str(self.normal_root)))
        # 输出路径缺少 ORACLE
        with self.assertRaisesRegex(ValueError, "ORACLE"):
            configure(Parser(), self.base_config("oracle_light", "true", "x_plain", str(self.normal_root)))
        # normal_exr 目录不存在
        with self.assertRaisesRegex(ValueError, "不存在"):
            configure(Parser(), self.base_config("oracle_light", "true", "x_ORACLE", str(self.dir / "missing")))
        # 非字符串类型
        for bad in (123, True, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "str"):
                cfg = self.base_config("oracle_light", "true", "x_ORACLE")
                cfg["oracle_normal_dir"] = bad
                configure(Parser(), cfg)


class ApplyShadingNormalTest(unittest.TestCase):
    def test_valid_replaces_and_invalid_falls_back(self):
        learned = F.normalize(torch.tensor([
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
        ]), dim=-1).requires_grad_(True)
        gt = torch.tensor([
            [[0.0, 0.0, 2.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.3, 0.0, 0.0], [float("nan"), 0.0, 1.0], [0.0, -3.0, 4.0]],
        ])
        out, valid = apply_shading_normal(learned, gt)
        expected_valid = torch.tensor([[True, False, False], [False, False, True]])
        self.assertTrue(torch.equal(valid, expected_valid))
        # 有效像素归一化替换
        torch.testing.assert_close(out[0, 0], torch.tensor([0.0, 0.0, 1.0]))
        torch.testing.assert_close(out[1, 2], torch.tensor([0.0, -0.6, 0.8]))
        # 模长 <= 0.5 或 NaN 像素回退到 learned
        for r, c in ((0, 1), (0, 2), (1, 0), (1, 1)):
            torch.testing.assert_close(out[r, c], learned[r, c])
        # 梯度：有效像素对 learned 无梯度，回退像素保留梯度
        out.sum().backward()
        self.assertTrue(torch.isfinite(learned.grad).all())
        torch.testing.assert_close(learned.grad[0, 0], torch.zeros(3))
        torch.testing.assert_close(learned.grad[1, 2], torch.zeros(3))
        for r, c in ((0, 1), (0, 2), (1, 0), (1, 1)):
            torch.testing.assert_close(learned.grad[r, c], torch.ones(3))

    def test_shape_mismatch_raises(self):
        learned = torch.zeros(4, 4, 3)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            apply_shading_normal(learned, torch.zeros(2, 2, 3))


class RenderAndSamplingTest(unittest.TestCase):
    def _run_render_ir(self, shading_normal):
        H, W = 3, 4
        albedo = torch.full((3, H, W), 0.5)
        rough = torch.full((3, H, W), 0.3)
        sh_img = torch.full((3, H, W), 0.4)
        allmap = torch.zeros((7, H, W))
        allmap[0] = 2.0  # expected depth
        allmap[1] = 1.0  # alpha
        allmap[2:5] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)  # learned normal = +Z
        allmap[5] = 2.0  # median depth

        class FakeRasterizer:
            def __init__(self, raster_settings):
                self.calls = 0

            def __call__(self, **kwargs):
                self.calls += 1
                img = albedo if self.calls == 1 else (rough if self.calls == 2 else sh_img)
                return img, torch.ones(2), allmap

        captured = {}

        def fake_eq(base_color, roughness, normals, position, viewdirs, pc, **kwargs):
            captured["normals"] = normals.clone()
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
             patch("gaussian_renderer.render_ir.depth_to_normal", side_effect=fake_d2n), \
             patch("gaussian_renderer.render_ir.torch.zeros_like", side_effect=fake_zeros_like), \
             patch("gaussian_renderer.render_ir.torch.tensor", side_effect=fake_tensor):
            res = render_ir(
                viewpoint_camera=cam, pc=pc, pipe=pipe, bg_color=torch.zeros(3),
                d_xyz=0.0, d_rotation=0.0, d_scaling=0.0, opt=opt, training=True,
                directional_lights=(torch.tensor([[0.0, 0.0, 1.0]]), torch.ones(1, 3)),
                shading_normal=shading_normal,
            )
        return res, captured["normals"]

    def test_render_ir_replaces_only_shading_normal(self):
        res_none, n_none = self._run_render_ir(None)
        self.assertNotIn("oracle_normal_valid_px", res_none)
        self.assertNotIn("oracle_normal_total_px", res_none)
        torch.testing.assert_close(n_none, torch.tensor([0.0, 0.0, 1.0]).expand_as(n_none))

        sn = torch.zeros(3, 4, 3)
        sn[0, 0] = torch.tensor([0.0, 2.0, 0.0])  # 有效 -> [0, 1, 0]
        sn[1, 2] = torch.tensor([0.4, 0.0, 0.0])  # 模长 <= 0.5 -> 回退到 [0, 0, 1]
        res_gt, n_gt = self._run_render_ir(sn)
        # rend_normal 与 surf_normal 完全不变
        self.assertTrue(torch.equal(res_gt["rend_normal"], res_none["rend_normal"]))
        self.assertTrue(torch.equal(res_gt["surf_normal"], res_none["surf_normal"]))
        self.assertEqual(int(res_gt["oracle_normal_valid_px"].item()), 1)
        self.assertEqual(int(res_gt["oracle_normal_total_px"].item()), 12)
        n_gt_hw = n_gt.view(3, 4, 3)
        torch.testing.assert_close(n_gt_hw[0, 0], torch.tensor([0.0, 1.0, 0.0]))
        torch.testing.assert_close(n_gt_hw[1, 2], torch.tensor([0.0, 0.0, 1.0]))

    def test_sampler_uses_oracle_normal_for_lobe_only(self):
        H, W = 2, 2
        # 视线 V=+Z，灯方向 L=+Z，半角向量 H=+Z。
        # 学到的法线全为 +X（偏离 H=90°）；oracle 法线在 (0,0) 为 +Z（正对 H），其余无效回退到 +X。
        rend_normal = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1).expand(3, H, W).clone()
        fake_pkg = {
            "rend_alpha": torch.ones(1, H, W),
            "rend_normal": rend_normal,
            "surf_depth": torch.ones(1, H, W),
        }
        cam = SimpleNamespace(
            image_name_train_light="image_0001.png",
            fid=torch.tensor([0.0]),
            camera_center=torch.zeros(3),
            rays_d_hw=torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(H, W, 3).clone(),
            gt_alpha_mask=torch.ones(1, H, W),
        )
        args = SimpleNamespace(sun_is_sigma_deg=6.0, sun_is_use_vis=1, sun_is_beta=0.7)

        def make_sampler(oracle_normals):
            s = object.__new__(SunSampler)
            s.gaussians = SimpleNamespace(
                get_xyz=torch.zeros(1, 3),
                get_binary_feature=lambda: torch.zeros(1, 1),
            )
            s.deform = SimpleNamespace(
                step=lambda *a, **kw: dict(d_xyz=0, d_rotation=0, d_scaling=0, d_opacity=None, d_color=None)
            )
            s.N = 1
            s.pipe = s.env_light = s.background = None
            s.opt = SimpleNamespace(pbr_sampling_alpha_threshold=0.9, pbr_sample_original_foreground=False)
            s.sun = SimpleNamespace(direction=lambda k: torch.tensor([[0.0, 0.0, 1.0]]))
            s.load_iter = 35000
            s.args = args
            s.oracle_normals = oracle_normals
            return s

        vis_cache = torch.ones(H, W, dtype=torch.half)
        with patch("pipeline.sampling.render_ir", return_value=fake_pkg):
            _, info_off = make_sampler(None)._cam_info(cam, args, vis_cache=vis_cache)
            oracle_map = torch.zeros(H, W, 3)
            oracle_map[0, 0] = torch.tensor([0.0, 0.0, 1.0])  # 仅像素 (0,0) 有效，其余回退
            _, info_on = make_sampler({"0001": oracle_map})._cam_info(cam, args, vis_cache=vis_cache)

        # 关闭时，所有像素 n·l = 0 <= 0.02，无高光瓣权重
        self.assertIsNone(info_off["w"])
        self.assertEqual(info_off["lobe_frac"], 0.0)
        # 开启时，仅 (0,0) 命中高光瓣，其余 3 个无效像素回退到 learned (+X) 权重仅为均匀项
        self.assertIsNotNone(info_on["w"])
        self.assertGreater(float(info_on["w"][0]), float(info_on["w"][1]) * 5)
        self.assertAlmostEqual(float(info_on["w"][1]), float(info_on["w"][2]), places=6)
        self.assertAlmostEqual(float(info_on["w"][2]), float(info_on["w"][3]), places=6)


if __name__ == "__main__":
    unittest.main()
