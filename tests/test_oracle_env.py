"""Stage 3 真值环境光（均匀灰 + 两盏固定点光，ORACLE）的 CPU 单元测试。不需要 GPU。"""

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

from gaussian_renderer.render_ir import (
    GGX_specular,
    render_ir,
    rendering_equation,
    rendering_equation_point,
)
from pipeline.config import config_args, configure
from pipeline.shading import Shading, disk_directions_per_ray
from pipeline.train_stage3 import apply_oracle_env, load_oracle_env

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/p2_moving_light.yaml"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def make_env_dir(root: Path, bg_tex=None, lights_per_frame=None):
    root.mkdir(parents=True, exist_ok=True)
    env = {
        "world_name": "Environment_Neutral_Background",
        "background_color_linear_rgba": [0.3, 0.3, 0.3, 1.0],
        "strength": 0.6,
        "background_texture": bg_tex,
    }
    (root / "environment.json").write_text(json.dumps(env))
    if lights_per_frame is None:
        base_lights = {
            "Orbit_Directional_Sun": {
                "source_type": "SUN",
                "light_rgb": [1.0, 1.0, 1.0],
                "intensity": 2.2,
                "light_dir_world": [0.0, 0.0, 1.0],
            },
            "Environment_Key_Point": {
                "source_type": "POINT",
                "light_rgb": [1.0, 1.0, 1.0],
                "intensity": 288.0,
                "light_pos_world": [3.0, -3.5, 4.2],
                "radius": 0.65,
            },
            "Environment_Fill_Point": {
                "source_type": "POINT",
                "light_rgb": [1.0, 1.0, 1.0],
                "intensity": 234.0,
                "light_pos_world": [-3.0, 3.5, 3.2],
                "radius": 0.65,
            },
        }
        lights_per_frame = {"0001": {"lights": base_lights}, "0002": {"lights": base_lights}}
    (root / "lights.json").write_text(json.dumps(lights_per_frame))
    return root


def make_shading(radius_deg=10.0, samples=16, env_rough_detach=True, floor=0.06):
    args = SimpleNamespace(
        ggx_r_floor=floor,
        env_rough_detach=env_rough_detach,
        sun_angular_radius_deg=radius_deg,
        sun_disk_samples=samples,
    )
    with patch("pipeline.shading.build_linear_mips", return_value=None):
        return Shading(None, args)


class OracleEnvConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        for name, flag in (("true", True), ("est", False)):
            meta = dict(gt_read=flag, gt_directions_used=flag, frames={})
            (self.dir / f"{name}.json").write_text(json.dumps(meta))
        self.env_root = make_env_dir(self.dir / "raw_data")

    def tearDown(self):
        self.tmp.cleanup()

    def base_config(self, role="oracle_light", table="true", out="x_ORACLE", env_dir=""):
        config = yaml.safe_load(CONFIG.read_text())
        path = str(self.dir / f"{table}.json")
        config.update(
            arm_role=role,
            pbr_mixed_lights_path=path,
            init_test_directions=path,
            model_path=str(self.dir / out / "m"),
        )
        if env_dir is not None:
            config["oracle_env_dir"] = env_dir
        return config

    def test_old_yaml_default_empty_and_set_override(self):
        config = self.base_config(role="estimated_light", table="est", out="x", env_dir=None)
        self.assertNotIn("oracle_env_dir", config)
        parser = Parser()
        configure(parser, config)
        args = parser.parse_args([])
        self.assertEqual(args.oracle_env_dir, "")
        self.assertIs(args.gt_read, False)

        yaml_path = self.dir / "cfg.yaml"
        yaml_path.write_text(
            yaml.safe_dump(self.base_config(role="oracle_light", table="true", out="x_ORACLE", env_dir=None))
        )
        argv = ["stage3", "--config", str(yaml_path), "--set", f"oracle_env_dir={self.env_root}"]
        with patch("sys.argv", argv):
            parsed = config_args()
        parser2 = Parser()
        configure(parser2, parsed)
        args2 = parser2.parse_args([])
        self.assertEqual(args2.oracle_env_dir, str(self.env_root.resolve()))
        self.assertIs(args2.gt_read, True)

    def test_rejects_missing_oracle_declaration(self):
        with self.assertRaisesRegex(ValueError, "oracle_light"):
            configure(Parser(), self.base_config("estimated_light", "est", "x_ORACLE", str(self.env_root)))
        with self.assertRaisesRegex(ValueError, "ORACLE"):
            configure(Parser(), self.base_config("oracle_light", "true", "x_plain", str(self.env_root)))
        with self.assertRaisesRegex(ValueError, "缺少"):
            configure(Parser(), self.base_config("oracle_light", "true", "x_ORACLE", str(self.dir / "missing")))
        for bad in (123, True, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "str"):
                cfg = self.base_config("oracle_light", "true", "x_ORACLE")
                cfg["oracle_env_dir"] = bad
                configure(Parser(), cfg)


class LoadOracleEnvValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_valid_env_and_lights(self):
        root = make_env_dir(self.dir / "ok")
        info = load_oracle_env(root)
        self.assertEqual(info["frame_count"], 2)
        for c in info["background_radiance"]:
            self.assertAlmostEqual(c, 0.18, places=6)
        self.assertEqual(len(info["point_lights"]), 2)
        names = [p["name"] for p in info["point_lights"]]
        self.assertEqual(names, ["Environment_Fill_Point", "Environment_Key_Point"])

    def test_rejects_background_texture(self):
        root = make_env_dir(self.dir / "tex", bg_tex="studio.exr")
        with self.assertRaisesRegex(ValueError, "背景贴图"):
            load_oracle_env(root)

    def test_rejects_wrong_point_light_count(self):
        only_one = {
            "0001": {
                "lights": {
                    "Environment_Key_Point": {
                        "source_type": "POINT",
                        "light_rgb": [1.0, 1.0, 1.0],
                        "intensity": 288.0,
                        "light_pos_world": [3.0, -3.5, 4.2],
                        "radius": 0.65,
                    }
                }
            }
        }
        root = make_env_dir(self.dir / "one", lights_per_frame=only_one)
        with self.assertRaisesRegex(ValueError, "恰好 2 盏"):
            load_oracle_env(root)

    def test_rejects_varying_frame_parameters(self):
        f1 = {
            "Environment_Key_Point": {
                "source_type": "POINT",
                "light_rgb": [1.0, 1.0, 1.0],
                "intensity": 288.0,
                "light_pos_world": [3.0, -3.5, 4.2],
                "radius": 0.65,
            },
            "Environment_Fill_Point": {
                "source_type": "POINT",
                "light_rgb": [1.0, 1.0, 1.0],
                "intensity": 234.0,
                "light_pos_world": [-3.0, 3.5, 3.2],
                "radius": 0.65,
            },
        }
        f2 = json.loads(json.dumps(f1))
        f2["Environment_Key_Point"]["intensity"] = 300.0
        root = make_env_dir(self.dir / "vary", lights_per_frame={"0001": {"lights": f1}, "0002": {"lights": f2}})
        with self.assertRaisesRegex(ValueError, "不一致"):
            load_oracle_env(root)


class PointLightPhysicsAndGradTest(unittest.TestCase):
    def test_irradiance_and_diffuse_match_analytic(self):
        pos = torch.tensor([[0.1, -0.2, 0.3], [-0.5, 0.4, 0.0]], dtype=torch.float64)
        normals = F.normalize(torch.tensor([[0.2, -0.1, 0.95], [-0.3, 0.5, 0.8]], dtype=torch.float64), dim=-1)
        viewdirs = F.normalize(torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.2, 0.9]], dtype=torch.float64), dim=-1)
        base_color = torch.tensor([[0.6, 0.4, 0.2], [0.3, 0.7, 0.5]], dtype=torch.float64)
        rough = torch.full((2, 3), 0.25, dtype=torch.float64)

        l_pos = torch.tensor([[3.011014, -3.508838, 4.192585], [-2.988986, 3.491162, 3.192584]], dtype=torch.float64)
        l_pow = torch.tensor([[288.0, 288.0, 288.0], [234.0, 234.0, 234.0]], dtype=torch.float64)
        l_rad = torch.tensor([0.65, 0.65], dtype=torch.float64)

        pipe = SimpleNamespace(wo_specular=False, light_t_min=0.1)
        shader = make_shading(radius_deg=10.0, samples=16)
        res = rendering_equation_point(
            base_color, rough, normals, pos, viewdirs, None, pipe,
            (l_pos, l_pow, l_rad), skip_tracer=True, shading=shader,
        )

        # 解析验证：E_k = P_k / (4 pi r_k^2)，diffuse = albedo / pi * sum(E_k * cos_k)
        exp_irrad = torch.zeros_like(base_color)
        exp_diff = torch.zeros_like(base_color)
        for k in range(2):
            vec = l_pos[k] - pos
            r2 = (vec * vec).sum(-1, keepdim=True)
            l_dir = vec / r2.sqrt()
            e_k = l_pow[k] / (4.0 * math.pi * r2)
            cos_k = (normals * l_dir).sum(-1, keepdim=True).clamp_min(0.0)
            exp_irrad = exp_irrad + e_k
            exp_diff = exp_diff + (base_color / math.pi) * e_k * cos_k

        torch.testing.assert_close(res["light_direct"], exp_irrad, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(res["diffuse"], exp_diff, rtol=1e-12, atol=1e-12)

    def test_point_ggx_matches_sun_ggx_and_chunking_and_gradients(self):
        gen = torch.Generator().manual_seed(7)
        n = F.normalize(torch.tensor([
            [0.2, -0.2, 0.95],
            [-0.25, 0.25, 0.93],
            [0.0, 0.0, 1.0],
            [0.3, -0.35, 0.88],
            [-0.1, 0.2, 0.97],
        ], dtype=torch.float64), dim=-1).requires_grad_(True)
        v = F.normalize(torch.tensor([
            [-0.2, 0.2, 0.95],
            [0.2, -0.2, 0.95],
            [0.1, -0.1, 0.98],
            [-0.1, 0.1, 0.98],
            [0.15, -0.15, 0.97],
        ], dtype=torch.float64), dim=-1)
        pos = (torch.rand((5, 3), generator=gen, dtype=torch.float64) * 0.4 - 0.2).requires_grad_(True)
        r = torch.full((5, 3), 0.18, dtype=torch.float64, requires_grad=True)
        base = torch.full((5, 3), 0.5, dtype=torch.float64)

        l_pos = torch.tensor([[3.0, -3.5, 4.2], [-3.0, 3.5, 3.2]], dtype=torch.float64)
        l_pow = torch.tensor([[288.0, 288.0, 288.0], [234.0, 234.0, 234.0]], dtype=torch.float64)
        l_rad = torch.tensor([0.65, 0.65], dtype=torch.float64)
        pipe = SimpleNamespace(wo_specular=False, light_t_min=0.1)
        shader = make_shading(radius_deg=10.0, samples=32, env_rough_detach=True)

        # 1) 验证与 sun_ggx 在相同方向和角半径下一致
        shared_dir = F.normalize(torch.tensor([[0.3, -0.4, 0.85]], dtype=torch.float64), dim=-1)
        rad_deg = 7.5
        sun_val = make_shading(radius_deg=rad_deg, samples=32).sun_ggx(
            n.detach(), v, shared_dir[None].expand(len(n), -1, -1), r.detach(), 0.04
        )
        pt_val = make_shading(radius_deg=rad_deg, samples=32).point_ggx(
            n.detach(), v, shared_dir[None].expand(len(n), -1, -1),
            torch.full((len(n), 1), math.radians(rad_deg), dtype=torch.float64), r.detach(), 0.04,
        )
        torch.testing.assert_close(pt_val, sun_val, rtol=1e-12, atol=1e-12)

        # 2) 验证高光对粗糙度与法线有非零有限梯度，且分块与不分块完全一致
        def eval_spec():
            res = rendering_equation_point(
                base, r, n, pos, v, None, pipe, (l_pos, l_pow, l_rad), skip_tracer=True, shading=shader
            )
            gn, gr, gp = torch.autograd.grad(res["specular"].sum(), (n, r, pos))
            return res["specular"], (gn, gr, gp)

        spec_full, (gn_full, gr_full, gp_full) = eval_spec()
        with patch("pipeline.shading.POINT_DISK_PAIR_BUDGET", 64):
            spec_chk, (gn_chk, gr_chk, gp_chk) = eval_spec()

        torch.testing.assert_close(spec_full, spec_chk, rtol=1e-12, atol=1e-12)
        for name, a, b in (("normal", gn_full, gn_chk), ("roughness", gr_full, gr_chk), ("pos", gp_full, gp_chk)):
            self.assertTrue(torch.isfinite(b).all(), name)
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
        self.assertGreater(gr_full.abs().sum().item(), 0.0)
        self.assertGreater(gn_full.abs().sum().item(), 0.0)

    def test_visibility_bounded_and_no_grad(self):
        pos = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
        n = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        v = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        base = torch.full((1, 3), 0.5)
        r = torch.full((1, 3), 0.3)
        # 两盏灯都在距离 5.0 处：灯 0 命中距 2.0（被遮挡），灯 1 命中距 8.0（在灯后，不遮挡）
        l_pos = torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]])
        l_pow = torch.tensor([[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]])
        l_rad = torch.tensor([0.5, 0.5])

        trace_grad_enabled = []

        class FakePC:
            def trace(self, rays_o, rays_d, **kwargs):
                trace_grad_enabled.append(torch.is_grad_enabled())
                return {
                    "alpha": torch.tensor([[1.0, 1.0]]),
                    "depth": torch.tensor([[2.0, 8.0]]),
                }

        pipe = SimpleNamespace(wo_specular=True, light_t_min=0.1)
        res = rendering_equation_point(
            base, r, n, pos, v, FakePC(), pipe, (l_pos, l_pow, l_rad), skip_tracer=False
        )
        self.assertEqual(trace_grad_enabled, [False])
        # 仅灯 1 可见，平均 visibility = 0.5
        torch.testing.assert_close(res["visibility"], torch.tensor([[0.5]]))

    def test_frozen_env_never_updates_while_sun_intensity_updates(self):
        class DummyEnv(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.activation_name = "exp"
                self.activation = torch.exp
                self.base = torch.nn.Parameter(torch.full((4, 8, 3), math.log(1.5)), requires_grad=True)
                self.mixed_log_intensity = torch.nn.Parameter(torch.tensor(0.0), requires_grad=True)
                self.optimizer = torch.optim.Adam(
                    [
                        {"params": [self.base], "lr": 0.1, "name": "env"},
                        {"params": [self.mixed_log_intensity], "lr": 0.01, "name": "sun_intensity"},
                    ],
                    lr=0.0,
                    eps=1e-15,
                )

        env = DummyEnv()
        info = {
            "background_radiance": [0.18, 0.18, 0.18],
            "point_lights": [
                {"name": "A", "position": [3.0, -3.5, 4.2], "power": [288.0, 288.0, 288.0], "radius": 0.65},
                {"name": "B", "position": [-3.0, 3.5, 3.2], "power": [234.0, 234.0, 234.0], "radius": 0.65},
            ],
        }
        base_init, (l_pos, l_pow, l_rad) = apply_oracle_env(env, info, device="cpu")
        self.assertFalse(env.base.requires_grad)
        self.assertFalse(l_pos.requires_grad)
        self.assertFalse(l_pow.requires_grad)
        self.assertFalse(l_rad.requires_grad)
        torch.testing.assert_close(env.activation(env.base), torch.full_like(env.base, 0.18))

        loss = (env.activation(env.base).mean() + env.mixed_log_intensity.exp() - 0.5).square()
        loss.backward()
        self.assertIsNone(env.base.grad)
        self.assertIsNotNone(env.mixed_log_intensity.grad)
        self.assertTrue(torch.isfinite(env.mixed_log_intensity.grad).all())
        env.optimizer.step()
        env.optimizer.zero_grad(set_to_none=True)
        self.assertEqual(float((env.base - base_init).abs().max().item()), 0.0)
        self.assertNotEqual(float(env.mixed_log_intensity.item()), 0.0)

    def test_disabled_point_lights_leaves_path_unchanged(self):
        H, W = 2, 3
        albedo = torch.full((3, H, W), 0.5)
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
            captured["point_lights"] = kwargs.get("point_lights")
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
            )
        self.assertIsNone(captured["point_lights"])
        self.assertNotIn("point_diffuse_mean", res)


if __name__ == "__main__":
    unittest.main()
