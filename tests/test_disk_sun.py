"""Stage 3 圆盘灯的 CPU 自检。只用合成向量，不加载场景或环境图。"""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

from gaussian_renderer.render_ir import GGX_specular, rendering_equation_directional
from pipeline.config import config_args, configure
from pipeline.shading import Shading, disk_directions


CONFIG = Path(__file__).resolve().parents[1] / "configs/p2_moving_light.yaml"


def shading(radius, samples=16):
    args = SimpleNamespace(ggx_r_floor=0.06, env_rough_detach=False,
                           sun_angular_radius_deg=radius, sun_disk_samples=samples)
    with patch("pipeline.shading.build_linear_mips", return_value=None):
        return Shading(None, args)


def render(shader, n, v, r, light, energy, base):
    pipe = SimpleNamespace(wo_indirect=True, wo_specular=False)
    return rendering_equation_directional(
        base, r, n, n, v, None, pipe, (light, energy), skip_tracer=True, shading=shader
    )


class DiskSun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))

    def test_old_yaml_and_overrides(self):
        config = yaml.safe_load(CONFIG.read_text())
        parser = argparse.ArgumentParser()
        configure(parser, config)
        args = parser.parse_args([])
        self.assertEqual((args.sun_angular_radius_deg, args.sun_disk_samples), (0., 512))
        argv = ["stage3", "--config", str(CONFIG), "--set",
                "sun_angular_radius_deg=30", "sun_disk_samples=37"]
        with patch("sys.argv", argv):
            configure(parser, config_args())
        args = parser.parse_args([])
        self.assertEqual((args.sun_angular_radius_deg, args.sun_disk_samples), (30., 37))
        self.assertIs(type(args.sun_angular_radius_deg), float)
        with patch.object(parser, "error", side_effect=ValueError):
            for key, values in (("sun_disk_samples", [0, -1, 1.5, True]),
                                ("sun_angular_radius_deg", [-1, 30.1, math.nan, True])):
                for bad in values:
                    with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                        configure(parser, {**config, key: bad})

    def test_zero_matches_original_bits_and_center_transport(self):
        n = torch.tensor([[0., 0., 1.], [.1, -.2, .9], [.5, .2, -.8]])
        v = torch.tensor([[.1, .1, .9], [.2, .1, 1.], [.2, .4, -.7]])
        r = torch.tensor([[.03], [.35], [.9]])
        light = torch.tensor([[.2, -.1, .8], [0., 0., 1.]])
        energy = torch.tensor([[1., 2., 3.], [.1, .2, .3]])
        base = torch.full_like(n, .4)
        inputs = [x.requires_grad_() for x in (n, v, r, light, energy, base)]

        # 改动前 Stage 3 的直接光公式，包含粗糙度下限和稳定分母。
        incident = F.normalize(light, dim=-1).unsqueeze(0).expand(len(n), -1, -1)
        cosine = (n[:, None] * incident).sum(-1, keepdim=True).clamp_min(0)
        transport = energy[None] * base.new_ones((len(n), len(light), 1)) * cosine
        diffuse = (base[:, None] / math.pi * transport).sum(1)
        ggx = GGX_specular(n, v, incident, r.clamp_min(.06), .04, denominator_min=1e-12)
        spec = (ggx * transport).sum(1)
        old_grad = torch.autograd.grad((diffuse + spec).sum(), inputs)
        zero = render(shading(0), *inputs)
        grad = torch.autograd.grad((zero["diffuse"] + zero["specular"]).sum(), inputs)
        for old, new in zip((diffuse, spec, *old_grad), (zero["diffuse"], zero["specular"], *grad)):
            self.assertTrue(torch.equal(old.contiguous().view(torch.int32), new.contiguous().view(torch.int32)))
        disk = render(shading(10), *inputs)
        self.assertFalse(torch.equal(disk["specular"], zero["specular"]))
        for name in zero.keys() - {"specular"}:
            self.assertTrue(torch.equal(disk[name], zero[name]), name)

    def test_strata(self):
        centers = F.normalize(torch.tensor([[0., 0., 1.], [.5, .25, -.3]], dtype=torch.double), dim=-1)
        dirs = disk_directions(centers, 10, 37)
        self.assertTrue(torch.equal(dirs, disk_directions(centers, 10, 37)))
        heights = 1 - (centers[:, None] * dirs).sum(-1)
        expected = (torch.arange(37, dtype=torch.double) + .5) / 37 * (1 - math.cos(math.radians(10)))
        torch.testing.assert_close(heights, expected.expand_as(heights))
        torch.testing.assert_close(dirs.norm(dim=-1), torch.ones_like(heights))

    def test_gradients_and_chunking(self):
        gen = torch.Generator().manual_seed(42)
        n, v, r, light = [torch.rand(k, c, generator=gen, dtype=torch.double, requires_grad=True)
                          for k, c in ((13, 3), (13, 3), (13, 1), (2, 3))]
        shader = shading(10)

        def evaluate():
            incident = F.normalize(light, dim=-1)[None].expand(len(n), -1, -1)
            y = shader.sun_ggx(n, v, incident, r, .04)
            grads = torch.autograd.grad(y.sum(), (n, v, r, light))
            return y, grads

        full, grads = evaluate()
        with patch("pipeline.shading.DISK_PAIR_BUDGET", 128):
            chunked, chunk_grads = evaluate()
            with torch.no_grad():
                incident = F.normalize(light, dim=-1)[None].expand(len(n), -1, -1)
                self.assertTrue(torch.equal(full, shader.sun_ggx(n, v, incident, r, .04)))
        self.assertTrue(torch.equal(full, chunked))
        for a, b in zip(grads, chunk_grads):
            self.assertTrue(torch.isfinite(b).all())
            self.assertGreater(b.abs().sum().item(), 0)
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)

    def test_against_200k_monte_carlo(self):
        # 视线和灯心均为 +Z，逐行转动法线即半角偏差。用三个通道并行计算三种粗糙度。
        angle = torch.deg2rad(torch.tensor([0., 3., 6.], dtype=torch.double))
        n = torch.stack([angle.sin(), torch.zeros_like(angle), angle.cos()], dim=-1)
        v = torch.tensor([[0., 0., 1.]], dtype=torch.double).expand_as(n)
        r = torch.tensor([[.1, .35, .9]], dtype=torch.double).expand_as(n)
        # 独立均匀采样 cosθ 和 φ，直接调用原版稳定 GGX，完全不走圆盘采样函数。
        gen = torch.Generator().manual_seed(0)
        u, w = torch.rand(2, 200_000, generator=gen, dtype=torch.double)
        z = 1 - u * (1 - math.cos(math.radians(10)))
        rho, phi = (1 - z.square()).sqrt(), w * (2 * math.pi)
        rays = torch.stack([rho * phi.cos(), rho * phi.sin(), z], dim=-1)
        reference = GGX_specular(n, v, rays[None], r, .04, denominator_min=1e-12).mean(1)
        # 与训练一致用 float32 求预测，和 float64 参考比。默认 512 点，
        # 九格全部按相对误差验收，不对峰外放宽；16 点会漏采窄峰，只打印不验收。
        n, v, r = n.float(), v.float(), r.float()
        for count in (16, 512, 1024):
            pred = shading(10, count).sun_ggx(n, v, v[:, None], r, .04).squeeze(1)
            error = (pred / reference - 1).abs()
            print(f"\n{count} 点相对误差 (%)，行 0°/3°/6°，列 r=0.1/0.35/0.9\n{error * 100}")
            self.assertTrue(torch.isfinite(error).all())
            self.assertLess(error[:, 1:].max().item(), .05)
            if count >= 512:
                self.assertLess(error[:, 0].max().item(), .05)


if __name__ == "__main__":
    unittest.main()
