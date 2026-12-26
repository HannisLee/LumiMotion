"""静态 TEST15 的 Cycles 新光照，使用旧重光照脚本的 B 口径。"""

import json
import sys
from pathlib import Path
from argparse import Namespace
import numpy as np


def relight(out):
    from LIHAN.scripts.hotdog1208.render_relight_hotdog import bootstrap_runtime, HDR_AXES

    config = json.loads((out / "freeze_sha256.json").read_text())["options"]
    model, raw = Path(config["model"]), Path(config["raw-data"])
    iteration = config["iteration"]
    mixed = bootstrap_runtime(Path(config["snapshot"]))
    import torch
    import gaussian_renderer.render_ir as module
    from LIHAN.scripts.relight1205 import point_light
    from LIHAN.scripts.relight1205.evaluate_relight import load_target
    from scripts.stage2_runtime import FrozenScene
    from scene.light import EnvLight

    point_light.install(module)
    mixed.install_evaluation()
    torch.manual_seed(0)
    args = Namespace(**json.loads((model / "stage2_config.json").read_text()))
    args.source_path = config["source"]
    args.diffuse_sample_num = 128
    args.light_t_min = 0.1
    args.pbr_mixed_direct_multiplier = 1.0
    args.pbr_mixed_lights_path = ""
    ctx = FrozenScene(args, model, iteration)
    metrics = json.loads((out / "legacy/metrics_4d.json").read_text())

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device="cuda")

    scale = tensor(metrics["dim1_material"]["albedo"]["global_scales"]["channel"])
    folder = out / "relight"
    folder.mkdir(exist_ok=True)
    calib = raw / "relight/calib/point_calib.json"
    k = json.loads(calib.read_text())["k_point"] if calib.exists() else 1 / (4 * np.pi)
    for name in ("R1_hdr_warm", "R5_point_fixed"):
        root = raw / f"relight/{name}_cycles"
        lights = json.loads((root / "lights.json").read_text())
        world = lights["world"]
        if world["type"] == "hdr":
            env = EnvLight(path=str(raw / "relight" / world["file"]), device="cuda", activation="none")
            env.base.data *= world["strength"]
            env.set_transform(tensor(HDR_AXES))
        else:
            env = EnvLight(
                path=None,
                device="cuda",
                resolution=[16, 32],
                max_res=32,
                activation="none",
                init_value=world["color_linear"][0] * world["strength"],
            )
        env.requires_grad_(False)
        env.build_mips()
        env.update_pdf()
        for key, fr in sorted(lights["frames"].items()):
            dest = folder / f"{name}_{key}.npz"
            if dest.exists():
                continue
            camera = fr["camera_frame"]
            cam = ctx.camera_by_key[camera]
            ctx.load_camera(cam)
            d = ctx.deformation(cam)
            ctx.pc.build_bvh(d_rotation=d["d_rotation"], d_xyz=d["d_xyz"], d_scaling=d["d_scaling"])
            rows = fr["lights"]
            points = None
            if rows:
                points = point_light.PointLights(
                    tensor([r["position_world"] for r in rows]),
                    tensor([[c * r["power"] * k for c in r["light_rgb"]] for r in rows]),
                )
            with torch.no_grad():
                pkg = module.render_ir(
                    cam,
                    ctx.pc,
                    args,
                    ctx.background,
                    **{s: d[s] for s in ("d_xyz", "d_rotation", "d_scaling", "d_opacity", "d_color")},
                    relight=True,
                    training=False,
                    env_light=env,
                    opt=args,
                    directional_lights=points,
                    base_color_scale=scale,
                )
            ctx.unload_camera(cam)
            rgb = pkg["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            gt, alpha = load_target(
                root / f"image/image_{key}.png", raw / f"albedo/albedo_{camera}.png", (400, 400)
            )
            np.savez(dest, frame=camera, target=gt, render=rgb, foreground=alpha >= 0.99)
        print(name, "完成", flush=True)


if __name__ == "__main__":
    relight(Path(sys.argv[1]))
