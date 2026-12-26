"""Stage 2 估光。P2 使用 TRAIN 观测，hotdog 按 E4 协议使用全部 150 帧 RGB。"""

import argparse
import json
from pathlib import Path

from .config import runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["rig", "projection", "photometric", "hotdog"], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True, help="Stage 1 的 model_mlp")
    parser.add_argument("--iteration", type=int, default=35000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path, help="P2 的 train_statistics.json")
    parser.add_argument("--camera-json", type=Path, help="P2 的相机外参")
    parser.add_argument("--refine-all", action="store_true", help="细化所有投影变体")
    parser.add_argument("--select-by-shadow-error", action="store_true", help="按 TRAIN 阴影误差选取投影变体")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("禁止覆盖已有输出")
    if args.method != "hotdog" and (
        not args.stats or not args.camera_json or args.camera_json.name != "camera.json"
    ):
        parser.error("P2 需要 --stats 和 --camera-json，后者须指向 camera.json")
    runtime()
    from scene.pbr_rasterizer import native_module

    native_module()
    if args.method == "hotdog":
        from .estimation.hotdog import extract, run_fit
        from utils.no_gt_guard import install_no_gt_guard

        meta = json.loads((args.source / "rgb_only_manifest.json").read_text())
        if meta["gt_read"] or meta["dataset"] not in ("LH-S-EL-DL-V3-hotdog", "LH-S-EL-DL-V3-hotdog-V2"):
            parser.error("请使用 hotdog 的 source_all（仅 RGB）")
        install_no_gt_guard([args.source, args.parent, args.output])
        observations = args.output / "extraction"
        extract(args.source, args.parent, args.iteration, observations, 30000)
        run_fit(observations / "observations.npz", args.output, 0.03, meta["dataset"])
    elif args.method == "photometric":
        from .estimation.photometric import run

        run(args)
    else:
        from .estimation.projection import run

        if args.method == "rig":
            args.refine_all = args.select_by_shadow_error = True
        run(args)


if __name__ == "__main__":
    main()
