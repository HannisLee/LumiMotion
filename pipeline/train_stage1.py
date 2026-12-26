"""P2 与 hotdog B00 原生 Stage 1。只接受已准备的 TRAIN 目录。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

from .config import runtime


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_path", required=True, type=Path)
    parser.add_argument("--model_path", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="仅运行 2 步，输出目录需包含 smoke_test")
    opts = parser.parse_args()
    source = opts.source_path.resolve()
    manifest = json.loads((source / "no_gt_manifest.json").read_text())
    p2 = manifest["dataset"] == "LH-dynamic-jjmat-ELDL-bind-orbit3x"
    if not p2 and manifest["dataset"] not in ("LH-S-EL-DL-V3-hotdog", "LH-S-EL-DL-V3-hotdog-V2"):
        parser.error("数据集不匹配")
    if manifest["gt_read"] or manifest["init_weights_loaded"]:
        parser.error("只接受无真值、无已有权重的输入")
    if set(p.name for p in source.iterdir()) != {
        "images",
        "points3d.ply",
        "transforms_train.json",
        "no_gt_manifest.json",
    }:
        parser.error("输入应只含训练图像、点云、相机表和清单")
    for relative, digest in manifest["files"].items():
        path = source / relative
        if not path.resolve().is_relative_to(source) or sha(path) != digest:
            parser.error(f"清单校验失败 {relative}")
    records = json.loads((source / "transforms_train.json").read_text())["frames"]
    assert [f["source_frame"] for f in records] == manifest["train_frames"]
    if p2:
        assert not set(manifest["train_frames"]) & set(manifest["dev_frames"] + manifest["test_frames"])
    else:
        assert all(i % 10 for i in manifest["train_frames"])
        assert {str(p.relative_to(source)) for p in (source / "images").iterdir()} == {
            k for k in manifest["files"] if k.startswith("images/")
        }

    runtime()
    import numpy as np
    import torch
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from scripts.train_stage1 import Trainer
    from scene.pbr_rasterizer import native_module
    from utils.general_utils import safe_state
    from utils.no_gt_guard import install_no_gt_guard

    core = argparse.ArgumentParser()
    lp, op, pp = ModelParams(core), OptimizationParams(core), PipelineParams(core)
    core.set_defaults(
        source_path=str(source),
        model_path=str(opts.model_path.resolve()),
        is_blender=True,
        eval=True,
        load2gpu_on_the_fly=True,
        resolution=2,
        train_light_folder="images",
        test_light_folder="images",
        gt_alpha_mask_as_scene_mask=True,
        iterations=2 if opts.smoke else 35000,
        densify_until_iter=20000,
        lambda_separation=0.001,
        d_xyz_loss_weight=0.001,
        binarization_warm_up=1000,
        depth_ratio=1.0,
        d_color_reg_loss_weight=0.01,
        start_normal_reg=8000,
        data_device="cuda" if p2 else "cpu",
        quiet=False,
        smoke=opts.smoke,
        save_iterations=[10000, 20000, 30000, 35000] if p2 else [8000, 12000, 16000, 24000, 32000, 35000],
    )
    args = core.parse_args([])
    dataset = lp.extract(args)
    args.model_path = dataset.model_path
    model = Path(dataset.model_path)
    if model.exists() or opts.smoke != ("smoke_test" in model.parts):
        parser.error("需要新模型目录，且冒烟测试须放在 smoke_test 下")
    backend = native_module()
    install_no_gt_guard([source, model])
    safe_state(args.quiet)
    pipe = pp.extract(args)
    pipe.pbr_rasterizer_backend = "lumimotion"
    trainer = Trainer(
        args=args,
        dataset=dataset,
        opt=op.extract(args),
        pipe=pipe,
        testing_iterations=[],
        saving_iterations=sorted(set(args.save_iterations + [args.iterations])),
    )
    assert trainer.scene.loaded_iter is None and trainer.iteration == 1
    assert not trainer.scene.getTestCameras() and len(trainer.scene.getTrainCameras()) == len(records)
    if not p2:
        first = trainer.scene.getTrainCameras()[0]
        assert (first.gt_alpha_mask == 0).any() and (first.gt_alpha_mask == 1).any()
        assert hasattr(first, "observed_saturation_mask")
    else:
        assert len(records) == 117
    positions = {Path(f["file_path"]).stem: torch.tensor(f["transform_matrix"])[:3, 3] for f in records}
    camera_error = max(
        float((c.camera_center.cpu() - positions[c.image_name_train_light]).abs().max())
        for c in trainer.scene.getTrainCameras()
    )
    assert camera_error < 1e-4
    marker = dict(
        status="RUNNING",
        dataset=manifest["dataset"],
        args=vars(args),
        source=str(source),
        model=str(model),
        input_manifest_sha256=sha(source / "no_gt_manifest.json"),
        native_trainer_sha256=sha(Path(__import__("scripts.train_stage1", fromlist=["__file__"]).__file__)),
        train_frames=manifest["train_frames"],
        dev_frames=manifest.get("dev_frames", manifest.get("internal_held_frames")),
        test_frames=manifest.get("test_frames", []),
        weights_loaded=False,
        gt_supervision=False,
        dev_test_images_loaded=False,
        camera_center_max_abs_error=camera_error,
        rasterizer=backend.provenance,
        actual_optimizer_updates=args.iterations - 1,
        native_schedule_note="原生终步保存但不optimizer.step，保持此语义；无PS/Lambertian/提前法线正则",
    )
    (model / ("dynamic_v3_training.json" if p2 else "eldl_v3_training.json")).write_text(
        json.dumps(marker, ensure_ascii=False, indent=2)
    )
    started = time.monotonic()
    audit_path = model / "train_audit.jsonl"
    for _ in range(args.iterations):
        iteration = trainer.iteration
        trainer.train_step()
        assert math.isfinite(trainer.ema_loss_for_log), "损失非有限"
        if iteration == 1 or iteration % 500 == 0 or iteration == args.iterations:
            row = dict(
                iteration=iteration,
                elapsed_seconds=time.monotonic() - started,
                loss_ema=trainer.ema_loss_for_log,
                gaussians=len(trainer.gaussians.get_xyz),
                xyz_finite=bool(torch.isfinite(trainer.gaussians.get_xyz).all()),
                deform_finite=all(
                    bool(torch.isfinite(v).all()) for v in trainer.deform.deform.state_dict().values()
                ),
                gpu_memory_peak_bytes=torch.cuda.max_memory_allocated(),
                gaussian_lrs={g["name"]: g["lr"] for g in trainer.gaussians.optimizer.param_groups},
                deformation_lrs={g["name"]: g["lr"] for g in trainer.deform.optimizer.param_groups},
            )
            assert row["xyz_finite"] and row["deform_finite"]
            with audit_path.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    torch.save(
        dict(
            gaussian_optimizer=trainer.gaussians.optimizer.state_dict(),
            deformation_optimizer=trainer.deform.optimizer.state_dict(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            next_iteration=trainer.iteration,
            actual_updates=args.iterations - 1,
        ),
        model / "optimizer_rng_terminal.pt",
    )
    marker.update(
        status="TRAINING_FINISHED_PENDING_RELOAD_AND_EVALUATION",
        checkpoint_sha256={
            str(p.relative_to(model)): sha(p)
            for p in [
                model / f"point_cloud/iteration_{args.iterations}/point_cloud.ply",
                model / f"deform/iteration_{args.iterations}/deform.pth",
                model / "cfg_args",
            ]
        },
    )
    (model / ("dynamic_v3_training.json" if p2 else "eldl_v3_training.json")).write_text(
        json.dumps(marker, ensure_ascii=False, indent=2)
    )
    (model / "training_finished.json").write_text(json.dumps(marker, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
