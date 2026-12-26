"""复用冻结评测实现，仅在每帧已经完成取数的位置添加导出回调。"""

import inspect
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def experiment(prefix):
    (path,) = (ROOT / "output").glob(prefix + "-*")
    return path


def options(a):
    key = a.model.parent.name[:7]
    opts = dict(name=key, model=a.model, iteration=a.iteration, output=a.out / "legacy")
    for kind in ("test", "train"):
        if kind == "train" and a.dataset == "v3":
            continue
        field = "directions" if kind == "test" else "train-directions"
        file = a.model / f"sun_directions/iteration_{a.iteration}/refined_{kind}_directions.json"
        override = getattr(a, field.replace("-", "_"))
        if override or file.exists():
            opts[field] = override or file
    if a.dataset == "p2":
        opts["raw-data"] = ROOT / "data/LH-data/dynamic/LH-dynamic-jjmat-ELDL-bind-orbit3x"
        opts["train-source"] = experiment("1217-39") / "orbit3x/data_train_v1"
        if a.source:
            opts["train-source"] = a.source
    else:
        opts["snapshot"] = a.snapshot or experiment("1115-01") / "snapshot"
        if a.dataset == "v3":
            opts["source"] = a.source or experiment("1107-03") / "test_source"
            opts["gt-v1"] = a.gt_v1 or experiment("1019-01") / "eval_only/gt_v1"
            data = "LH-static-jumpingjacks-ELDL-V3"
        else:
            v2 = a.dataset == "hotdog_v2"
            opts["source"] = (
                a.source or experiment("1214-30" if v2 else "1208-10") / "eval_test15_source"
            )
            opts["b00-model"] = a.b00_model or experiment("1214-31" if v2 else "1208-11") / "model_mlp"
            data = "LH-S-EL-DL-V3-hotdog" + ("-V2" if v2 else "")
            opts["samples"] = 128 if v2 else 512
        opts["raw-data"] = ROOT / "data/LH-data/static" / data
    if a.raw_data:
        opts["raw-data"] = a.raw_data
    if a.samples:
        opts["samples"] = a.samples
    return opts


def capture(a, x):
    import cv2

    frame = f"{x['fnum']:04d}"
    if a.dataset == "p2" and frame == "0080":
        from .dynamic import orbit

        orbit(a, x)
    gt = x.get("gt", {})
    if a.dataset == "v3":
        fg = x["eligible"]
        fields = dict(
            roughness=x["pred_rough"],
            foreground=fg,
            coverage=x["alpha_np"] >= 0.5,
            albedo=x["pred_alb_lin"],
            gt_albedo=x["gt_alb_lin"],
            gt_normal=gt["gt_exr_normal"],
            render=x["pred_geom"]["rgb"],
            target=x["pred_geom"]["target_rgb"],
            visibility=x["gt_sun_vis"],
            gt_points=x["gt_points"],
            points=x["rays"][..., :3] + x["expected_np"][..., None] * x["rays"][..., 3:],
            **{"region_" + k: v for k, v in x["rm"].items()},
        )
    else:
        if a.dataset == "p2":
            mid = gt["mid"]
        else:
            path = x["args"].raw_data / f"material_index/material_index_{frame}.png"
            mid = cv2.resize(cv2.imread(str(path), -1), (400, 400), interpolation=cv2.INTER_NEAREST)
        fields = dict(
            roughness=x["rough_pred"],
            gt_roughness=x["gts_r"][-1],
            foreground=x["elig"],
            coverage=x["cov"],
            material=mid,
            albedo=x["alb_lin"],
            gt_albedo=x["gt_albs"][-1],
            gt_normal=gt.get("gt_nrm", x.get("gt_nrm")),
            render=x["pred_rgb"],
            target=gt.get("target_srgb", x.get("gt_rgb")),
            visibility=x["vsun"],
            points=x["surf_pts"],
            gt_points=gt.get("gt_pts", x.get("gt_pts")),
            object_id=gt.get("oid", x.get("oid")),
        )
        if x.get("mesh_n") is not None:
            fields.update(mesh_normal=x["mesh_n"], mesh_valid=x["mesh_v"])
    np.savez(
        a.out / f"arrays/{frame}.npz",
        normal=x["gs_normal_np"],
        depth_normal=x["dn_np"],
        alpha=x["alpha_np"],
        **fields,
    )


def instrument(fn, anchor, callback):
    # 只在私有命名空间中重建函数，旧仓库保持只读。上游变更时拒绝静默漏帧。
    source = inspect.getsource(fn)
    lines = source.splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.strip() == anchor]
    lines.insert(index + 1, " " * (len(lines[index]) - len(anchor)) + "_export(locals())")
    namespace = dict(fn.__globals__, _export=callback)
    exec(compile("\n".join(lines), inspect.getfile(fn), "exec"), namespace)
    return namespace[fn.__name__]


def render(a, opts):
    r19 = (a.model / f"static_lights/iteration_{a.iteration}/static_lights.json").exists()
    if a.dataset == "p2":
        from LIHAN.scripts.p2s3_1219.evaluate_p2_material_trainfix import base
        from .dynamic import attach

        attach(a, base, instrument)
    elif a.dataset == "v3":
        from LIHAN.scripts.eval4d1128 import evaluate_4d as base
    elif r19:
        from LIHAN.scripts.rough1219 import evaluate_4d_hotdog_r19 as wrapper

        base = wrapper.E
    else:
        from LIHAN.scripts.rough1213 import evaluate_4d_hotdog_r035 as wrapper

        base = wrapper.E
    anchor = ("gt_" if a.dataset == "v3" else "") + "ndl_list.append(gt_ndl)"
    main = instrument(base.main, anchor, lambda x: capture(a, x))
    argv = sys.argv
    try:
        sys.argv = [base.__file__] + [s for k, v in opts.items() for s in ("--" + k, str(v))]
        if r19 and a.dataset.startswith("hotdog"):
            # R19 在调用原评测前才安装额外的光源和分区统计。
            original = base.main

            def with_lights():
                instrument(original, anchor, lambda x: capture(a, x))()

            base.main = with_lights
            try:
                wrapper.main()
            finally:
                base.main = original
            return
        main()
        if a.dataset.startswith("hotdog"):
            wrapper.extra_stats(opts["output"])
    finally:
        sys.argv = argv
