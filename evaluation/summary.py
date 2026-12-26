"""只读逐帧缓存，汇总统一指标。"""

import csv
import json
from pathlib import Path
import numpy as np
from .roughness import evaluate, erode


def flatten(data, prefix=""):
    if isinstance(data, (dict, list)):
        items = data.items() if isinstance(data, dict) else enumerate(data)
        for k, v in items:
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix, data


def psnr(error):
    return (
        float(-10 * np.log10(max(float(np.mean(error.astype(float) ** 2)), 1e-12)))
        if error.size
        else None
    )


def regions(d, dataset):
    fg = d["foreground"]
    groups = {"foreground": fg}
    if "object_id" in d:
        ids = (
            dict(human=[1, 2, 3], footwear=[4, 5], platform=[6], spheres=[7, 8, 9, 10])
            if dataset == "p2"
            else dict(object=[2, 3, 4, 6, 7, 8, 9], plate=[1], platform=[5])
        )
        groups.update({name: fg & np.isin(d["object_id"], idx) for name, idx in ids.items()})
    groups.update({k[7:]: v for k, v in d.items() if k.startswith("region_")})
    return groups


def geometry(d, groups):
    out = {}
    if "points" in d:
        dist = np.linalg.norm(d["points"] - d["gt_points"], axis=-1) * 1000
        for name, mask in groups.items():
            v = mask & d["coverage"] & np.isfinite(dist)
            out[name] = dict(
                mae_mm=float(dist[v].mean()) if v.any() else None,
                hit_2cm=int((v & (dist <= 20)).sum()) / max(int(mask.sum()), 1),
            )
    return out


def finish(out, dataset):
    legacy = out / "legacy"
    old = json.loads(next(legacy.glob("metrics_*.json")).read_text())
    data = {"legacy_" + k: v for k, v in old.items()}
    for file in ("roughness_r035", "static_lights_eval"):
        if (legacy / (file + ".json")).exists():
            data["legacy_" + file] = json.loads((legacy / (file + ".json")).read_text())
    frames = [out / f"arrays/{i:04d}.npz" for i in range(10, 151, 10)]
    with np.load(frames[0]) as first:
        keys = first.files
    d = {}
    for i, file in enumerate(frames):
        with np.load(file) as frame:
            for key in keys:
                arr = frame[key]
                if i == 0:
                    d[key] = np.empty((15, *arr.shape), arr.dtype)
                d[key][i] = arr
    groups = regions(d, dataset)
    data.update(dataset=dataset, geometry=geometry(d, groups))
    data["reconstruction_psnr"] = {
        k: psnr((d["render"] - d["target"])[mask]) for k, mask in groups.items()
    }
    data["reconstruction_psnr"]["full"] = psnr(d["render"] - d["target"])
    data["albedo"] = old.get("dim1_material", {}).get("albedo")
    data["lighting"] = old.get("dim2_lighting")
    data["geometry"]["normal_and_overlap"] = old.get("dim4_geometry")
    if "gt_roughness" in d:
        pairs = (
            dict(torso_sleeve=(3, 4), white=(9, 10), red=(11, 12))
            if dataset == "p2"
            else dict(white=(6, 7), red=(8, 9))
        )
        obs = out / "solar.npy"
        r = evaluate(
            d["roughness"],
            d["gt_roughness"],
            d["foreground"],
            d["coverage"],
            d["material"],
            pairs,
            albedo=d["albedo"],
            gt_albedo=d["gt_albedo"],
            observable=np.load(obs) if obs.exists() else None,
        )
        data["roughness"] = r
        if not obs.exists():
            r["solar_status"] = "缺少训练视角到测试表面点的可见性对应"
        gl = erode(d["foreground"] & (d["gt_roughness"] <= 0.2)) & d["coverage"]
        data["relight"] = {}
        quality = out / "perceptual.json"
        if quality.exists():
            data["relight_full_image"] = json.loads(quality.read_text())
        for name in ("R1_hdr_warm", "R5_point_fixed"):
            files = sorted((out / "relight").glob(name + "_*.npz"))
            if not files:
                continue
            if len(files) != 15:
                raise ValueError(f"{name} 缺帧")
            errors, idx = [], []
            for file in files:
                with np.load(file) as frame:
                    errors.append(frame["render"] - frame["target"])
                    idx.append(int(frame["frame"].item()) // 10 - 1)
            errors = np.stack(errors)
            scores = {k: psnr(errors[m[idx]]) for k, m in groups.items()}
            scores["glossy"] = psnr(errors[gl[idx]])
            data["relight"][name] = scores
            r["relight_glossy_psnr"][name] = scores["glossy"]
    else:
        data["roughness"] = dict(status="无粗糙度真值")
    (out / "metrics.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(flatten(data))
    from .figures import draw

    draw(out, d)


if __name__ == "__main__":
    import sys

    finish(Path(sys.argv[1]), sys.argv[2])
