"""离线核对既有 JSON 的每个数值，并用 OpenCV 腐蚀和分帧求和复算 S。"""

import json
import hashlib
import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from .summary import flatten


def check(out):
    metrics = json.loads((out / "metrics.json").read_text())
    original = Path(metrics["legacy_model"]).parent
    baseline = original / ("eval_p2_4d" if metrics["dataset"] == "p2" else "eval4d")
    files = [next(baseline.glob("metrics*.json"))]
    if (baseline / "roughness_r035.json").exists():
        files.append(baseline / "roughness_r035.json")
    current = dict(flatten(metrics))
    diffs = {}
    for file in files:
        prefix = "legacy_" + ("roughness_r035." if file.stem == "roughness_r035" else "")
        for k, value in flatten(json.loads(file.read_text())):
            if type(value) not in (float, int):
                continue
            key = prefix + k
            new = current[key]
            diffs[key] = (value, new, abs(new - value))
    with (out / "alignment.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["字段", "原值", "重算", "绝对差"])
        for k, row in diffs.items():
            w.writerow([k, *row])
    totals = np.zeros((2, 3))
    for frame in sorted((out / "arrays").glob("*.npz")):
        with np.load(frame) as a:
            g, p, fg, c = (a[k] for k in ("gt_roughness", "roughness", "foreground", "coverage"))
            for i, region in enumerate([g <= 0.2, g >= 0.7]):
                m = (
                    cv2.erode(
                        (fg & region).astype("uint8"),
                        np.ones((3, 3), "uint8"),
                        borderType=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ).astype(bool)
                    & c
                )
                totals[i] += [m.sum(), p[m].sum(dtype=float), g[m].sum(dtype=float)]
    means = totals[:, 1:] / totals[:, 0:1]
    s = np.divide(*(means[1] - means[0]))
    assert abs(s - metrics["roughness"]["all"]["model"]["S"]) < 1e-12
    assert all(v["S"] == 0 for k, v in metrics["roughness"]["all"].items() if k != "model")
    assert len(list((out / "relight").glob("*.npz"))) == 30
    assert metrics["roughness"]["solar"]
    for path, sha in json.loads((out / "freeze_sha256.json").read_text())["files"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    report = dict(
        n=len(diffs),
        max_abs=max(v[-1] for k, v in diffs.items() if not k.endswith("_seconds")),
        exceptions={k: v for k, v in diffs.items() if v[-1] >= 1e-4},
        S=s,
        means=means.tolist(),
    )
    (out / "check.json").write_text(json.dumps(report, indent=2))
    print(out.name, report)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        check(Path(arg))
