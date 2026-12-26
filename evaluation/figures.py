"""E1 联系图与 R1 数值图，英文标题避免缺字。"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


def sheet(path, rows, columns):
    fig, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(3 * len(columns), 3 * len(rows) + 0.55),
        layout="constrained",
        squeeze=False,
    )
    for col, (title, cmap, lo, hi) in enumerate(columns):
        axes[0, col].set_title(title)
        for ax, (label, images) in zip(axes[:, col], rows):
            ax.imshow(images[col], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if col == 0:
                ax.set_ylabel(label)
        fig.colorbar(
            ScalarMappable(Normalize(lo, hi), cmap),
            ax=axes[:, col],
            orientation="horizontal",
            fraction=0.05,
            pad=0.015,
        )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw(out, d):
    rows, extras = [], []
    for i in (0, 7, 14):
        frame = f"{10 * (i + 1):04d}"
        target, rgb, r = (d[k][i] for k in ("target", "render", "roughness"))
        cov = d["coverage"][i]
        err = abs(rgb - target).mean(-1)
        alb = d["albedo"][i]
        alb = np.where(alb <= 0.0031308, 12.92 * alb, 1.055 * alb ** (1 / 2.4) - 0.055)
        norm = np.where(cov[..., None], 0.5 * d["normal"][i] + 0.5, 0).clip(0, 1)
        rows.append((frame, [target, rgb, np.ma.masked_where(~cov, r), alb.clip(0, 1), err, norm]))
        if "gt_roughness" in d:
            gt, fg = d["gt_roughness"][i], d["foreground"][i]
            mask = np.full((*fg.shape, 3), 0.82)
            mask[r < 0.2] = [0.05, 0.33, 0.95]
            mask[~(cov & fg)] = 0
            extras.append(
                (
                    frame,
                    [
                        np.ma.masked_where(~fg, gt),
                        np.ma.masked_where(~cov, r),
                        np.ma.masked_where(~(fg & cov), r - gt),
                        mask,
                    ],
                )
            )
    sheet(
        out / "comparison.png",
        rows,
        [
            ("Input | sRGB", "gray", 0, 1),
            ("Render | sRGB", "gray", 0, 1),
            ("Roughness", "viridis", 0, 1),
            ("Albedo | sRGB", "gray", 0, 1),
            ("Render | mean abs. error", "inferno", 0, 1),
            ("Normal | XYZ", "gray", -1, 1),
        ],
    )
    if extras:
        sheet(
            out / "roughness.png",
            extras,
            [
                ("Ground truth", "viridis", 0, 1),
                ("Prediction", "viridis", 0, 1),
                ("Prediction - GT", "coolwarm", -1, 1),
                ("Blue = predicted r < 0.2", "Blues_r", 0, 1),
            ],
        )
    if (out / "orbit_0080.npy").exists():
        sheet(
            out / "orbit_0080.png",
            [("0080", [d["render"][7], np.load(out / "orbit_0080.npy")])],
            [("Capture pose", "gray", 0, 1), ("Orbit +90 degrees", "gray", 0, 1)],
        )
