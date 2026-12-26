"""R1。输入为 H×W 或 N×H×W；各帧独立腐蚀，统计按像素汇总。"""

import numpy as np


def erode(mask):
    mask = np.asarray(mask, bool)
    padded = np.pad(mask, [(0, 0)] * (mask.ndim - 2) + [(1, 1), (1, 1)])
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(-2, -1)).all((-2, -1))


def _rank(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - 0.5 * counts)[inverse]


def _mean(x):
    return float(np.mean(x, dtype=np.float64)) if x.size else None


def _zones(p, g, gl, ma, cov, alb=None, truth=None):
    a, b = gl & cov, ma & cov
    y, z = p[a], p[b]
    u, v = g[a], g[b]
    both = a | b
    result = dict(S=None, spearman=None)
    if y.size and z.size:
        result["S"] = 0.0 if np.ptp(p[both]) == 0 else (_mean(z) - _mean(y)) / (_mean(v) - _mean(u))
    if both.any() and np.ptp(p[both]) and np.ptp(g[both]):
        result["spearman"] = float(np.corrcoef(_rank(p[both]), _rank(g[both]))[0, 1])
    for name, mask, pred, gt in [("glossy", gl, y, u), ("matte", ma, z, v)]:
        result[name] = dict(
            pixels=int(pred.size),
            eligible=int(mask.sum()),
            coverage=_mean(cov[mask]),
            mae=_mean(abs(pred - gt)),
            pred_mean=_mean(pred),
            gt_mean=_mean(gt),
        )
    for t in (0.2, 0.35):
        result[f"recall@{t}"] = _mean(y < t)
        result[f"fp@{t}"] = _mean(z < t)
    if alb is not None and truth is not None:
        result["glossy_albedo_mae"] = _mean(abs(alb[a] - truth[a]))
        if y.size and z.size:
            for key, img in [("pred", alb), ("gt", truth)]:
                result[key + "_albedo_gap"] = _mean(
                    abs(img[a].mean(0, dtype=float) - img[b].mean(0, dtype=float))
                )
    return result


def evaluate(
    pred,
    gt,
    foreground,
    coverage,
    material,
    pairs=None,
    *,
    observable=None,
    albedo=None,
    gt_albedo=None,
    relights=None,
):
    p, g, fg, cov, mid = map(np.asarray, (pred, gt, foreground, coverage, material))
    if p.ndim not in (2, 3) or any(x.shape != p.shape for x in (g, fg, cov, mid)):
        raise ValueError("输入须为同形二维图或三维帧序列")
    fg, cov = fg.astype(bool), cov.astype(bool)
    if albedo is not None:
        albedo = np.asarray(albedo)
    if gt_albedo is not None:
        gt_albedo = np.asarray(gt_albedo)
    gl, ma = erode(fg & (g <= 0.2)), erode(fg & (g >= 0.7))
    if not np.isfinite(p[fg & cov]).all() or not np.isfinite(g[fg]).all():
        raise ValueError("有效像素存在非有限值")

    def section(region):
        valid = fg & cov & region
        masks = gl & region, ma & region
        out = {}
        for label, c in [
            ("model", None),
            ("constant_0.75", 0.75),
            ("constant_1", 1.0),
            ("constant_opt", _mean(g[valid])),
        ]:
            q = p if label == "model" else np.full(g.shape, c if c is not None else 0.0, float)
            alb = albedo if label == "model" else None
            row = _zones(q, g, *masks, cov, alb, gt_albedo)
            diff = q[valid].astype(float) - g[valid]
            row.update(
                constant=c, coverage=_mean(cov[fg & region]), mae=_mean(abs(diff)), mse=_mean(diff**2)
            )
            row["pairs"] = {
                name: _zones(q, g, masks[0] & (mid == i), masks[1] & (mid == j), cov, alb, gt_albedo)
                for name, (i, j) in (pairs or {}).items()
            }
            out[label] = row
        return out

    result = dict(all=section(True), solar=None, relight_glossy_psnr={})
    if observable is not None:
        obs = np.asarray(observable, bool)
        if obs.shape != p.shape:
            raise ValueError("可观测掩码须与测试像素对应")
        result["solar"] = section(obs)
    for name, (render, target) in (relights or {}).items():
        err = (np.asarray(render, dtype=float) - target)[gl & cov]
        result["relight_glossy_psnr"][name] = (
            -10 * np.log10(max(_mean(err**2), 1e-12)) if err.size else None
        )
    return result


def solar_observable(normal, view, sun, visible):
    """首轴为训练视角，各视角已对应到同一组表面点，向量末轴为 XYZ。"""

    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)

    half = unit(unit(np.asarray(view)) + unit(np.asarray(sun)))
    return np.any(
        ((unit(np.asarray(normal)) * half).sum(-1) > np.cos(np.deg2rad(10))) & np.asarray(visible, bool),
        axis=0,
    )
