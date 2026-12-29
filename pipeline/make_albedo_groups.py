#!/usr/bin/env python3
"""零真值像素级共享反照率分组脚本：渲染冻结 Stage 3 模型训练帧反照率 -> K-means -> 每帧标签图（255=无效）。

算法严格沿用 1220-42（make_pixel_palette.py）：
- K = 8，特征 [0.15 * log(luminance), r/(r+g+b), g/(r+g+b)]
- 聚类种子 0，最多抽样 200000 像素，8 次重启取 SSE 最小，每次 60 步 Lloyd 迭代
- 前景掩码仅用 alpha > 0.9 且训练输入图自带的 gt_alpha_mask > 0.5（不读任何真值）
- 3x3 邻域标签完全一致才有效，其余置 255
"""

import argparse
from argparse import Namespace
import hashlib
import json
from pathlib import Path

from .config import runtime

if __name__ == "__main__":
    runtime()

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from gaussian_renderer.render_ir import render_ir
from scene.stage2_photometric import frame_key
from scripts.stage2_runtime import FrozenScene


def albedo_features(x: torch.Tensor) -> torch.Tensor:
    lum = x @ x.new_tensor([0.2126, 0.7152, 0.0722])
    chroma = x / x.sum(-1, keepdim=True)
    return torch.stack([0.15 * lum.log(), chroma[..., 0], chroma[..., 1]], -1)


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-8) ** (1.0 / 2.4) - 0.055)


def select_preview_keys(sorted_keys: list) -> list:
    if len(sorted_keys) > 110:
        return [sorted_keys[i] for i in (8, 60, 110)]
    if len(sorted_keys) <= 3:
        return list(sorted_keys)
    idx = [max(0, min(len(sorted_keys) - 1, int(round(p * (len(sorted_keys) - 1))))) for p in (0.07, 0.5, 0.93)]
    return [sorted_keys[i] for i in idx]


def save_preview(path: Path, preview_keys: list, inputs: dict, albedos: dict, valids: dict, labels: dict, palette: np.ndarray):
    lut = np.concatenate([palette.astype(np.float32), np.zeros((256 - len(palette), 3), dtype=np.float32)], axis=0)
    rows = []
    header_h = 28
    for k in preview_keys:
        inp = np.clip(inputs[k], 0.0, 1.0)
        alb_vis = linear_to_srgb_np(albedos[k]) * valids[k][..., None]
        lbl_vis = linear_to_srgb_np(lut[labels[k]])
        h, w = inp.shape[:2]
        row = np.concatenate([inp, alb_vis, lbl_vis], axis=1)
        row_u8 = (row[..., ::-1] * 255.0).clip(0, 255).astype(np.uint8)
        bar = np.zeros((header_h, w * 3, 3), dtype=np.uint8)
        titles = [f"f{k} Input RGB", f"f{k} Learned Albedo (sRGB)", f"f{k} Group Labels (K={len(palette)})"]
        for col, title in enumerate(titles):
            cv2.putText(
                bar,
                title,
                (col * w + 8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        rows.append(np.concatenate([bar, row_u8], axis=0))
    cv2.imwrite(str(path), np.concatenate(rows, axis=0))


def build_albedo_groups(model_dir: Path, iteration: int, output_dir: Path, k: int = 8) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = Namespace(**json.loads((model_dir / "stage2_config.json").read_text()))
    if bool(getattr(cfg, "white_background", False)):
        raise ValueError("make_albedo_groups 要求模型背景为黑色（white_background=False）")
    ctx = FrozenScene(cfg, model_dir, iteration)
    if not bool(torch.all(ctx.background == 0)):
        raise ValueError("make_albedo_groups 要求 ctx.background 全为 0")

    alb, val = {}, {}
    max_unpremul_diff = 0.0
    keys_ordered = [frame_key(cam.image_name_train_light) for cam in ctx.train_cameras]
    preview_keys = select_preview_keys(sorted(keys_ordered))
    preview_set = set(preview_keys)
    preview_inputs = {}

    with torch.no_grad():
        for cam in ctx.train_cameras:
            fkey = frame_key(cam.image_name_train_light)
            ctx.load_camera(cam)
            d = ctx.deformation(cam)
            p = render_ir(
                cam,
                ctx.pc,
                cfg,
                ctx.background,
                d_xyz=d["d_xyz"],
                d_rotation=d["d_rotation"],
                d_scaling=d["d_scaling"],
                d_opacity=d["d_opacity"],
                d_color=d["d_color"],
                material_only=True,
                env_light=torch.nn.Identity(),
                opt=cfg,
            )
            al = p["rend_alpha"][0]
            raw_unpremul = p["base_color_linear_unpremultiplied"].permute(1, 2, 0)
            div_al = p["base_color_linear"].permute(1, 2, 0) / al[..., None].clamp_min(1e-6)
            valid = (al > 0.9) & (cam.gt_alpha_mask[0].to(al.device) > 0.5)
            if bool(valid.any()):
                diff = float((raw_unpremul[valid] - div_al[valid]).abs().max().item())
                if diff > max_unpremul_diff:
                    max_unpremul_diff = diff
            alb[fkey] = raw_unpremul.clamp(1e-4, 1.0)
            val[fkey] = valid
            if fkey in preview_set:
                preview_inputs[fkey] = cam.original_image_train_light.detach().cpu().permute(1, 2, 0).numpy()
            ctx.unload_camera(cam)

    if max_unpremul_diff > 1e-4:
        raise ValueError(f"base_color_linear_unpremultiplied 与 base_color_linear/alpha 偏差过大：{max_unpremul_diff}")

    device = next(iter(alb.values())).device
    g = torch.Generator(device=device).manual_seed(0)
    X = albedo_features(torch.cat([alb[fkey][val[fkey]] for fkey in alb]))
    X = X[torch.randperm(len(X), generator=g, device=device)[:200000]]
    init_pool = X[: min(20000, len(X))]

    best = None
    for _ in range(8):
        C = X[torch.randint(len(X), (1,), generator=g, device=device)]
        while len(C) < k:
            dist2 = torch.cdist(init_pool, C).min(1).values ** 2
            C = torch.cat([C, X[torch.multinomial(dist2, 1, generator=g)]])
        for _ in range(60):
            L = torch.cdist(X, C).argmin(1)
            C = torch.stack([X[L == i].mean(0) if (L == i).any() else C[i] for i in range(k)])
        sse = float((torch.cdist(X, C).min(1).values ** 2).sum().item())
        if best is None or sse < best[0]:
            best = (sse, C.clone())
    C = best[1]

    out, pool = {}, []
    for fkey in alb:
        L = torch.cdist(albedo_features(alb[fkey]).reshape(-1, 3), C).argmin(1).reshape(val[fkey].shape).float()
        L[~val[fkey]] = 99
        P = F.pad(L[None, None], (1, 1, 1, 1), value=99)
        same = (F.max_pool2d(P, 3, 1)[0, 0] == L) & (-F.max_pool2d(-P, 3, 1)[0, 0] == L) & val[fkey]
        out[fkey] = torch.where(same, L, torch.full_like(L, 255)).byte().cpu().numpy()
        pool.append((alb[fkey][same], L[same]))

    A = torch.cat([x for x, _ in pool])
    L_all = torch.cat([y for _, y in pool])
    med = torch.stack([A[L_all == i].median(0).values if (L_all == i).any() else A.new_zeros(3) for i in range(k)])
    med_np = med.cpu().numpy().astype(np.float32)

    labels_path = output_dir / "labels.npz"
    np.savez_compressed(labels_path, palette=med_np, **{f"f{fkey}": v for fkey, v in out.items()})

    preview_albs = {fkey: alb[fkey].cpu().numpy() for fkey in preview_keys}
    preview_vals = {fkey: val[fkey].cpu().numpy().astype(np.float32) for fkey in preview_keys}
    save_preview(output_dir / "preview.png", preview_keys, preview_inputs, preview_albs, preview_vals, out, med_np)

    clusters = []
    for i in range(k):
        sel = A[L_all == i]
        cnt = int(len(sel))
        std_vals = [round(v, 4) for v in sel.std(0).tolist()] if cnt > 1 else [0.0, 0.0, 0.0]
        clusters.append(
            dict(
                id=i,
                pixels=cnt,
                median=[round(v, 4) for v in med[i].tolist()],
                std=std_vals,
            )
        )

    doc = dict(
        gt_read=False,
        model=str(model_dir.resolve()),
        iteration=iteration,
        k=k,
        seed=0,
        restarts=8,
        alpha_threshold=0.9,
        neighborhood=3,
        albedo_source="base_color_linear_unpremultiplied",
        max_unpremul_vs_div_alpha_diff=max_unpremul_diff,
        frames=len(out),
        preview_frames=preview_keys,
        valid_frac=float(np.mean([(v < 255).sum() / max(int(val[fkey].sum().item()), 1) for fkey, v in out.items()])),
        clusters=clusters,
        sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest(),
    )
    (output_dir / "groups.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(doc, ensure_ascii=False, indent=2), flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser(description="从冻结 Stage 3 模型渲染训练帧反照率并做 K-means 分组（零真值）")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--iteration", type=int, default=55000)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    build_albedo_groups(args.model, args.iteration, args.output, args.k)


if __name__ == "__main__":
    main()
