"""固定估计方向的单 SUN，保留方向表与历史检查点格式。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

UP = (0.0, 0.0, 1.0)  # Blender 世界系 z 轴向上；仅用于切平面标架与方位/仰角展开


# ----------------------------------------------------------------------------- 方向表读写


def read_direction_table(path) -> Dict[str, dict]:
    """读取 GTDirectionalLights 兼容方向 JSON，返回 {四位帧号: light_record}（仅单 SUN）。"""
    data = json.loads(Path(path).read_text())
    frames = data.get("frames", data)
    out = {}
    for key, frame in frames.items():
        if not str(key).isdigit():
            continue
        lights = frame.get("lights", [frame])
        if len(lights) != 1:
            raise ValueError("方案A仅支持每帧单个SUN：" + str(key))
        out[str(int(key)).zfill(4)] = dict(lights[0])
    if not out:
        raise ValueError("方向表为空：" + str(path))
    return out


def tangent_basis(l0: torch.Tensor):
    """为每个单位方向构造正交标架 (u, v, l0)。"""
    up = l0.new_tensor(UP).expand_as(l0)
    alt = l0.new_tensor((1.0, 0.0, 0.0)).expand_as(l0)
    parallel = (l0 * up).sum(-1, keepdim=True).abs() > 0.99
    ref = torch.where(parallel, alt, up)
    u = F.normalize(torch.cross(ref, l0, dim=-1), dim=-1)
    v = F.normalize(torch.cross(l0, u, dim=-1), dim=-1)
    return u, v


def apply_delta(l0, u, v, delta):
    return F.normalize(l0 + delta[..., :1] * u + delta[..., 1:2] * v, dim=-1)


def az_el(d: np.ndarray):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return np.arctan2(d[..., 1], d[..., 0]), np.arcsin(np.clip(d[..., 2], -1.0, 1.0))


def from_az_el(az, el):
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def wrap_angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def interpolate_residuals(
    fit_frames: Sequence[int],
    fit_init: np.ndarray,
    fit_refined: np.ndarray,
    query_frames: Sequence[int],
    query_init: np.ndarray,
) -> np.ndarray:
    """FIT 帧方位/仰角残差按源帧号线性插值（端点外 np.interp 取最近值），加回查询帧初始方向。"""
    order = np.argsort(np.asarray(fit_frames))
    frames = np.asarray(fit_frames, dtype=np.float64)[order]
    az0, el0 = az_el(np.asarray(fit_init, dtype=np.float64)[order])
    az1, el1 = az_el(np.asarray(fit_refined, dtype=np.float64)[order])
    daz, d_el = wrap_angle(az1 - az0), el1 - el0
    q = np.asarray(query_frames, dtype=np.float64)
    qaz, qel = az_el(np.asarray(query_init, dtype=np.float64))
    out = from_az_el(qaz + np.interp(q, frames, daz), qel + np.interp(q, frames, d_el))
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def write_direction_table(path, records: Dict[str, dict], directions: Dict[str, np.ndarray], meta: dict):
    frames = {}
    for key in sorted(records):
        rec = dict(records[key])
        d = np.asarray(directions[key], dtype=np.float64)
        d = d / np.linalg.norm(d)
        rec["light_dir_world"] = [float(x) for x in d]
        frames[key] = rec
    payload = {
        "coordinate_space": "world",
        "gt_directions_used": False,
        "gt_read": False,
        **meta,
        "frames": frames,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    Path(path).write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


# ----------------------------------------------------------------------------- 可微 SUN 方向表


class SunDirectionTable:
    def __init__(
        self,
        records: Dict[str, dict],
        fit_keys: Iterable[str],
        device="cuda",
        lr=1e-3,
        lambda_dir=0.05,
        lambda_smooth=0.05,
        max_delta=math.radians(10.0),
        betas=(0.9, 0.999),
        eps=1e-8,
    ):
        keys = sorted({str(int(k)).zfill(4) for k in fit_keys})
        missing = [k for k in keys if k not in records]
        if missing:
            raise ValueError("初始方向表缺少FIT帧：" + ",".join(missing[:5]))
        self.keys = keys
        self.index = {k: i for i, k in enumerate(keys)}
        self.records = records
        l0 = torch.tensor([records[k]["light_dir_world"] for k in keys], dtype=torch.float32, device=device)
        self.l0 = F.normalize(l0, dim=-1)
        self.u, self.v = tangent_basis(self.l0)
        self.delta = torch.nn.Parameter(torch.zeros(len(keys), 2, device=device), requires_grad=False)
        self.m = torch.zeros_like(self.delta.data)
        self.s = torch.zeros_like(self.delta.data)
        self.steps = torch.zeros(len(keys), dtype=torch.long, device=device)
        self.lr, self.lambda_dir, self.lambda_smooth = lr, lambda_dir, lambda_smooth
        self.max_delta, self.betas, self.eps = max_delta, betas, eps
        self.update_counts = np.zeros(len(keys), dtype=np.int64)

    def direction(self, key: str) -> torch.Tensor:
        i = self.index[str(int(key)).zfill(4)]
        return apply_delta(self.l0[i : i + 1], self.u[i : i + 1], self.v[i : i + 1], self.delta[i : i + 1])

    def all_directions(self) -> torch.Tensor:
        return apply_delta(self.l0, self.u, self.v, self.delta)

    def state_dict(self):
        return dict(
            keys=self.keys,
            delta=self.delta.detach().cpu(),
            m=self.m.cpu(),
            s=self.s.cpu(),
            steps=self.steps.cpu(),
            l0=self.l0.cpu(),
            lr=self.lr,
            lambda_dir=self.lambda_dir,
            lambda_smooth=self.lambda_smooth,
            max_delta=self.max_delta,
        )

    @torch.no_grad()
    def export(self, folder, test_records: Dict[str, dict], meta: dict):
        """写出 FIT 精修方向与 TEST 插值方向（与 scene/pbr_directional.py 格式兼容）。"""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        refined = self.all_directions().double().cpu().numpy()
        init = self.l0.double().cpu().numpy()
        fit_dirs = {k: refined[i] for i, k in enumerate(self.keys)}
        train_sha = write_direction_table(
            folder / "refined_train_directions.json",
            {k: self.records[k] for k in self.keys},
            fit_dirs,
            dict(meta, split="train"),
        )
        tkeys = sorted(test_records)
        tinit = np.array([test_records[k]["light_dir_world"] for k in tkeys], dtype=np.float64)
        tref = interpolate_residuals([int(k) for k in self.keys], init, refined, [int(k) for k in tkeys], tinit)
        test_sha = write_direction_table(
            folder / "refined_test_directions.json",
            test_records,
            {k: tref[i] for i, k in enumerate(tkeys)},
            dict(
                meta,
                split="test",
                interpolation=("FIT帧方位/仰角残差(z-up)按源帧号线性插值，端点外取最近FIT值，加回E4初始方向"),
            ),
        )
        torch.save(self.state_dict(), folder / "sun_delta.pt")
        change_fit = angle_deg(refined, init)
        change_test = angle_deg(tref, tinit)
        summary = dict(
            train_sha256=train_sha,
            test_sha256=test_sha,
            fit_frames=len(self.keys),
            test_frames=len(tkeys),
            fit_change_deg_mean=float(change_fit.mean()),
            fit_change_deg_max=float(change_fit.max()),
            test_change_deg_mean=float(change_test.mean()),
            test_change_deg_max=float(change_test.max()),
            fit_rows_with_updates=int((self.update_counts > 0).sum()),
            updates_per_row_mean=float(self.update_counts.mean()),
        )
        (folder / "sun_directions_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        return summary
