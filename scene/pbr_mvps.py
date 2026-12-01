"""方案B（1128）：MVPS 伪法线软监督与 B00 3D 位移弱锚定（仅使用无 GT 先验文件）。"""
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F


def quaternion_normal(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), -1)


def mvps_normal_loss(normals, prior_normals, confidence):
    """L = Σ c (1 - |n_GS·n_PS|) / (Σ c + 1e-6)。2DGS 面元法线符号任意，取绝对值；先验已通过防翻转门控。"""
    dot = (F.normalize(normals, dim=-1) * prior_normals).sum(-1).abs().clamp(max=1)
    return (confidence * (1 - dot)).sum() / (confidence.sum() + 1e-6), dot


def displacement_anchor(xyz, source_xyz, sigma):
    """B00 3D 位移弱锚定：mean(‖Δ‖²/σ²)。"""
    return ((xyz - source_xyz) / sigma).square().sum(-1).mean()


class MVPSNormalPrior:
    def __init__(self, path, pc):
        path = Path(path)
        data = torch.load(path, map_location='cuda')
        if int(data['gaussians']) != pc.get_xyz.shape[0]:
            raise ValueError('MVPS 先验高斯数与模型不一致')
        if data.get('gt_read', True):
            raise ValueError('MVPS 先验必须声明 gt_read=False')
        conf = data['conf'].float().cuda()
        self.index = torch.nonzero(conf > 0).flatten()
        self.confidence = conf[self.index]
        self.normals = F.normalize(data['n_ps'].float().cuda()[self.index], dim=-1)
        self.path = str(path.resolve())
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.mode = data.get('mode')
        self.record = dict(path=self.path, sha256=self.sha256, mode=self.mode, gated=int(len(self.index)),
                           confidence_mass=float(self.confidence.sum()), iteration=int(data.get('iteration', -1)))

    def loss(self, pc, d_rotation):
        if len(self.index) == 0:
            zero = pc._rotation.sum() * 0
            return zero, dict(mvps_angle_mean_deg=zero.detach(), mvps_gated=torch.tensor(0.))
        rotation = pc._rotation[self.index]
        if torch.is_tensor(d_rotation):
            rotation = rotation + d_rotation[self.index]
        n = quaternion_normal(rotation)
        value, dot = mvps_normal_loss(n, self.normals, self.confidence)
        with torch.no_grad():
            angle = torch.rad2deg(torch.acos(dot.clamp(-1, 1)))
            mean_angle = (angle * self.confidence).sum() / self.confidence.sum().clamp_min(1e-6)
        return value, dict(mvps_angle_mean_deg=mean_angle, mvps_gated=torch.tensor(float(len(self.index))))
