"""动态场景的固定时刻换视角与 Cycles 图像导出。"""

from copy import copy
import numpy as np


def orbit(a, x):
    import torch

    ctx = x["ctx"]
    cam = copy(x["cam"])
    ctx.load_camera(cam)
    # 绕世界 Z 轴转动相机及全部射线，保留原帧时间和世界系太阳。
    rot = cam.camera_center.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    c2w = cam.world_view_transform.T.inverse()
    c2w[:3] = rot @ c2w[:3]
    cam.world_view_transform = c2w.inverse().T.contiguous()
    cam.full_proj_transform = cam.world_view_transform @ cam.projection_matrix
    cam.camera_center = c2w[:3, 3].contiguous()
    for name in ("rays_d", "rays_d_hw", "rays_d_unnormalized", "rays_d_hw_unnormalized"):
        setattr(cam, name, getattr(cam, name) @ rot.T)
    cam.rays_o = cam.camera_center.expand_as(cam.rays_d)
    with torch.random.fork_rng(devices=[0]):
        x["probe"].reset()
        d = x["deform"]
        pkg = x["render_ir"](
            cam,
            ctx.pc,
            x["run_args"],
            ctx.background,
            **{k: d[k] for k in ("d_xyz", "d_rotation", "d_scaling", "d_opacity", "d_color")},
            relight=False,
            training=False,
            env_light=x["env"],
            opt=x["run_args"],
        )
        np.save(
            a.out / "orbit_0080.npy", pkg["render"].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
        )


def attach(a, base, instrument):
    folder = a.out / "relight"
    folder.mkdir()

    def export(x):
        np.savez(
            folder / f"{x['cname']}_{x['fk']}.npz",
            frame=x["cam_k"],
            target=x["gt_srgb"],
            render=x["pred_srgb"],
            foreground=x["fg"],
        )

    base._eval_relight_stage3 = instrument(
        base._eval_relight_stage3, "full_psnrs.append(psnr_from_mse(mse_full))", export
    )
