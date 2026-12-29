"""读取实验配置并沿用核心训练器的默认值。"""

import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys

import yaml


SUN_DEFAULTS = {"sun_angular_radius_deg": 0.0, "sun_disk_samples": 512}
OPTIONAL_DEFAULTS = {
    **SUN_DEFAULTS,
    "oracle_normal_dir": "",
    "oracle_albedo_dir": "",
    "oracle_env_dir": "",
    "albedo_group_labels": "",
    "lambda_albedo_group": 0.0,
}


def runtime():
    prefix = Path(sys.prefix)
    os.environ.setdefault("CUDA_HOME", str(prefix))
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(Path.cwd() / ".torch_extensions"))
    os.environ.setdefault("MAX_JOBS", "4")
    for var, name in [("CC", "gcc"), ("CXX", "g++")]:
        exe = prefix / "bin" / ("x86_64-conda-linux-gnu-" + name)
        if exe.exists():
            os.environ.setdefault(var, str(exe))
    os.environ["CPATH"] = str(prefix / "targets/x86_64-linux/include") + ":" + os.getenv("CPATH", "")


def config_args():
    parser = argparse.ArgumentParser(description="Stage 3 固定估计光向的材质与旋转联合优化")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", nargs="+", default=[], action="extend", metavar="键=值")
    args = parser.parse_args()
    # 旧 YAML 也允许通过 --set 打开圆盘灯或真值法线。
    config = {**OPTIONAL_DEFAULTS, **yaml.safe_load(args.config.read_text())}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or key not in config:
            parser.error(f"配置中不存在该项或缺少等号 {item}")
        config[key] = value if isinstance(config[key], str) else yaml.safe_load(value)
    return config


def architecture(parent):
    node = ast.parse((Path(parent) / "cfg_args").read_text().strip(), mode="eval").body
    if not isinstance(node, ast.Call) or getattr(node.func, "id", "") != "Namespace":
        raise ValueError("父模型配置必须为 Namespace 字面量")
    values = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    return {k: values[k] for k in ["sh_degree", "deform_type", "hyper_dim", "pred_color", "no_binary_separation"]}


def configure(parser, config):
    for key, default in OPTIONAL_DEFAULTS.items():
        config.setdefault(key, default)
    fixed = dict(
        arm="E2",
        env_spec="ss",
        ggx_stable=True,
        sun_is_use_vis=1,
        is_dynamic=True,
        is_blender=True,
        eval=True,
        pbr_rasterizer_backend="lumimotion",
        pbr_optimize_geometry=True,
        wo_indirect=True,
        pbr_freeze_opacity=True,
        load2gpu_on_the_fly=True,
        gt_alpha_mask_as_scene_mask=True,
        train_light_folder="images",
        test_light_folder="images",
    )
    options = {
        "arm_role": str,
        "dataset_tag": str,
        "source_path": str,
        "stage1_model_path": str,
        "pbr_mixed_lights_path": str,
        "init_test_directions": str,
        "model_path": str,
        "iterations": int,
        "load_iter": int,
        "save_iterations": list,
        "resolution": int,
        "diffuse_sample_num": int,
        "trace_num_rays": int,
        "depth_ratio": float,
        "lambda_pbr_plane_normal": float,
        "lambda_pbr_plane_position": float,
        "rough_init": float,
        "rough_lr_mult": float,
        "env_rough_detach": bool,
        "sun_is_beta": float,
        "sun_is_sigma_deg": float,
        "sun_angular_radius_deg": float,
        "sun_disk_samples": int,
        "oracle_normal_dir": str,
        "oracle_albedo_dir": str,
        "oracle_env_dir": str,
        "albedo_group_labels": str,
        "lambda_albedo_group": float,
        "is_refresh_every": int,
        "rot_lr": float,
        "lambda_normal_depth": float,
        "ggx_r_floor": float,
        "dynamic_bvh_rebuild_every": int,
        "r17_tag": str,
        "joint_init_npz": str,
        "joint_tag": str,
        "rough_init_clamp_min": float,
        "rough_init_clamp_max": float,
        "seed": int,
    }
    for key, expected in fixed.items():
        if config.get(key) != expected:
            parser.error(f"参照路径要求 {key}={expected}")
    if set(config) != set(options) | set(fixed):
        parser.error(f"配置字段不匹配 {set(config) ^ (set(options) | set(fixed))}")
    radius = config["sun_angular_radius_deg"]
    if type(radius) not in (int, float) or not 0 <= radius <= 30:
        parser.error("sun_angular_radius_deg 应在 0 到 30 度之间")
    lam_ag = config["lambda_albedo_group"]
    if type(lam_ag) not in (int, float) or not math.isfinite(lam_ag) or lam_ag < 0:
        parser.error("lambda_albedo_group 应为有限非负数")
    for key, kind in options.items():
        if kind is float:
            config[key] = float(config[key])
        if type(config[key]) is not kind:
            parser.error(f"{key} 应为 {kind.__name__}")
    if config["sun_disk_samples"] < 1:
        parser.error("sun_disk_samples 必须是正整数")
    if config["arm_role"] not in ("estimated_light", "oracle_light"):
        parser.error("arm_role 只能是 estimated_light 或 oracle_light")
    oracle = config["arm_role"] == "oracle_light"
    if oracle and "ORACLE" not in str(Path(config["model_path"]).absolute()):
        parser.error("使用真值灯方向时，输出路径必须含 ORACLE")
    if config["oracle_normal_dir"]:
        if not oracle:
            parser.error("使用真值法线时，arm_role 必须为 oracle_light")
        if "ORACLE" not in str(Path(config["model_path"]).absolute()):
            parser.error("使用真值法线时，输出路径必须含 ORACLE")
        normal_root = Path(config["oracle_normal_dir"]).resolve()
        if not (normal_root / "normal_exr").is_dir():
            parser.error(f"真值法线目录不存在：{normal_root / 'normal_exr'}")
        config["oracle_normal_dir"] = str(normal_root)
    if config["oracle_albedo_dir"]:
        if not oracle:
            parser.error("使用真值反照率时，arm_role 必须为 oracle_light")
        if "ORACLE" not in str(Path(config["model_path"]).absolute()):
            parser.error("使用真值反照率时，输出路径必须含 ORACLE")
        albedo_root = Path(config["oracle_albedo_dir"]).resolve()
        if not (albedo_root / "albedo").is_dir():
            parser.error(f"真值反照率目录不存在：{albedo_root / 'albedo'}")
        config["oracle_albedo_dir"] = str(albedo_root)
    if config["oracle_env_dir"]:
        if not oracle:
            parser.error("使用真值环境光时，arm_role 必须为 oracle_light")
        if "ORACLE" not in str(Path(config["model_path"]).absolute()):
            parser.error("使用真值环境光时，输出路径必须含 ORACLE")
        env_root = Path(config["oracle_env_dir"]).resolve()
        if not (env_root / "environment.json").is_file() or not (env_root / "lights.json").is_file():
            parser.error(f"真值环境光目录缺少 environment.json 或 lights.json：{env_root}")
        config["oracle_env_dir"] = str(env_root)
    has_ag_labels = bool(config["albedo_group_labels"])
    has_ag_lambda = config["lambda_albedo_group"] > 0.0
    if has_ag_labels != has_ag_lambda:
        parser.error("albedo_group_labels 和 lambda_albedo_group 必须同时提供或同时不提供")
    if has_ag_labels:
        labels_path = Path(config["albedo_group_labels"]).resolve()
        if not labels_path.is_file():
            parser.error(f"反照率分组标签文件不存在：{labels_path}")
        config["albedo_group_labels"] = str(labels_path)
    if not (
        0 < config["rough_init"] < 1
        and 0 <= config["sun_is_beta"] <= 1
        and config["rot_lr"] > 0
        and config["ggx_r_floor"] > 0
        and config["is_refresh_every"] > 0
        and config["sun_is_sigma_deg"] > 0
        and config["dynamic_bvh_rebuild_every"] >= 0
        and config["lambda_normal_depth"] >= 0
        and 0 < config["rough_init_clamp_min"] < config["rough_init_clamp_max"] < 1
    ):
        parser.error("粗糙度、学习率、正则或采样参数越界")
    if not config["model_path"] or not config["stage1_model_path"]:
        parser.error("必须指定新模型目录与 Stage 1 模型")
    if not all(type(i) is int for i in config["save_iterations"]):
        parser.error("save_iterations 应为整数列表")
    source = Path(config["source_path"])
    if not (source / "points3d.ply").is_file() or (source / "rgbd").exists():
        parser.error("需要已准备好初始点云的 TRAIN 输入目录")
    test = source / "transforms_test.json"
    if test.exists() and json.loads(test.read_text())["frames"]:
        parser.error("训练输入不能包含测试图像")
    for name in ("init_test_directions", "pbr_mixed_lights_path"):
        path = Path(config[name]).resolve()
        if path.name == "lights.json" or not path.is_file():
            parser.error(f"需要估光输出 {name}")
        meta = json.loads(path.read_text())
        if meta.get("gt_read") is not oracle or meta.get("gt_directions_used") is not oracle:
            parser.error("方向表的真值声明与 arm_role 不一致")
        config[name] = str(path)
    if config["joint_init_npz"] and not Path(config["joint_init_npz"]).is_file():
        parser.error("静态联合初值不存在")
    parser.set_defaults(
        **architecture(config["stage1_model_path"]),
        **config,
        pbr_geometry_warmup=min(2000, config["iterations"] - config["load_iter"] - 1),
        pbr_detach_sun_visibility=True,
        gt_read=oracle,
    )
