"""独立子进程对齐。保留原训练日程，在第 300 次 train_step 返回时取样并退出。"""

import argparse
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
OLD = BASE / "LumiMotion-1201-v5v6"
EXTRA = BASE / "LumiMotion-stage2-perlight"
REF = {"p2": "1220-14", "hotdog": "1220-32"}
STEPS = 300


def snapshot(trainer):
    import torch

    tensors = {"gs." + k: v for k, v in vars(trainer.gaussians).items() if isinstance(v, torch.nn.Parameter)}
    tensors.update({"deform." + k: v for k, v in trainer.deform.deform.named_parameters()})
    tensors.update(
        {
            "env.base": trainer.env_light.base,
            "sun.log_intensity": trainer.env_light.mixed_log_intensity,
            "sun.delta": trainer.sun.delta,
        }
    )
    for owner in (trainer.gaussians, trainer.deform, trainer.env_light):
        for group in owner.optimizer.param_groups:
            for param in group["params"]:
                assert any(param is v for v in tensors.values()), group.get("name")
    return {k: v.detach().cpu().clone() for k, v in tensors.items()}


def worker(scene, run, out):
    import torch

    model = str(out / "model_mlp")
    if run == "new":
        module = "pipeline.train_stage3"
        argv = ["--config", f"configs/{scene}_moving_light.yaml", "--set", "model_path=" + model]
        filename = str(ROOT / "pipeline/train_stage3.py")
    else:
        (command,) = (BASE / "output").glob(REF[scene] + "-*/command.txt")
        parts = shlex.split(command.read_text().splitlines()[-1])
        i = parts.index("-m")
        module, argv = parts[i + 1], parts[i + 2 :]
        argv[argv.index("--model_path") + 1] = model
        filename = "hotdog1208/train_hotdog_stage3.py"
    sys.argv = [module, *argv]
    rows = []

    class Complete(Exception):
        pass

    def observe(frame, event, value):
        if event == "call" and frame.f_code.co_name == "train_step":
            trainer = frame.f_locals["self"]
            if trainer.iteration > trainer.load_iter + STEPS:
                raise RuntimeError("拒绝启动第 301 步")
        if event != "return" or frame.f_code.co_name != "train_step":
            return
        fields = frame.f_locals
        trainer = fields["self"]
        if trainer.iteration > trainer.load_iter + STEPS + 1:
            raise RuntimeError("训练步数越界")
        if not frame.f_code.co_filename.endswith(filename) or "result" not in fields:
            return
        it = fields["it"]
        assert it == trainer.load_iter + len(rows) + 1 and trainer.iteration == it + 1
        terms = dict(fields["result"].terms, total=fields["loss"])
        rows.append(dict(it=it, camera=fields["key"], **{k: float(v) for k, v in terms.items()}))
        if len(rows) == STEPS:
            sys.setprofile(None)
            (out / "loss.json").write_text(json.dumps(rows, allow_nan=False, indent=2))
            torch.save(snapshot(trainer), out / "params.pt")
            raise Complete

    sys.setprofile(observe)
    try:
        runpy.run_module(module, run_name="__main__")
    except Complete:
        return
    finally:
        sys.setprofile(None)
    raise RuntimeError("未获得完整的 300 步")


def launch(scene, run, dest):
    cwd = ROOT if run == "new" else OLD
    out = dest / scene / run
    out.mkdir(parents=True)
    env = os.environ.copy()
    prefix = Path(sys.prefix)
    cache = dest / "cache"
    # 新旧构建目录分开，复验时允许复用本次任务已编译的缓存。
    if os.environ.get("PARITY_CACHE"):
        cache = Path(os.environ["PARITY_CACHE"]).resolve()
    for folder in ("tmp", "cuda", "xdg", "old", "new"):
        (cache / folder).mkdir(parents=True, exist_ok=True)
    env.update(
        CUDA_VISIBLE_DEVICES=str(list(REF).index(scene)),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PATH=f"{prefix}/bin:{env['PATH']}",
        CUDA_HOME=str(prefix),
        CPATH=f"{prefix}/targets/x86_64-linux/include:{env.get('CPATH', '')}",
        CC=str(prefix / "bin/x86_64-conda-linux-gnu-gcc"),
        CXX=str(prefix / "bin/x86_64-conda-linux-gnu-g++"),
        TORCH_EXTENSIONS_DIR=str(cache / ("new" if run == "new" else "old")),
        TMPDIR=str(cache / "tmp"),
        XDG_CACHE_HOME=str(cache / "xdg"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(ROOT) if run == "new" else f"{OLD}:{EXTRA}",
        TORCH_CUDA_ARCH_LIST="8.6",
        MAX_JOBS="4",
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        OMP_NUM_THREADS="6",
        MKL_NUM_THREADS="4",
        JOINT_BASE="r17",
        P2S3_SEED="",
        R6_KIND="",
        R6_SEED="",
        R6_FREEZE_KEY="",
        JOINT_SMOKE_NO_DIFFUSE_WARMUP="",
    )
    with (out / "run.log").open("x") as log:
        subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", scene, run, "--output", str(out)],
            cwd=cwd,
            env=env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def compare(folder, strict_steps=False):
    """按分项和参数名分别取最大绝对差，同时保留逐步原始差和逐步超限计数。"""
    import torch

    runs = [folder / name for name in ("old1", "old2", "new")]
    logs = [json.loads((r / "loss.json").read_text()) for r in runs]
    if any(len(rows) != STEPS for rows in logs):
        raise ValueError("步数不符")
    configs = [json.loads((r / "model_mlp/stage2_config.json").read_text()) for r in runs]
    for key in configs[0].keys() & configs[2].keys() - {"model_path"}:
        if not configs[0][key] == configs[1][key] == configs[2][key]:
            raise ValueError(f"配置不同 {key}")
    fields = set(logs[0][0]) - {"it", "camera"}
    if not {"total", "rgb_l1", "normal_depth", "sh_rgb", "env_lower_hemisphere"} <= fields:
        raise ValueError("分项丢失")
    steps = []
    for i, rows in enumerate(zip(*logs), start=35001):
        if any(
            set(r) != fields | {"it", "camera"} or r["it"] != i or r["camera"] != rows[0]["camera"] for r in rows
        ):
            raise ValueError(f"第 {i} 步字段或相机不一致")
        steps.append(
            dict(
                it=i,
                camera=rows[0]["camera"],
                **{k: [abs(rows[0][k] - other[k]) for other in rows[1:]] for k in sorted(fields)},
            )
        )

    def stats(a, b, c):
        if not (a.shape == b.shape == c.shape and a.dtype == b.dtype == c.dtype):
            raise ValueError("张量形状或类型不同")
        x, y = (a.double() - b.double()).abs(), (a.double() - c.double()).abs()
        noise = float(x.max()) if x.numel() else 0.0
        delta = float(y.max()) if y.numel() else 0.0
        return dict(
            shape=list(a.shape),
            old_old_max=noise,
            old_new_max=delta,
            threshold=3 * noise,
            passed=delta <= 3 * noise,
            pointwise_exceed=int((y > 3 * x).sum()),
        )

    losses = {
        k: stats(*(torch.tensor([r[k] for r in rows], dtype=torch.float64) for rows in logs))
        for k in sorted(fields)
    }
    params = [torch.load(r / "params.pt", map_location="cpu", weights_only=True) for r in runs]
    if not params[0] or any(p.keys() != params[0].keys() for p in params):
        raise ValueError("张量集合不一致")
    tensors = {k: stats(*(p[k] for p in params)) for k in sorted(params[0])}
    passed = all(v["passed"] for v in [*losses.values(), *tensors.values()])
    report = dict(
        passed=passed,
        steps=STEPS,
        losses=losses,
        tensors=tensors,
        pointwise_loss_passed=all(v["pointwise_exceed"] == 0 for v in losses.values()),
        columns=["old_old_abs", "old_new_abs"],
        per_step=steps,
    )
    destination = folder / "comparison.json"
    if not destination.exists():
        destination.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        folder.name,
        "按项最大差",
        "PASS" if passed else "FAILED",
        "同一步损失",
        "PASS" if report["pointwise_loss_passed"] else "FAILED",
        losses,
    )
    for name, row in tensors.items():
        if not row["passed"]:
            print(name, row)
    return passed and (not strict_steps or report["pointwise_loss_passed"])


def main():
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="新的对齐目录")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument(
        "--strict-steps", action="store_true", help="额外要求每一步每项损失都不超过同一步旧旧差的三倍"
    )
    args = parser.parse_args()
    dest = args.output.resolve()
    if args.worker:
        worker(*args.worker, dest)
        return
    if not args.compare_only:
        dest.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(2) as pool:
            for name in ("old1", "old2", "new"):
                list(pool.map(lambda scene: launch(scene, name, dest), REF))
    if not all([compare(dest / scene, args.strict_steps) for scene in REF]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
