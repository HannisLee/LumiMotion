"""冻结模型后执行 TEST15，保留原始统计和可离线复算的数组。"""

import argparse
import hashlib
import os
import sys
import subprocess
import json
from pathlib import Path
from . import adapters


def solar(out, opts):
    raw = Path(opts["raw-data"])
    train = (
        Path(opts["train-source"])
        if "train-source" in opts
        else Path(opts["source"]).parent / "train_source"
    )
    blender = os.environ.get("BLENDER_BIN", "/home/han.li/tools/blender-5.0.1-linux-x64/blender")
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=os.environ.get("BLENDER_LIBS", "/home/han.li/tools/blender-libs"),
        OPENBLAS_NUM_THREADS="1",
    )
    with (out / "solar.log").open("w") as log:
        subprocess.run(
            [
                blender,
                "-t",
                "4",
                "-b",
                "-noaudio",
                "--disable-autoexec",
                raw / "scene_snapshot.blend",
                "--python-exit-code",
                "1",
                "--python",
                Path(__file__).with_name("solar.py"),
                "--",
                out,
                raw,
                train / "transforms_train.json",
            ],
            check=True,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["hotdog", "hotdog_v2", "v3", "p2"])
    parser.add_argument("--iteration", type=int, default=55000)
    for key in (
        "model",
        "out",
        "source",
        "raw-data",
        "snapshot",
        "gt-v1",
        "b00-model",
        "directions",
        "train-directions",
    ):
        parser.add_argument("--" + key, type=Path, required=key in ("model", "out"))
    parser.add_argument("--samples", type=int)
    a = parser.parse_args()
    a.model, a.out = a.model.resolve(), a.out.resolve()
    options = adapters.options(a)
    if (a.out / "legacy").exists() or (a.out / "freeze_sha256.json").exists():
        raise FileExistsError(f"{a.out} 已有评测，请用新目录或通过 evaluation.summary 离线汇总")
    files = list(a.model.glob(f"*/iteration_{a.iteration}/**/*")) + [a.model / "cfg_args"]
    for key in ("directions", "train-directions"):
        if key in options:
            files.append(options[key])
    if not any(p.name == "point_cloud.ply" for p in files):
        raise FileNotFoundError(a.model)
    (a.out / "arrays").mkdir(parents=True)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    (a.out / "freeze_sha256.json").write_text(
        json.dumps(dict(files=hashes, options=options), default=str, indent=2, ensure_ascii=False)
    )
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(a.out / "extensions"))
    os.environ.setdefault("MPLCONFIGDIR", str(a.out / "mpl"))
    os.environ.setdefault("CUDA_HOME", sys.prefix)
    for key, compiler in [("CC", "gcc"), ("CXX", "g++")]:
        binary = Path(sys.prefix) / f"bin/x86_64-conda-linux-gnu-{compiler}"
        if binary.exists():
            os.environ.setdefault(key, str(binary))
    adapters.render(a, options)
    if a.dataset.startswith("hotdog"):
        subprocess.run([sys.executable, "-m", "evaluation.hotdog", a.out], check=True)
    if a.dataset != "v3":

        subprocess.run([sys.executable, "-m", "evaluation.perceptual", a.out], check=True)
        solar(a.out, options)
    from .summary import finish

    finish(a.out, a.dataset)


if __name__ == "__main__":
    run()
