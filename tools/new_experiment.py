#!/usr/bin/env python3
"""实验编号申请工具。

按项目规范为新实验原子抢号（日本时间月日四位 + 两位序号），自动创建：
1. 锁目录：<LM_OUTPUT_ROOT>/.locks/<日期-序号>（保留不删，防止撞号）
2. 输出目录及 README.md：<LM_OUTPUT_ROOT>/<编号-数据集-特征>/README.md
   （--smoke 模式下位于 <LM_OUTPUT_ROOT>/smoke_test/ 下）
3. 实验文档：<LM_DOC_ROOT>/实验/<编号>-<标题>.md（--smoke 模式不创建）

环境变量覆盖：
- LM_OUTPUT_ROOT：覆盖输出根目录，默认 /home/han.li/reproduce/output
- LM_DOC_ROOT：覆盖文档根目录，默认 /home/han.li/reproduce/LIHAN/DOC
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable, Optional

JST = timezone(timedelta(hours=9))  # 编号、分支名和文档日期一律用日本时间（2026-12-30 改，之前是 UTC）
DEFAULT_OUTPUT_ROOT = Path("/home/han.li/reproduce/output")
DEFAULT_DOC_ROOT = Path("/home/han.li/reproduce/LIHAN/DOC")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _validate_name_part(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"参数 {field_name} 不能为空。")
    if "/" in cleaned or "\\" in cleaned or cleaned in (".", "..") or ".." in cleaned:
        raise ValueError(f"参数 {field_name} 不能包含路径分隔符或 '..'：{value!r}")
    if "\n" in cleaned or "\r" in cleaned:
        raise ValueError(f"参数 {field_name} 不能包含换行符。")
    return cleaned


def _get_git_commit() -> str:
    """只读查询当前代码仓库提交号，不修改任何 git 状态。"""
    try:
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        # 提交号只是 README 里的辅助信息，NFS 或并发下 git 变慢时不应让抢号失败
        pass
    return "待填"


def _scan_max_seq(mmdd: str, directories: Iterable[Path]) -> int:
    pattern = re.compile(rf"^{re.escape(mmdd)}-(\d{{2,}})(?:-|$)")
    max_seq = 0
    for directory in directories:
        if not directory.is_dir():
            continue
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        for name in entries:
            m = pattern.match(name)
            if m:
                seq = int(m.group(1))
                if seq > max_seq:
                    max_seq = seq
    return max_seq


def _prefix_exists_in_dirs(exp_id: str, directories: Iterable[Path]) -> bool:
    prefix = f"{exp_id}-"
    for directory in directories:
        if not directory.is_dir():
            continue
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        for name in entries:
            if name == exp_id or name.startswith(prefix):
                return True
    return False


def _render_readme(
    exp_id: str,
    dataset: str,
    feature: str,
    title: Optional[str],
    output_dir: Path,
    doc_path: Optional[Path],
    git_commit: str,
    smoke: bool,
    created_utc: str,
) -> str:
    heading = title if title else f"{dataset}-{feature}"
    if smoke:
        status = "冒烟测试（启动前）"
        doc_line = "无（`--smoke` 冒烟测试不建实验文档）"
    else:
        status = "启动前"
        doc_line = f"`{doc_path}`"

    return (
        f"# {exp_id} {heading}\n\n"
        f"- **实验编号**：`{exp_id}`\n"
        f"- **状态**：{status}\n"
        f"- **数据集**：`{dataset}`\n"
        f"- **特征**：`{feature}`\n"
        f"- **实验文档**：{doc_line}\n"
        f"- **输出目录**：`{output_dir}`\n"
        f"- **申请时间（UTC）**：`{created_utc}`\n\n"
        f"## 运行记录\n\n"
        f"- **完整命令**：待填\n"
        f"- **代码提交号**：`{git_commit}`（申请编号时自动读取，启动前请核对）\n"
        f"- **服务器**：待填（`38` ushas / `40` garuda）\n"
        f"- **GPU**：待填\n"
        f"- **PID**：待填\n"
        f"- **开始时间（UTC）**：待填\n"
        f"- **结束时间（UTC）**：待填\n"
        f"- **日志路径**：`{output_dir / 'run.log'}`（待填）\n\n"
        f"## 结果与验收\n\n"
        f"- **结论**：待填（PASS / FAILED / 描述性）\n"
        f"- **定量指标**：待填\n"
        f"- **代表图片/视频路径**：待填\n"
        f"- **目检结论**：待填\n"
    )


def _render_experiment_doc(
    exp_id: str,
    title: str,
    dataset: str,
    feature: str,
    output_dir: Path,
    git_commit: str,
) -> str:
    return (
        f"# {exp_id} {title}\n"
        f"状态：启动前\n\n"
        f"## 启动前（提交后不许改）\n"
        f"- 支持的论点：\n"
        f"- 唯一改动的变量：{feature}\n"
        f"- 参照实验：（输出目录）\n"
        f"- 其余相同的条件：数据（{dataset}）、Stage 1 起点、步数、种子、评测版本\n"
        f"- 判据：（数值门槛，写清主指标和护栏指标）\n"
        f"- 预期结果，以及不符合预期时说明什么：\n\n"
        f"## 运行\n"
        f"- 命令：\n"
        f"- 提交号：{git_commit}\n"
        f"- 服务器：\n"
        f"- GPU：\n"
        f"- PID：\n"
        f"- 起止时间：\n"
        f"- 输出目录：`{output_dir}`\n\n"
        f"## 结果\n"
        f"- 一句话结论：\n"
        f"- 指标表（含参照线和种子波动）：\n"
        f"- 图：\n"
        f"- 没验证的部分：\n"
    )


def _write_exclusive(path: Path, content: str, label: str) -> None:
    """以 O_CREAT | O_EXCL 独占写入文件，若已存在则拒绝覆盖。"""
    try:
        with open(path, "x", encoding="utf-8") as f:
            f.write(content)
    except FileExistsError as exc:
        raise FileExistsError(f"拒绝覆盖：目标{label}已存在：{path}") from exc


def allocate_experiment(
    dataset: str,
    feature: str,
    title: Optional[str],
    output_root: Path,
    doc_root: Path,
    smoke: bool = False,
    dry_run: bool = False,
    now_utc: Optional[datetime] = None,
) -> dict:
    dataset = _validate_name_part(dataset, "--dataset")
    feature = _validate_name_part(feature, "--feature")
    if title is not None:
        title = _validate_name_part(title, "--title")
    elif not smoke:
        raise ValueError("正式实验必须提供 --title 参数（仅 --smoke 模式可省略）。")

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    mmdd = now_utc.astimezone(JST).strftime("%m%d")
    created_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    locks_dir = output_root / ".locks"
    smoke_dir = output_root / "smoke_test"
    exp_doc_dir = doc_root / "实验"
    scan_dirs = [output_root, locks_dir, smoke_dir]
    # 文档也占号：规划、报告等目录里同一天的编号不能再用，避免一个编号对应两件事
    if doc_root.is_dir():
        scan_dirs += sorted(d for d in doc_root.iterdir() if d.is_dir())

    max_seq = _scan_max_seq(mmdd, scan_dirs)
    seq = max_seq + 1
    git_commit = _get_git_commit()

    if dry_run:
        while _prefix_exists_in_dirs(f"{mmdd}-{seq:02d}", scan_dirs):
            seq += 1
        exp_id = f"{mmdd}-{seq:02d}"
        dir_name = f"{exp_id}-{dataset}-{feature}"
        target_parent = smoke_dir if smoke else output_root
        target_dir = target_parent / dir_name
        readme_path = target_dir / "README.md"
        doc_path = None if smoke else exp_doc_dir / f"{exp_id}-{title}.md"
        lock_path = locks_dir / exp_id

        conflicts = []
        if target_dir.exists():
            conflicts.append(f"输出目录已存在：{target_dir}")
        if readme_path.exists():
            conflicts.append(f"README 已存在：{readme_path}")
        if doc_path is not None and doc_path.exists():
            conflicts.append(f"实验文档已存在：{doc_path}")
        if conflicts:
            raise FileExistsError("拒绝覆盖（预演检测到冲突）：" + "；".join(conflicts))

        return {
            "exp_id": exp_id,
            "dry_run": True,
            "smoke": smoke,
            "lock_dir": str(lock_path),
            "output_dir": str(target_dir),
            "readme_path": str(readme_path),
            "doc_path": str(doc_path) if doc_path is not None else None,
            "git_commit": git_commit,
        }

    # 真实模式：用 os.mkdir 在 output/.locks/<日期-序号> 原子抢号
    os.makedirs(locks_dir, exist_ok=True)
    while True:
        exp_id = f"{mmdd}-{seq:02d}"
        if _prefix_exists_in_dirs(exp_id, [d for d in scan_dirs if d != locks_dir]):
            seq += 1
            continue
        lock_path = locks_dir / exp_id
        try:
            os.mkdir(lock_path)
            break
        except FileExistsError:
            seq += 1

    dir_name = f"{exp_id}-{dataset}-{feature}"
    target_parent = smoke_dir if smoke else output_root
    target_dir = target_parent / dir_name
    readme_path = target_dir / "README.md"
    doc_path = None if smoke else exp_doc_dir / f"{exp_id}-{title}.md"

    # 写入任何文件前先检查冲突，避免覆盖已有文件或留下残缺目录
    if target_dir.exists():
        raise FileExistsError(f"拒绝覆盖：目标输出目录已存在：{target_dir}")
    if readme_path.exists():
        raise FileExistsError(f"拒绝覆盖：目标 README 已存在：{readme_path}")
    if doc_path is not None and doc_path.exists():
        raise FileExistsError(f"拒绝覆盖：目标实验文档已存在：{doc_path}")

    os.makedirs(target_parent, exist_ok=True)
    if doc_path is not None:
        os.makedirs(exp_doc_dir, exist_ok=True)

    readme_content = _render_readme(
        exp_id=exp_id,
        dataset=dataset,
        feature=feature,
        title=title,
        output_dir=target_dir,
        doc_path=doc_path,
        git_commit=git_commit,
        smoke=smoke,
        created_utc=created_utc,
    )

    if doc_path is not None:
        doc_content = _render_experiment_doc(
            exp_id=exp_id,
            title=title or "",
            dataset=dataset,
            feature=feature,
            output_dir=target_dir,
            git_commit=git_commit,
        )
        _write_exclusive(doc_path, doc_content, "实验文档")

    try:
        os.mkdir(target_dir)
    except FileExistsError as exc:
        raise FileExistsError(f"拒绝覆盖：目标输出目录已存在：{target_dir}") from exc

    _write_exclusive(readme_path, readme_content, "README.md")

    return {
        "exp_id": exp_id,
        "dry_run": False,
        "smoke": smoke,
        "lock_dir": str(lock_path),
        "output_dir": str(target_dir),
        "readme_path": str(readme_path),
        "doc_path": str(doc_path) if doc_path is not None else None,
        "git_commit": git_commit,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="new_experiment.py",
        description=(
            "实验编号原子抢号与脚手架创建工具。\n"
            "自动基于 UTC 当天月日与 output/ 下已有最大号递增抢号，"
            "通过 output/.locks/<日期-序号> 目录保证并发不重号，并创建 README.md 与实验文档。"
        ),
        epilog=(
            "环境变量：\n"
            f"  LM_OUTPUT_ROOT  输出根目录（默认：{DEFAULT_OUTPUT_ROOT}）\n"
            f"  LM_DOC_ROOT     文档根目录（默认：{DEFAULT_DOC_ROOT}，实验文档落在其下的 实验/ 目录）\n\n"
            "示例：\n"
            "  python tools/new_experiment.py --dataset hotdog-V2 --feature 灯不动-Stage3-seed0 --title \"hotdog-V2 灯不动对照\"\n"
            "  python tools/new_experiment.py --dataset hotdog-V2 --feature 冒烟测试 --smoke --dry-run"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="数据集名称（例如：hotdog-V2、P2）。",
    )
    parser.add_argument(
        "--feature",
        required=True,
        help="实验特征短语，用于目录后缀（例如：灯不动-Stage3-seed0）。",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="实验标题，用于生成实验文档文件名与一级标题（--smoke 模式可省略）。",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="冒烟测试模式：创建在 output/smoke_test/ 下，且不建实验文档。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览将申请的编号与路径，不创建锁目录、输出目录或文档。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以 JSON 格式输出结果，方便脚本解析。",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_root = Path(os.environ.get("LM_OUTPUT_ROOT", str(DEFAULT_OUTPUT_ROOT)))
    doc_root = Path(os.environ.get("LM_DOC_ROOT", str(DEFAULT_DOC_ROOT)))

    try:
        result = allocate_experiment(
            dataset=args.dataset,
            feature=args.feature,
            title=args.title,
            output_root=output_root,
            doc_root=doc_root,
            smoke=args.smoke,
            dry_run=args.dry_run,
        )
    except (ValueError, FileExistsError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    mode_label = "【预演模式，未实际写入】" if result["dry_run"] else "【申请成功】"
    print(f"{mode_label} 实验编号：{result['exp_id']}")
    print(f"  锁目录  ：{result['lock_dir']}")
    print(f"  输出目录：{result['output_dir']}")
    print(f"  README  ：{result['readme_path']}")
    if result["doc_path"]:
        print(f"  实验文档：{result['doc_path']}")
    else:
        print("  实验文档：无（冒烟测试模式）")
    print(f"  代码提交：{result['git_commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
