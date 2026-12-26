#!/usr/bin/env python3
"""多机 GPU 状态并行查询工具。

并行查询 38（ushas）与 40（garuda）上的显卡信息（本机直接查，远端通过 ssh 查），
打印每张卡的剩余显存、GPU 利用率、我们自己的进程数、别人的进程数，以及按
《服务器与并行规则》能否继续放任务（自己进程数 < 3 且剩余显存 >= need + 2 GB）。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import getpass
import json
import os
import socket
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

HOST_ALIASES: Dict[str, Tuple[str, str]] = {
    "38": ("38", "ushas"),
    "ushas": ("38", "ushas"),
    "40": ("40", "garuda"),
    "garuda": ("40", "garuda"),
}

MAX_OWN_PROCS_PER_GPU = 3
SAFETY_MARGIN_GB = 2.0

REMOTE_PROBE_CMD = (
    "nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu "
    "--format=csv,noheader,nounits && "
    "echo __COMPUTE_APPS__ && "
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
    "--format=csv,noheader,nounits && "
    "echo __PS_USERS__ && "
    "ps -eo pid=,user="
)


@dataclass
class GPUInfo:
    index: int
    uuid: str
    name: str
    mem_total_mib: int
    mem_used_mib: int
    mem_free_mib: int
    util_pct: int
    own_procs: int = 0
    other_procs: int = 0
    can_launch: bool = False
    reason: str = ""


@dataclass
class HostResult:
    host: str
    display_name: str
    is_local: bool
    ok: bool
    gpus: List[GPUInfo] = field(default_factory=list)
    error: str = ""


def _normalize_hostname(name: str) -> str:
    return name.strip().split(".")[0].lower()


def _resolve_host_display(host: str) -> Tuple[str, str]:
    key = _normalize_hostname(host)
    if key in HOST_ALIASES:
        short, canonical = HOST_ALIASES[key]
        return short, f"{short} ({canonical})"
    return host, host


def _is_local_host(host: str, local_hostname: str) -> bool:
    local_norm = _normalize_hostname(local_hostname)
    host_norm = _normalize_hostname(host)
    if host_norm in ("localhost", "127.0.0.1", local_norm):
        return True
    if host_norm in HOST_ALIASES:
        short, canonical = HOST_ALIASES[host_norm]
        if local_norm in (short, canonical):
            return True
    return False


def _parse_int_safe(raw: str) -> int:
    text = raw.strip()
    if not text or text.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def parse_probe_output(
    stdout: str,
    current_user: str,
    need_gb: float,
) -> List[GPUInfo]:
    """解析 nvidia-smi 与 ps 组合输出，并计算每张卡的放任务判定。"""
    parts_apps = stdout.split("__COMPUTE_APPS__")
    if len(parts_apps) != 2:
        raise ValueError("nvidia-smi 输出格式异常（缺少 __COMPUTE_APPS__ 分隔符）")
    gpu_block = parts_apps[0]
    parts_ps = parts_apps[1].split("__PS_USERS__")
    if len(parts_ps) != 2:
        raise ValueError("输出格式异常（缺少 __PS_USERS__ 分隔符）")
    apps_block, ps_block = parts_ps

    pid_to_user: Dict[int, str] = {}
    for line in ps_block.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split(None, 1)
        if len(fields) == 2 and fields[0].isdigit():
            pid_to_user[int(fields[0])] = fields[1].strip()

    gpus: List[GPUInfo] = []
    uuid_to_gpu: Dict[str, GPUInfo] = {}
    for line in gpu_block.splitlines():
        line = line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 7:
            continue
        gpu = GPUInfo(
            index=_parse_int_safe(cols[0]),
            uuid=cols[1],
            name=cols[2],
            mem_total_mib=_parse_int_safe(cols[3]),
            mem_used_mib=_parse_int_safe(cols[4]),
            mem_free_mib=_parse_int_safe(cols[5]),
            util_pct=_parse_int_safe(cols[6]),
        )
        gpus.append(gpu)
        uuid_to_gpu[gpu.uuid] = gpu

    own_pids_by_gpu: Dict[str, set[int]] = {u: set() for u in uuid_to_gpu}
    other_pids_by_gpu: Dict[str, set[int]] = {u: set() for u in uuid_to_gpu}
    for line in apps_block.splitlines():
        line = line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 2:
            continue
        gpu_uuid = cols[0]
        if gpu_uuid not in uuid_to_gpu:
            continue
        if not cols[1].isdigit():
            continue
        pid = int(cols[1])
        owner = pid_to_user.get(pid)
        if owner == current_user:
            own_pids_by_gpu[gpu_uuid].add(pid)
        else:
            other_pids_by_gpu[gpu_uuid].add(pid)

    required_mib = (need_gb + SAFETY_MARGIN_GB) * 1024.0
    for gpu in gpus:
        gpu.own_procs = len(own_pids_by_gpu[gpu.uuid])
        gpu.other_procs = len(other_pids_by_gpu[gpu.uuid])
        reasons: List[str] = []
        if gpu.own_procs >= MAX_OWN_PROCS_PER_GPU:
            reasons.append(f"己方进程已达上限({gpu.own_procs}/{MAX_OWN_PROCS_PER_GPU})")
        if gpu.mem_free_mib < required_mib:
            reasons.append(
                f"剩余显存不足({gpu.mem_free_mib / 1024.0:.1f}GB < {need_gb + SAFETY_MARGIN_GB:.1f}GB)"
            )
        if reasons:
            gpu.can_launch = False
            gpu.reason = "；".join(reasons)
        else:
            gpu.can_launch = True
            gpu.reason = "满足规则"

    gpus.sort(key=lambda g: g.index)
    return gpus


def query_host(
    host: str,
    current_user: str,
    need_gb: float,
    timeout: int,
    local_hostname: Optional[str] = None,
) -> HostResult:
    if local_hostname is None:
        local_hostname = socket.gethostname()
    _, display_name = _resolve_host_display(host)
    is_local = _is_local_host(host, local_hostname)

    if is_local:
        cmd = ["bash", "-lc", REMOTE_PROBE_CMD]
    else:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={timeout}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            host,
            REMOTE_PROBE_CMD,
        ]

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        mode = "本机查询" if is_local else f"ssh {host}"
        return HostResult(
            host=host,
            display_name=display_name,
            is_local=is_local,
            ok=False,
            error=f"{mode} 超时（>{timeout} 秒）",
        )
    except OSError as exc:
        mode = "本机查询" if is_local else f"ssh {host}"
        return HostResult(
            host=host,
            display_name=display_name,
            is_local=is_local,
            ok=False,
            error=f"{mode} 执行失败：{exc}",
        )

    if res.returncode != 0:
        err_detail = (res.stderr or res.stdout or "").strip()
        if not err_detail:
            err_detail = f"退出码 {res.returncode}"
        mode = "本机查询" if is_local else f"ssh {host}"
        return HostResult(
            host=host,
            display_name=display_name,
            is_local=is_local,
            ok=False,
            error=f"{mode} 失败（退出码 {res.returncode}）：{err_detail}",
        )

    try:
        gpus = parse_probe_output(res.stdout, current_user=current_user, need_gb=need_gb)
    except Exception as exc:
        return HostResult(
            host=host,
            display_name=display_name,
            is_local=is_local,
            ok=False,
            error=f"解析输出失败：{exc}",
        )

    return HostResult(
        host=host,
        display_name=display_name,
        is_local=is_local,
        ok=True,
        gpus=gpus,
    )


def format_report(
    results: List[HostResult],
    current_user: str,
    need_gb: float,
) -> str:
    lines: List[str] = []
    threshold_gb = need_gb + SAFETY_MARGIN_GB
    lines.append(
        f"GPU 状态汇总（当前用户：{current_user}；任务需求：{need_gb:.1f} GB；"
        f"规则门槛：己方进程 < {MAX_OWN_PROCS_PER_GPU} 且 剩余显存 >= {threshold_gb:.1f} GB）"
    )
    lines.append("=" * 88)

    usable_cards: List[str] = []
    for hr in results:
        source_tag = "本机直查" if hr.is_local else f"ssh {hr.host}"
        lines.append(f"\n[{hr.display_name}] ({source_tag})")
        if not hr.ok:
            lines.append(f"  查询失败：{hr.error}")
            continue
        if not hr.gpus:
            lines.append("  未检测到可用 GPU。")
            continue

        lines.append(
            f"  {'GPU':<4} {'型号':<14} {'剩余/总显存(GB)':<18} {'利用率':<7} "
            f"{'己方进程':<8} {'他人进程':<8} {'可放任务':<8} {'说明'}"
        )
        lines.append("  " + "-" * 84)
        for g in hr.gpus:
            free_gb = g.mem_free_mib / 1024.0
            total_gb = g.mem_total_mib / 1024.0
            mem_str = f"{free_gb:5.1f} / {total_gb:5.1f}"
            status_str = "可以" if g.can_launch else "不可"
            lines.append(
                f"  {g.index:<4} {g.name[:14]:<14} {mem_str:<18} {g.util_pct:>3d}%    "
                f"{g.own_procs:<10} {g.other_procs:<10} {status_str:<8} {g.reason}"
            )
            if g.can_launch:
                usable_cards.append(f"{hr.display_name} GPU {g.index}（剩余 {free_gb:.1f} GB）")

    lines.append("\n" + "=" * 88)
    if usable_cards:
        lines.append(f"当前可放任务的卡（共 {len(usable_cards)} 张）：" + "，".join(usable_cards))
    else:
        lines.append("当前没有满足放任务规则的空闲 GPU。")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu_status.py",
        description=(
            "并行查询 38（ushas）与 40（garuda）各张 GPU 的显存、利用率、己方/他人进程数，"
            "并按《服务器与并行规则》判断能否继续放任务（己方进程 < 3 且 剩余显存 >= --need + 2 GB）。"
        ),
        epilog=(
            "示例：\n"
            "  python tools/gpu_status.py --need 12\n"
            "  python tools/gpu_status.py --need 20 --hosts 38 40\n"
            "  python tools/gpu_status.py --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--need",
        type=float,
        default=0.0,
        help="待启动任务预计所需显存（GB，默认 0.0；按规则会额外保留 2 GB 安全余量）。",
    )
    parser.add_argument(
        "--hosts",
        nargs="+",
        default=["38", "40"],
        help="要查询的服务器列表（默认：38 40；本机自动直查，其余走 ssh）。",
    )
    parser.add_argument(
        "--user",
        default=None,
        help="用于区分“己方进程”与“他人进程”的用户名（默认取当前登录用户）。",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=8,
        help="单台服务器 ssh/查询超时时间（秒，默认 8）。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以 JSON 格式输出结果。",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.need < 0:
        print("错误：--need 参数不能为负数。", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("错误：--timeout 参数必须为正整数。", file=sys.stderr)
        return 2

    current_user = args.user or os.environ.get("USER") or getpass.getuser()
    local_hostname = socket.gethostname()

    with ThreadPoolExecutor(max_workers=max(1, len(args.hosts))) as pool:
        futures = [
            pool.submit(
                query_host,
                host=h,
                current_user=current_user,
                need_gb=args.need,
                timeout=args.timeout,
                local_hostname=local_hostname,
            )
            for h in args.hosts
        ]
        results = [f.result() for f in futures]

    if args.as_json:
        payload = {
            "user": current_user,
            "need_gb": args.need,
            "required_free_gb": args.need + SAFETY_MARGIN_GB,
            "max_own_procs": MAX_OWN_PROCS_PER_GPU,
            "hosts": [
                {
                    "host": r.host,
                    "display_name": r.display_name,
                    "is_local": r.is_local,
                    "ok": r.ok,
                    "error": r.error,
                    "gpus": [
                        {
                            "index": g.index,
                            "name": g.name,
                            "mem_total_mib": g.mem_total_mib,
                            "mem_used_mib": g.mem_used_mib,
                            "mem_free_mib": g.mem_free_mib,
                            "util_pct": g.util_pct,
                            "own_procs": g.own_procs,
                            "other_procs": g.other_procs,
                            "can_launch": g.can_launch,
                            "reason": g.reason,
                        }
                        for g in r.gpus
                    ],
                }
                for r in results
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_report(results, current_user=current_user, need_gb=args.need))

    return 0 if any(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
