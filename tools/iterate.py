#!/usr/bin/env python3
"""自主迭代的两个只读工具。规则见 LIHAN/DOC/指导/自主迭代SOP.md。

  python3 tools/iterate.py status                  # 每轮开头看：要不要跳过、派出去的活、各实验跑到哪
  python3 tools/iterate.py score <eval目录> ...     # 从 metrics.json 取进度指标，按 E3/R2 口径出表

只读 output/ 和 LIHAN/DOC/实验/，不改任何文件，只用标准库。
"""

import argparse
import json
import re
import socket
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path("/home/han.li/reproduce/output")
JOBS = OUT / "派工"
DOC = Path("/home/han.li/reproduce/LIHAN/DOC/实验")
HOSTS = {"ushas": "38", "garuda": "40"}


def get(data, path):
    for key in path.split("|"):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def fmt(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def normals(metrics):
    """物体（hotdog）或人体（P2）的 高斯/深度/网格 法线条件误差，和三者里最低的覆盖率。

    分区名 human 是沿用的旧名，在 hotdog 上指热狗加四颗球。hotdog 的评测没有网格法线。
    """
    region = get(metrics, "geometry|normal_and_overlap|regions|human") or get(
        metrics, "geometry|normal_and_overlap|human"
    )
    errors, coverage = [], []
    for kind in ("gs_normal", "depth_normal", "mesh_normal"):
        item = (region or {}).get(kind) or {}
        errors.append(fmt(item.get("mae_deg", item.get("conditional_frame_mean_deg")), 1))
        if item.get("coverage") is not None:
            coverage.append(item["coverage"])
    return " / ".join(errors), fmt(min(coverage) if coverage else None, 3)


def score(paths):
    skipped = []
    print("| 结果 | S | 漏检@0.35 | 漏检@0.2 | 误报@0.35 | 法线 高斯/深度/网格 | 最低覆盖率 | 反照率 | 重光照 环境图 / 点光 | 高光区 环境图 / 点光 | 重建 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for path in paths:
        file = path if path.name == "metrics.json" else path / "metrics.json"
        if not file.is_file():
            skipped.append(str(path))
            continue
        m = json.loads(file.read_text())
        rough = get(m, "roughness|all|model") or {}
        miss = [None if rough.get(k) is None else 1 - rough[k] for k in ("recall@0.35", "recall@0.2")]
        normal, coverage = normals(m)
        parent = file.resolve().parent
        name = str(parent.relative_to(OUT.resolve())) if OUT.resolve() in parent.parents else str(parent)
        cells = [
            name,
            fmt(rough.get("S"), 3),
            *(fmt(x, 3) for x in miss),
            fmt(rough.get("fp@0.35"), 4),
            normal,
            coverage,
            fmt(get(m, "albedo|modes|scale_invariant|foreground|srgb_psnr_pixel"), 2),
            *(
                " / ".join(fmt(get(m, f"relight|{light}|{zone}"), 2) for light in ("R1_hdr_warm", "R5_point_fixed"))
                for zone in ("foreground", "glossy")
            ),
            fmt(get(m, "reconstruction_psnr|foreground"), 2),
        ]
        print("| " + " | ".join(cells) + " |")
    print("\nPSNR 都按像素汇总。法线是有效像素上的误差，和覆盖率一起看；hotdog 没有网格法线。")
    for path in skipped:
        print(f"跳过，没有 metrics.json：{path}")


def age(path):
    hours = (datetime.now(timezone.utc).timestamp() - path.stat().st_mtime) / 3600
    return f"{hours:.1f} 小时前"


def processes(host):
    cmd = "ps -u $(whoami) -o etime=,args= | grep -E 'run_stage3.sh|pipeline.train_stage|evaluation.run|run_[a-z0-9_]+.sh|blender .*-b|agy -p|codex exec' | grep -v grep"
    if socket.gethostname().split(".")[0] != host:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOSTS[host], cmd]
    else:
        cmd = ["bash", "-c", cmd]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
    except subprocess.TimeoutExpired:
        return None
    if done.returncode not in (0, 1):
        return None
    return [line.strip() for line in done.stdout.splitlines() if "ps -u" not in line]


def dispatched(running):
    """派给 agy / Codex 的任务。running 是两台机器的进程，查不到的那台为 None。"""
    lines, busy = [], 0
    for book in sorted(JOBS.glob("*/任务书.md")):
        job = book.parent
        done, info = job / "agent_exitcode.txt", job / "dispatch.txt"
        if not info.exists():
            state = "任务书写好了，还没派"
        elif done.exists():
            code = done.read_text().strip()
            state = "超时被停" if code == "124" else f"结束，退出码 {code}"
            state += "，有交付" if (job / "交付.md").exists() else "，没有交付.md"
            state += "，已验收" if (job / "验收.md").exists() else "，**等验收**"
        else:
            found = running[re.search(r"host=(\S+)", info.read_text())[1]]
            alive = found is None or any(str(job) in line for line in found)
            busy += alive
            state = "在跑" if alive else "没有结束标记，进程也不在了：中断"
        who = info.read_text().split()[0] if info.exists() else ""
        lines.append(f"- {job.name}｜{who}｜{state}")
    return lines, busy


def status(days):
    running = {host: processes(host) for host in HOSTS}
    jobs, agents = dispatched(running)
    mine = [d.name[:7] for d in DOC.glob("*.md") if re.search(r"^负责：自主循环", d.read_text(), re.M)]
    work = sum(
        "/run_stage3.sh" in line or "blender" in line.lower() or "evaluation.run" in line
        for found in running.values() for line in found or [] if any(f"output/{i}-" in line for i in mine)
    )
    lost = [host for host, found in running.items() if found is None]
    print(f"## 自主循环自己的任务：agent 在跑 {agents} 个，训练或渲染进程 {work} 个")
    print("结论：" + ("还在跑，这轮跳过" if agents or work else "没有在跑，这轮要验收和派工"))
    if lost:
        print(f"注意：{'、'.join(lost)} 查不到，结论可能不准")
    print("\n".join(jobs) or "- 还没有派过工")
    print()
    print("## 实验文档（负责人没写的，都算别的会话或用户的，不要动）")
    now = datetime.now(timezone.utc).timestamp()
    for doc in sorted(DOC.glob("*.md")):
        text = doc.read_text()
        if (now - doc.stat().st_mtime) / 86400 > days:
            continue
        state = re.search(r"^状态：(.*)$", text, re.M)
        owner = re.search(r"^负责：(.*)$", text, re.M)
        print(f"- {doc.name[:-3]}｜负责：{owner[1] if owner else '没写'}｜{state[1] if state else '没有状态行'}")

    print("\n## 训练目录")
    # 编号只有月日，跨年会从 1231 变成 0101，所以按最近 30 天的日期找
    recent = {(datetime.now(timezone(timedelta(hours=9))) - timedelta(days=i)).strftime("%m%d") for i in range(30)}
    for start in sorted(f for d in OUT.iterdir() if d.name[:4] in recent for f in d.glob("**/start_time.txt")):
        run = start.parent
        if (now - start.stat().st_mtime) / 86400 > days or "smoke_test" in run.parts:
            continue
        code, ev = run / "exitcode.txt", run / "eval_exitcode.txt"
        if not code.exists():
            state = "没有结束标记（在跑，或中断了，对照下面的进程）"
        elif code.read_text().strip() != "0":
            state = f"训练失败，退出码 {code.read_text().strip()}，{age(code)}"
        elif not ev.exists():
            state = f"训练完成，没有评测标记，{age(code)}"
        elif ev.read_text().strip() != "0":
            state = f"评测失败，退出码 {ev.read_text().strip()}，{age(ev)}"
        else:
            state = f"评测完成，{age(ev)}"
        print(f"- {run.relative_to(OUT)}：{state}")

    for host in HOSTS:
        found = running[host]
        print(f"\n## 进程 {host}（{HOSTS[host]}）")
        if found is None:
            print("- 查不到（连接失败或超时），不能当作没有进程")
        elif not found:
            print("- 没有")
        for line in found or []:
            print("- " + line[:200])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status")
    p.add_argument("--days", type=float, default=2, help="只看最近几天有改动的，默认 2")
    p = sub.add_parser("score")
    p.add_argument("paths", nargs="+", type=Path)
    a = parser.parse_args()
    status(a.days) if a.cmd == "status" else score(a.paths)


if __name__ == "__main__":
    main()
