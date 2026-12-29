#!/usr/bin/env python3
"""额度和任务强度的存档。

  python3 tools/usage_log.py record     # 查一次 agy、Claude、Codex 的额度，追加到流水，并打印出来
  python3 tools/usage_log.py report     # 按天汇总，更新 LIHAN/DOC/额度记录.md，并打印出来

- 每小时任务开头自动 record，跳过的那几轮也记；日报开头自动 report。
- 流水：output/派工/usage.csv，一小时一行。时间是日本时间，数字都是“已用百分之几”。
- agy 只报“剩余”，这里换算成“已用”。Codex 没有查询命令，读它最近一次会话留下的数字，可能是旧的。
- 查不到就留空，不猜。只用标准库。
"""
import argparse
import csv
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
OUT = Path("/home/han.li/reproduce/output")
JOBS = OUT / "派工"
LOG = JOBS / "usage.csv"
DOC = Path("/home/han.li/reproduce/LIHAN/DOC")
FIELDS = ["time", "agy_week", "agy_5h", "agy_week_reset", "claude_week", "claude_5h", "claude_week_reset", "codex_week", "codex_seen"]


def run(cmd, env=None):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(JST)


def parse_agy(text):
    """agy usage 的 Gemini 两行：名字、周期、剩余百分比、重置时间，用制表符分开。"""
    row = {}
    for line in text.splitlines():
        cells = line.split("\t")
        if len(cells) < 3 or not cells[0].startswith("Gemini") or not re.fullmatch(r"\d+%", cells[2]):
            continue
        used = 100 - int(cells[2][:-1])
        if cells[1].startswith("Weekly"):
            row["agy_week"] = used
            if len(cells) > 3 and cells[3]:
                row["agy_week_reset"] = utc(cells[3]).strftime("%Y-%m-%d %H:%M")
        elif cells[1].startswith("Five"):
            row["agy_5h"] = used
    return row


def parse_claude(text):
    row = {}
    for key, name in (("claude_5h", "Current session"), ("claude_week", r"Current week \(all models\)")):
        found = re.search(name + r": (\d+)% used", text)
        if found:
            row[key] = int(found[1])
    reset = re.search(r"Current week \(all models\):.*resets (.+?) \(Asia/Tokyo\)", text)
    if reset:
        row["claude_week_reset"] = reset[1]
    return row


def codex_last():
    """最近几个会话文件里最后一次出现的额度。"""
    for file in sorted((Path.home() / ".codex/sessions").glob("*/*/*/*.jsonl"), reverse=True)[:5]:
        for line in reversed(file.read_text(errors="replace").splitlines()):
            if '"rate_limits"' not in line:
                continue
            try:
                item = json.loads(line)
                week = item["payload"]["rate_limits"]["secondary"]
                if datetime.now(timezone.utc).timestamp() > week["resets_at"]:
                    return {}
                seen = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00")).astimezone(JST)
                return {"codex_week": round(week["used_percent"]), "codex_seen": seen.strftime("%Y-%m-%d %H:%M")}
            except (KeyError, TypeError, ValueError):
                continue
    return {}


def record():
    # 长期令牌查不到套餐额度，要走普通登录；重置时间按 TZ 显示
    env = {**{k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_OAUTH_TOKEN"}, "TZ": "Asia/Tokyo"}
    claude = run(["claude", "-p", "/usage", "--strict-mcp-config"], env)
    row = {"time": datetime.now(JST).strftime("%Y-%m-%d %H:%M"), **parse_agy(run(["agy", "usage"])), **parse_claude(claude), **codex_last()}
    new = not LOG.exists()
    with LOG.open("a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    show = lambda key: "没查到" if key not in row else f"{row[key]}%"
    print(f"agy（Gemini）：本周已用 {show('agy_week')}，5 小时已用 {show('agy_5h')}，本周额度 {row.get('agy_week_reset', '时间没查到')} 重置（日本时间）")
    lines = [x.strip() for x in claude.splitlines() if "% used" in x]
    print("Claude：" + ("；".join(lines) if lines else "没查到"))
    print(f"Codex：本周已用 {show('codex_week')}" + (f"（{row['codex_seen']} 的数字）" if "codex_seen" in row else ""))


def used_by_day(rows, key):
    """相邻两次之差按天累加。变小说明重置了，这一段从 0 算起。跨天的一段算到后一天。"""
    total, last = {}, None
    for row in rows:
        if not row.get(key):
            continue
        now = int(row[key])
        if last is not None:
            day = row["time"][:10]
            total[day] = total.get(day, 0) + (now - last if now >= last else now)
        last = now
    return total


def span(start, end):
    """读一对开始、结束时间文件。没有结束标记的，12 小时以内算还在跑。"""
    try:
        a = utc(start.read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        return a, utc(end.read_text().strip())
    except (OSError, ValueError):
        now = datetime.now(JST)
        return (a, now) if now - a < timedelta(hours=12) else None


def report(days):
    rows = list(csv.DictReader(LOG.open())) if LOG.exists() else []
    today = datetime.now(JST).replace(hour=0, minute=0, second=0, microsecond=0)
    dates = [today - timedelta(days=i) for i in range(days)]
    ours = {d.name[:7] for d in (DOC / "实验").glob("*.md") if re.search(r"^负责：自主循环", d.read_text(), re.M)}
    agents = [s for d in JOBS.glob("*/agent_start.txt") if (s := span(d, d.with_name("agent_end.txt")))]
    # 编号的日期在最近几天里的才看，免得把几百个旧目录都扫一遍
    names = {(today - timedelta(days=i)).strftime("%m%d") for i in range(days + 7)}
    runs = [
        s for d in OUT.iterdir() if d.name[:4] in names and d.name[:7] in ours
        for f in d.glob("**/start_time.txt") if (s := span(f, f.with_name("end_time.txt")))
    ]
    log = (JOBS / "rounds/rounds.log").read_text().splitlines() if (JOBS / "rounds/rounds.log").exists() else []
    agy, claude = used_by_day(rows, "agy_week"), used_by_day(rows, "claude_week")
    cell = lambda table, day: f"{table[day]}%" if day in table else "没记录"
    table = [
        "| 日期 | 启动轮次 | 派给 agent 的任务 | 训练次数 | 训练机时 | 平均同时训练 | 什么都没跑的时间 | agy 用掉的周额度 | Claude 用掉的周额度 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for start in dates:
        day, end = start.strftime("%Y-%m-%d"), min(start + timedelta(days=1), datetime.now(JST))
        minutes = max(int((end - start).total_seconds() // 60), 1)
        rounds = sum(x.startswith(day) and " 开始 " in x for x in log)
        if not rounds and day not in agy and day not in claude:
            continue
        hours = sum(max((min(b, end) - max(a, start)).total_seconds(), 0) for a, b in runs) / 3600
        idle = sum(not any(a <= start + timedelta(minutes=m) < b for a, b in agents + runs) for m in range(minutes))
        table.append(
            f"| {day[5:]}{'（到现在）' if start == today else ''} | {rounds} | {sum(start <= a < end for a, _ in agents)} | "
            f"{sum(start <= a < end for a, _ in runs)} | {hours:.1f} | {hours * 60 / minutes:.1f} | {idle * 100 // minutes}% | "
            f"{cell(agy, day)} | {cell(claude, day)} |"
        )
    now = rows[-1] if rows else {}
    value = lambda key: f"{now[key]}%" if now.get(key) else "没查到"
    text = "\n".join([
        "# 额度记录", "",
        "`tools/usage_log.py` 自动生成，每天 07:50 更新，不要手改。日期和时间都是日本时间。想调任务强度，改 [用户建议](用户建议.md) 里的“任务强度”，或在对话、日报回信里说。", "",
        f"**最近一次（{now.get('time', '没有记录')}）**：agy 本周已用 {value('agy_week')}（{now.get('agy_week_reset') or '时间没查到'} 重置），5 小时已用 {value('agy_5h')}；"
        f"Claude 本周已用 {value('claude_week')}（{now.get('claude_week_reset') or '时间没查到'} 重置），5 小时已用 {value('claude_5h')}；Codex 本周已用 {value('codex_week')}（{now.get('codex_seen') or '没有'} 的数字）。", "",
        *table, "",
        "- 任务和训练只算自主循环的。训练机时是各次训练加起来的小时数；38、40 共 8 张卡，和别人共用。",
        "- 自主循环 12-28 晚上 20:50 才开始，那天的数字不能和后面比。",
        "- 额度是整个账号的，也包括你自己开的对话。跨零点那一小时用掉的，算在后一天。",
        "- agy 的额度从 12-30 才开始记，之前的查不到。Claude 12-30 之前的数字取自每轮提示词。", "",
    ])
    (DOC / "额度记录.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record")
    p = sub.add_parser("report")
    p.add_argument("--days", type=int, default=14, help="汇总最近几天，默认 14")
    args = parser.parse_args()
    record() if args.cmd == "record" else report(args.days)


if __name__ == "__main__":
    main()
