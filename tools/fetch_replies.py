#!/usr/bin/env python3
"""收取用户对日报的邮件回复，打印还没处理的，给每小时任务和日报放进提示词。

  python3 tools/fetch_replies.py

- 只认 ~/.config/lumimotion/daily_report_to 里的地址，并且标题或正文里要有日报发出过的回信码
  （~/.config/lumimotion/reply_codes）。发件地址可以伪造，Agent Mail 又不给验证结果，所以要靠回信码。
- 通过的存到 output/派工/replies/<编号>.md；没带回信码的只记时间和标题，不给执行的 Claude 看内容。
- 编号写进 LIHAN/DOC/用户回复.md，就算处理过了，以后不再出现。
- 读邮箱失败不报错退出，会在输出里写明，并照样列出以前收到、还没处理的。
只用标准库。第一行固定是“待处理 N 封，未验证 M 封”。
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

JST = timezone(timedelta(hours=9))
REPO = Path(__file__).resolve().parent.parent
LOOKBACK_DAYS = 14
MAX_CHARS = 8000


class ToText(HTMLParser):
    """HTML 转纯文本；引用的原文每行前面加“> ”。"""
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "blockquote", "table", "ul", "ol", "hr"}
    HIDE = {"style", "script", "head", "title"}

    def __init__(self):
        super().__init__()
        self.lines, self.cur, self.quote, self.hide = [], "", 0, 0

    def flush(self):
        self.lines.append(("> " if self.quote else "") + " ".join(self.cur.split()))
        self.cur = ""

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.flush()
        self.quote += tag == "blockquote"
        self.hide += tag in self.HIDE

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self.flush()
        if tag == "blockquote":
            self.quote = max(0, self.quote - 1)
        if tag in self.HIDE:
            self.hide = max(0, self.hide - 1)

    def handle_data(self, data):
        if not self.hide:
            self.cur += data


def to_text(body, fmt):
    if fmt.upper() == "HTML" or re.search(r"<(div|p|br|html|body)\b", body, re.I):
        parser = ToText()
        parser.feed(body)
        parser.flush()
        body = "\n".join(parser.lines)
    body = re.sub(r"(?m)^(> )?[ \t]*$", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body if len(body) <= MAX_CHARS else body[:MAX_CHARS] + "\n（后面太长，已截断）"


def mail(*args):
    env = {**os.environ, "AGENTLY_WORKSPACE": "claude"}
    p = subprocess.run(["agently-cli", "message", *args], capture_output=True, text=True, timeout=45, env=env)
    try:
        d = json.loads(p.stdout)
    except ValueError:
        d = {}
    if p.returncode or not d.get("ok"):
        why = (d.get("error") or {}).get("message") or p.stderr.strip()[-200:]
        raise RuntimeError(f"agently-cli 退出码 {p.returncode}：{why}")
    return d["data"]


def listing(folder):
    after = (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cursor = []
    for _ in range(10):
        page = mail("+list", "--dir", folder, "--after", after, "--limit", "50", *cursor)
        yield from page.get("data") or []
        info = page.get("pagination") or {}
        if not info.get("has_more"):
            return
        cursor = ["--cursor", info["next_cursor"]]


def read_lines(path):
    return [x.strip() for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def fetch(out, conf):
    owners = {x.lower() for x in read_lines(conf / "daily_report_to") if "@" in x and not x.startswith("#")}
    codes = [x.split()[-1] for x in read_lines(conf / "reply_codes")]
    # 垃圾箱也看：回信码对得上就是真的，免得回复被误判后没人理
    for folder in ("inbox", "spam"):
        for m in listing(folder):
            if m["from"]["email"].lower() not in owners:
                continue
            when = datetime.fromisoformat(m["created_at"].replace("Z", "+00:00")).astimezone(JST)
            rid = f"R{when:%m%d-%H%M}-{hashlib.sha1(m['message_id'].encode()).hexdigest()[:4]}"
            if (out / f"{rid}.md").exists() or (out / "未验证" / f"{rid}.md").exists():
                continue
            d = mail("+read", "--id", m["message_id"])
            text = to_text(d.get("body") or "", d.get("body_format") or "")
            verified = any(c in d.get("subject", "") or c in text for c in codes)
            files = "、".join(a.get("filename", "?") for a in d.get("attachments") or [])
            page = f"时间：{when:%F %H:%M}（日本时间）\n标题：{d.get('subject', '')}\n"
            page += f"附件（没有下载）：{files}\n" if files else ""
            page += "\n" + text + "\n"
            for c in codes:   # 存档和提示词里不留回信码
                page = page.replace(c, "已核对")
            path = (out if verified else out / "未验证") / f"{rid}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(page)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "output/派工/replies", help="存回复的目录")
    ap.add_argument("--conf", type=Path, default=Path.home() / ".config/lumimotion", help="收件人和回信码所在目录")
    ap.add_argument("--ledger", type=Path, default=REPO / "LIHAN/DOC/用户回复.md", help="处理记录")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    problem = ""
    try:
        fetch(a.out, a.conf)
    except (RuntimeError, OSError, subprocess.TimeoutExpired, KeyError, ValueError) as e:
        problem = f"**注意：这次没能读完邮箱，可能漏了新回复：{e}**\n"
    done = a.ledger.read_text() if a.ledger.exists() else ""
    todo = [p for p in sorted(a.out.glob("R*.md")) if p.stem not in done]
    doubt = [p for p in sorted((a.out / "未验证").glob("R*.md")) if p.stem not in done]
    print(f"待处理 {len(todo)} 封，未验证 {len(doubt)} 封")
    if problem:
        print("\n" + problem)
    for p in todo:
        print(f"\n### 回复 {p.stem}\n\n{p.read_text()}")
    if doubt:
        print("\n### 没带回信码的来信（内容不给看，请用户确认是不是本人）\n")
        for p in doubt:
            head = p.read_text().splitlines()
            print(f"- {p.stem}：{head[0]}，{head[1]}")


if __name__ == "__main__":
    main()
