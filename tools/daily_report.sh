#!/usr/bin/env bash
# 每日汇报：由 garuda 的 crontab 每天 07:50（日本时间）叫一次，写好后等到 08:00 用 Agent Mail 发出。
# 说明见 LIHAN/DOC/指导/日报与邮件.md。
#   手动：bash tools/daily_report.sh --draft   只写不发
#         bash tools/daily_report.sh --now     写好马上发
#   收件人：~/.config/lumimotion/daily_report_to（一行一个地址，不进仓库）
#   存档：output/派工/daily/<日期>.md    流水：output/派工/daily/daily.log
set -u
MODE=${1:-cron}
case "$MODE" in cron|--draft|--now) ;; *) echo "用法：daily_report.sh [--draft|--now]"; exit 2 ;; esac
R=/home/han.li/reproduce; REPO=$R/LumiMotion-mainline; JOBS=$R/output/派工; ROUNDS=$JOBS/rounds; OUT=$JOBS/daily
export HOME=/home/han.li USER=han.li LANG=C.UTF-8 TZ=Asia/Tokyo
export PATH=$HOME/.local/bin:$HOME/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
# agently-cli 按调用它的 agent 分开存账号；授权是在 Claude Code 里做的，crontab 里要指明，否则显示没登录
export AGENTLY_WORKSPACE=claude
mkdir -p "$OUT"; cd "$REPO" || exit 1
note(){ echo "$(date '+%F %T') $*" | tee -a "$OUT/daily.log"; }

exec 8>"/tmp/$USER-daily-report.lock"
flock -n 8 || { note "跳过：另一份日报正在写"; exit 0; }

DAY=$(date +%F)
SINCE="$(date -d yesterday +%F) 08:00"
# 手动运行不占用定时那份的文件名，也不覆盖以前的
NAME=$DAY; [ "$MODE" = cron ] || NAME=$DAY-手动-$(date +%H%M%S)
[ -e "$OUT/$NAME.md" ] && { note "跳过：$NAME.md 已经存在"; exit 0; }

# 1. 收集材料。先更新按天的额度记录，定时那份顺手提交，这样有存档
QUOTA=$(python3 tools/usage_log.py report 2>&1)
[ "$MODE" = cron ] && git -C LIHAN add DOC/额度记录.md && git -C LIHAN commit -q -m "额度记录：$DAY" -- DOC/额度记录.md
mapfile -t REPORTS < <(find "$ROUNDS" -maxdepth 1 -name '*.md' ! -name '*.prompt.md' -newermt "$SINCE" | sort)
raw_reports(){ [ ${#REPORTS[@]} -gt 0 ] || echo "这段时间没有启动过任何一轮。"; for f in "${REPORTS[@]}"; do printf '\n### 轮次 %s\n\n' "$(basename "$f" .md)"; cat "$f"; done; }
LOGLINES=$(awk -v s="$SINCE" 'substr($0,1,16) >= s' "$ROUNDS/rounds.log")
OLD=$(git -C LIHAN rev-list -1 --before="$SINCE +0900" HEAD)
{ cat tools/daily_prompt.md
  printf '\n\n# 材料\n\n## 统计时段\n%s 到 %s（日本时间）\n' "$SINCE" "$(date '+%F %H:%M')"
  [ -e "$JOBS/PAUSE" ] && printf '\n**自主循环现在是暂停状态（有 PAUSE 文件）。**\n'
  printf '\n## 用户建议\n'; cat LIHAN/DOC/用户建议.md
  printf '\n## 读邮件的流水\n'; awk -v s="$SINCE" 'substr($0,1,16) >= s' "$JOBS/replies/mail.log" 2>/dev/null
  printf '\n## 额度记录\n%s\n' "$QUOTA"
  printf '\n## 每小时流水\n%s\n' "${LOGLINES:-没有任何记录，定时任务可能没在运行}"
  printf '\n## 每轮报告\n'; raw_reports
  printf '\n## 时段开始时的《当前状态》\n'; git -C LIHAN show "$OLD:DOC/当前状态.md" 2>/dev/null || echo "没查到"
  printf '\n## 现在的《当前状态》\n'; cat LIHAN/DOC/当前状态.md
  printf '\n## 状态检查（刚刚运行的）\n'; python3 tools/iterate.py status 2>&1
} > "$OUT/$NAME.prompt.txt"

# 2. 写日报。只给读文件的工具，写不坏任何东西
TOKEN=$HOME/.config/lumimotion/claude_token
if [ -s "$TOKEN" ]; then
  KEY=$(tr -d '[:space:]' < "$TOKEN")
  case "$KEY" in sk-ant-oat*) export CLAUDE_CODE_OAUTH_TOKEN="$KEY" ;; esac
  unset KEY
fi
timeout 9m claude -p -n "每日汇报 $DAY" --model claude-opus-5-6 --tools "Read,Grep,Glob" --add-dir "$R/LIHAN" --add-dir "$R/output" --permission-mode bypassPermissions --permission-prompts none \
  --strict-mcp-config --output-format json < "$OUT/$NAME.prompt.txt" > "$OUT/$NAME.json" 2> "$OUT/$NAME.err" 8>&-
if python3 - "$OUT/$NAME" <<'PY'
import json, sys
base = sys.argv[1]
try:
    d = json.load(open(base + ".json")); d = d[-1] if isinstance(d, list) else d
except ValueError:
    sys.exit(1)
text = (d.get("result") or "").strip()
if d.get("is_error") or len(text) < 100:
    sys.exit(1)
open(base + ".md", "w").write(text + "\n")
PY
then note "写好 $NAME.md"
else
  note "注意：Claude 没写成，改发每轮报告原文。错误在 $NAME.json 和 $NAME.err"
  { printf '**今天的汇总没写成（Claude 出错或额度用完），下面是每小时流水和每轮报告的原文。**\n\n```\n%s\n```\n' "${LOGLINES:-没有任何记录，定时任务可能没在运行}"; raw_reports; } > "$OUT/$NAME.md"
fi
[ "$MODE" = --draft ] && { note "只写不发：$OUT/$NAME.md"; exit 0; }

printf '\n---\n\n**直接回复这封邮件就能提建议**：每天 09:55、14:55、20:55 各读一次，记进建议文档，之后的每轮任务都会先看。请保留标题里的回信码。\n' >> "$OUT/$NAME.md"

# 3. 等到 08:00 再发
if [ "$MODE" = cron ]; then
  WAIT=$(( $(date -d "$DAY 08:00" +%s) - $(date +%s) )); [ "$WAIT" -gt 0 ] && sleep "$WAIT"
fi
mapfile -t TO < <(grep -E '^[^#[:space:]]+@[^[:space:]]+$' "$HOME/.config/lumimotion/daily_report_to" 2>/dev/null)
[ ${#TO[@]} -gt 0 ] || { note "失败：没有收件人，请写 ~/.config/lumimotion/daily_report_to"; exit 1; }
# 回信码：用户回复时标题会带上，read_mail.py 靠它确认是本人。先存再发
CODE=$(python3 -c 'import secrets; print(secrets.token_hex(4))')
(umask 077; echo "$DAY $CODE" >> "$HOME/.config/lumimotion/reply_codes") || { note "失败：回信码存不下来"; exit 1; }
ARGS=(); for a in "${TO[@]}"; do ARGS+=(--to "$a"); done
cd "$OUT" || exit 1   # 正文文件只能用相对路径
for try in 1 2 3; do
  # --confirmed：用户 2026-12-29 要求每天自动发给自己
  RES=$(timeout 120 agently-cli message +send "${ARGS[@]}" --subject "LumiMotion 日报 $DAY [回信码 $CODE]" --body-file "./$NAME.md" --confirmed 2>&1); RC=$?
  echo "$RES" > "$NAME.send.txt"
  [ $RC -eq 0 ] && { note "已发送 $NAME.md"; exit 0; }
  # 1 服务端错误、4 网络错误可以重试；其他重试没用
  case $RC in 1|4) sleep 60 ;; *) break ;; esac
done
note "失败：没发出去，退出码 $RC（3 是授权失效，要重新运行 AGENTLY_WORKSPACE=claude agently-cli auth login），详情 $NAME.send.txt"
exit 1
