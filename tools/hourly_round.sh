#!/usr/bin/env bash
# 自主迭代：由 garuda 的 crontab 每小时叫一次。每次都存档代码、记额度；每 EVERY 小时才开一轮。规则见 LIHAN/DOC/指导/自主迭代SOP.md。
# 到点时有自己派的活在跑，就不启动 Claude，之后每小时补查，跑完了就开。
#   马上开一轮：FORCE=1 bash tools/hourly_round.sh
#   暂停：touch output/派工/PAUSE    恢复：rm output/派工/PAUSE
#   流水：output/派工/rounds/rounds.log    每轮报告：output/派工/rounds/<时间>.md
set -u
EVERY=3   # 每几小时一轮：日本时间 0、3、6…点（用户 2026-12-30 决定，之前是 1）
R=/home/han.li/reproduce; REPO=$R/LumiMotion-mainline; JOBS=$R/output/派工; LOG=$JOBS/rounds
export HOME=/home/han.li USER=han.li LANG=C.UTF-8 TZ=Asia/Tokyo
export PATH=$HOME/.local/bin:$HOME/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
mkdir -p "$LOG"; cd "$REPO" || exit 1
T=$(date +%m%d-%H%M)
note(){ echo "$(date '+%F %T') $*" >> "$LOG/rounds.log"; }

exec 9>"/tmp/$USER-hourly-round.lock"
flock -n 9 || { note "跳过：上一轮还没结束"; exit 0; }
# 每小时都做的两件事：把已提交的代码和文档存到 backup；记一次额度
SAVED=$(bash tools/backup.sh 2>&1) || note "注意：$(grep -m 1 失败 <<< "$SAVED")"
USAGE=$(timeout 150 python3 tools/usage_log.py record 2>&1) || note "注意：额度没记下来：$(tail -n 1 <<< "$USAGE")"
[ -e "$JOBS/PAUSE" ] && { note "跳过：有 PAUSE 文件"; exit 0; }
# 这个时段已经开过一轮，就安静退出
SLOT=$(( ($(date +%s) + 32400) / (EVERY * 3600) * (EVERY * 3600) - 32400 ))
[ -z "${FORCE:-}" ] && [ "$(cat "$LOG/last_start" 2>/dev/null || echo 0)" -ge "$SLOT" ] && exit 0

STATUS=$(python3 tools/iterate.py status 2>&1) || { note "失败：iterate.py status 出错：$(tail -n 1 <<< "$STATUS")"; exit 1; }
if grep -q '^结论：还在跑' <<< "$STATUS"; then note "跳过：$(head -n 1 <<< "$STATUS")"; exit 0; fi

# 无人值守用长期令牌（claude setup-token 生成）；没有就用普通登录，会过期
TOKEN=$HOME/.config/lumimotion/claude_token
if [ -s "$TOKEN" ]; then
  KEY=$(tr -d '[:space:]' < "$TOKEN")
  case "$KEY" in
    sk-ant-oat*) export CLAUDE_CODE_OAUTH_TOKEN="$KEY" ;;
    *) note "注意：claude_token 里不是令牌（应以 sk-ant-oat 开头），改用普通登录" ;;
  esac
  unset KEY
fi

note "开始 $T"; date +%s > "$LOG/last_start"
{ cat tools/hourly_prompt.md; printf '\n\n## 开始时间\n%s（日本时间）\n\n## 额度（刚刚查的）\n%s\n\n## 代码存档（刚刚运行的）\n%s\n\n## 状态检查（刚刚运行的）\n%s\n' "$(date '+%F %H:%M')" "$USAGE" "$SAVED" "$STATUS"; } > "$LOG/$T.prompt.md"
# 不加载 MCP：无人值守时用不到 Slack、邮件等外部工具。权限是 bypass（用户 2026-12-30 决定）：不再拦操作，边界只靠提示词和 SOP。
# --add-dir：output/ 和 LIHAN/ 是指到仓库外的软链接，不加就写不进去（用户 2026-12-30 同意）。
timeout "${ROUND_LIMIT:-50m}" claude -p -n "自主迭代 $T" --model claude-opus-5-6 --permission-mode bypassPermissions --permission-prompts none \
  --add-dir "$R/output" "$R/LIHAN" --strict-mcp-config --output-format json < "$LOG/$T.prompt.md" > "$LOG/$T.json" 2> "$LOG/$T.err" 9>&-
RC=$?
SUMMARY=$(python3 - "$LOG/$T" "$RC" <<'PY'
import json, sys
base, rc = sys.argv[1:]
try:
    d = json.load(open(base + ".json")); d = d[-1] if isinstance(d, list) else d
except ValueError:
    d = {}
text = d.get("result") or "没有报告。错误输出：\n" + open(base + ".err").read()[-1500:]
denied = [str(x.get("tool_input", x))[:200] for x in d.get("permission_denials") or []]
if denied:
    text += "\n\n## 被权限拒绝的操作\n" + "\n".join("- " + x for x in denied)
open(base + ".md", "w").write(text + "\n")
ok = rc == "0" and d and not d.get("is_error")
print(("完成" if ok else f"失败，退出码 {rc}") + f"，用时 {d.get('duration_ms', 0) // 60000} 分钟，被拒操作 {len(denied)} 个" + ("" if ok else "：" + " ".join(text.split())[:160]))
PY
)
note "$SUMMARY，报告 $T.md"
# 这轮出错就不算开过，下个整点重试
case "$SUMMARY" in 失败*) echo 0 > "$LOG/last_start" ;; esac
