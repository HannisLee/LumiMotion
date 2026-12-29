#!/usr/bin/env bash
# 自主迭代：由 garuda 的 crontab 每小时叫一次。规则见 LIHAN/DOC/指导/自主迭代SOP.md。
# 有自己派的活在跑，就不启动 Claude，不花额度；但用户回了日报邮件，就启动一轮只处理回复。
#   暂停：touch output/派工/PAUSE    恢复：rm output/派工/PAUSE
#   流水：output/派工/rounds/rounds.log    每轮报告：output/派工/rounds/<时间>.md
set -u
R=/home/han.li/reproduce; REPO=$R/LumiMotion-mainline; JOBS=$R/output/派工; LOG=$JOBS/rounds
export HOME=/home/han.li USER=han.li LANG=C.UTF-8 TZ=Asia/Tokyo
export PATH=$HOME/.local/bin:$HOME/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
mkdir -p "$LOG"; cd "$REPO" || exit 1
T=$(date +%m%d-%H%M)
note(){ echo "$(date '+%F %T') $*" >> "$LOG/rounds.log"; }

exec 9>"/tmp/$USER-hourly-round.lock"
flock -n 9 || { note "跳过：上一轮还没结束"; exit 0; }
[ -e "$JOBS/PAUSE" ] && { note "跳过：有 PAUSE 文件"; exit 0; }

STATUS=$(python3 tools/iterate.py status 2>&1) || { note "失败：iterate.py status 出错：$(tail -n 1 <<< "$STATUS")"; exit 1; }
REPLIES=$(timeout 300 python3 tools/fetch_replies.py 2>&1) || note "注意：fetch_replies.py 出错：$(tail -n 1 <<< "$REPLIES")"
grep -q '没能读完邮箱' <<< "$REPLIES" && note "$(grep -m 1 '没能读完邮箱' <<< "$REPLIES")"
ROUND="正常一轮：没有自己派的活在跑"
if grep -q '^结论：还在跑' <<< "$STATUS"; then
  grep -q '^待处理 [1-9]' <<< "$REPLIES" || { note "跳过：$(head -n 1 <<< "$STATUS")"; exit 0; }
  ROUND="只处理用户回复：自己派的活还在跑"
  note "有活在跑，但收到用户回复，启动一轮只处理回复"
fi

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
# 长期令牌查不到套餐额度，所以这一步走普通登录；普通登录过期后会查不到
USAGE=$(timeout 60 env -u CLAUDE_CODE_OAUTH_TOKEN claude -p "/usage" --strict-mcp-config < /dev/null 2>/dev/null | grep -E '% used')

note "开始 $T"
{ cat tools/hourly_prompt.md; printf '\n\n## 开始时间\n%s（日本时间）\n\n## 这一轮的类型\n%s\n\n## 用户的邮件回复\n%s\n\n## Claude 额度\n%s\n\n## 状态检查（刚刚运行的）\n%s\n' "$(date '+%F %H:%M')" "$ROUND" "$REPLIES" "${USAGE:-没查到。按 SOP 第六节，这轮最多派 1 件}" "$STATUS"; } > "$LOG/$T.prompt.md"
# 不加载 MCP：无人值守时用不到 Slack、邮件等外部工具。auto 模式下需要人批准的操作会被拒绝。
timeout "${ROUND_LIMIT:-50m}" claude -p -n "自主迭代 $T" --model claude-opus-5-6 --permission-mode auto --permission-prompts none \
  --strict-mcp-config --output-format json < "$LOG/$T.prompt.md" > "$LOG/$T.json" 2> "$LOG/$T.err" 9>&-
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
