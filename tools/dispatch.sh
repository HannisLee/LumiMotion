#!/usr/bin/env bash
# 把一份任务书派给 agy 或 Codex，在后台跑。规则见 LIHAN/DOC/指导/自主迭代SOP.md。
# 用法：bash tools/dispatch.sh <agy|codex> <任务目录> [high|medium]
# 任务目录里要先写好 任务书.md；agent 的交付写在同一目录的 交付.md。同一个目录只能派一次，重做请新建目录。
set -u
WHO=${1:?agy 或 codex} DIR=$(realpath "${2:?任务目录}") EFFORT=${3:-high}
R=/home/han.li/reproduce; H=$(hostname -s); LIMIT=${LIMIT:-3h}
[ -s "$DIR/任务书.md" ] || { echo "没有任务书：$DIR/任务书.md"; exit 2; }
[ -d "$DIR/.dispatched" ] && { echo "这个目录已经派过，重做请新建目录"; exit 2; }
P="你是执行者。先读 $R/LIHAN/DOC/指导/任务执行SOP.md，再读 $DIR/任务书.md，严格按任务书完成。只写任务书允许写的地方。结束前把交付写进 $DIR/交付.md（格式见 SOP）。"
case "$WHO" in
  agy) CMD=(agy -p "$P" --model "gemini-4-neon-$EFFORT" --effort "$EFFORT" --add-dir "$R/LIHAN" --add-dir "$R/output" --add-dir "$R/LumiMotion-mainline") ;;
  codex) CMD=(codex exec -m gpt-6.3-astra -c "model_reasoning_effort=$EFFORT" --skip-git-repo-check -C "$DIR" -o "$DIR/last_message.md" "$P") ;;
  *) echo "只能派给 agy 或 codex"; exit 2 ;;
esac
mkdir "$DIR/.dispatched" || exit 2
echo "agent=$WHO effort=$EFFORT host=$H limit=$LIMIT" > "$DIR/dispatch.txt"; date -u +%FT%TZ > "$DIR/agent_start.txt"
export DIR LIMIT
setsid nohup bash -c 'echo $$ > "$DIR/agent.pid"; cd "$DIR"; timeout "$LIMIT" "$@" > agent.log 2>&1 < /dev/null; echo $? > agent_exitcode.txt; date -u +%FT%TZ > agent_end.txt' _ "${CMD[@]}" > /dev/null 2>&1 < /dev/null &
sleep 1; echo "已派给 $WHO（$EFFORT），PID $(cat "$DIR/agent.pid")，日志 $DIR/agent.log"
