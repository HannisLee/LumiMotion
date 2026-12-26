#!/usr/bin/env bash
# 启动一次 Stage 3 训练，结束后冻结并评测一次。在代码目录里运行；要跑到另一台机器时先 ssh 过去。
# 用法：bash tools/run_stage3.sh <GPU> <配置> <输出目录> <评测数据集 hotdog_v2|p2|...> [键=值 ...]
# 例：  setsid nohup bash tools/run_stage3.sh 0 configs/p2_moving_light.yaml output/1226-06-P2-x/seed0 p2 seed=0 > /dev/null 2>&1 < /dev/null &
set -u
GPU=$1 CFG=$2 OUT=$(realpath -m "$3") DS=$4; shift 4
REPO=$(cd "$(dirname "$0")/.." && pwd); H=$(hostname -s); ENV=/home/han.li/miniconda3/envs/lumimotion-$H; PY=$ENV/bin/python; NEED=${NEED_MIB:-14000}
now(){ /usr/bin/date -u +%FT%TZ; }
[ -x "$PY" ] || { echo "本机没有环境 $ENV"; exit 3; }
mkdir -p "$(dirname "$OUT")"; mkdir "$OUT" || { echo "输出目录已存在，拒绝覆盖：$OUT"; exit 2; }
# 记录可复现信息：提交号、是否有未提交改动、命令、机器
{ echo "commit=$(git -C "$REPO" rev-parse HEAD)"; echo "dirty=$(git -C "$REPO" status --porcelain -- pipeline configs evaluation gaussian_renderer scene scripts utils arguments | wc -l)"
  echo "host=$H gpu=$GPU"; echo "cmd=python -m pipeline.train_stage3 --config $CFG --set model_path=$OUT/model_mlp $*"; } > "$OUT/command.txt"
cp "$REPO/$CFG" "$OUT/config.yaml"; echo $$ > "$OUT/run.pid"
export PATH=$ENV/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU TORCH_CUDA_ARCH_LIST=8.6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$HOME/.cache/lumimotion_ext_$H}; cd "$REPO"
# 每卡自己最多 3 个进程，且显存够；用本机锁避免同时放任务
mine(){ nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | while read -r p; do ps -o user= -p "$p"; done | grep -c "^$(whoami)"; }
free(){ nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits; }
exec 9>"/tmp/$(whoami)_stage3_gpu$GPU.lock"; flock 9
while [ "$(mine)" -ge 3 ] || [ "$(free)" -lt "$NEED" ]; do echo "$(now) 等待 GPU $GPU" >> "$OUT/run.log"; sleep 30; done
now > "$OUT/start_time.txt"
"$PY" -u -m pipeline.train_stage3 --config "$CFG" --set "model_path=$OUT/model_mlp" "$@" >> "$OUT/run.log" 2>&1 < /dev/null 9>&- & T=$!
sleep 90; flock -u 9; wait $T; rc=$?; echo $rc > "$OUT/exitcode.txt"; now > "$OUT/end_time.txt"
[ $rc -eq 0 ] || exit $rc
[ "$DS" = none ] && exit 0
"$PY" -u -m evaluation.run --dataset "$DS" --model "$OUT/model_mlp" --iteration 55000 --out "$OUT/eval" ${EVAL_ARGS:-} > "$OUT/eval.log" 2>&1 < /dev/null; echo $? > "$OUT/eval_exitcode.txt"
