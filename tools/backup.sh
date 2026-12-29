#!/usr/bin/env bash
# 代码存档：把代码仓库的全部分支和标签、文档仓库的 main 推到 backup（另一套存储上的镜像），再列出还没提交的改动。
# 每小时任务开工前自动跑一次，也可以随时手动跑：bash tools/backup.sh
# 不强推、不删除、不碰 GitHub，也不替任何人提交。规则见 LIHAN/DOC/指导/git管理规则.md。
set -u
R=/home/han.li/reproduce; REPO=$R/LumiMotion-mainline; DOCS=$R/LIHAN; BAD=0

save(){ # 仓库 名字 要推的引用...
  local dir=$1 name=$2 out; shift 2
  if out=$(timeout 120 git -C "$dir" push --porcelain backup "$@" 2>&1); then
    echo "$name：已存档，这次更新了 $(grep -cP '^[ *+]\t' <<< "$out") 个分支或标签"
  else
    BAD=1; echo "$name：存档失败：$(grep -vP '^([ *+=]\t|To |Done)' <<< "$out" | head -n 3 | tr '\n\t' '  ')"
  fi
}
save "$REPO" "代码" 'refs/heads/*:refs/heads/*' 'refs/tags/*:refs/tags/*'
save "$DOCS" "文档" refs/heads/main:refs/heads/main

# 没提交的改动存不进去，要让人看见。只看主线、文档和 exp/ 实验目录，旧目录是只读的
dirty(){ # 目录 名字
  local s n; s=$(git -C "$1" -c core.quotepath=false status --porcelain -- . ':!.torch_extensions' 2>/dev/null); [ -n "$s" ] || return 0
  n=$(wc -l <<< "$s"); echo "没提交：$2 有 $n 处：$(head -n 4 <<< "$s" | cut -c4- | tr '\n' ' ')"
}
dirty "$REPO" "主线 mainline"; dirty "$DOCS" "文档 LIHAN"
while read -r path branch; do dirty "$path" "$branch"; done < <(git -C "$REPO" worktree list --porcelain | awk '/^worktree /{w=substr($0,10)} /^branch refs\/heads\/exp\//{print w, substr($2,12)}')

N=$(git -C "$REPO" branch --no-merged mainline --list 'exp/*' | wc -l)
[ "$N" -gt 3 ] && echo "没合并的实验分支有 $N 个，超过上限 3 个：先合并或归档，再开新的"
exit $BAD
