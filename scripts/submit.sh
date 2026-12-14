#!/usr/bin/env bash
# 在独立成绩分支上执行，原始 TREC 留在本地。只提交脚本生成的清单。
set -euo pipefail
repo=mianmian1660/RETECO-Conversational-Retrieval
author=$(gh api user --jq .login | tr '[:upper:]' '[:lower:]')
experiment=${1:?用法: bash scripts/submit.sh 实验名 --runs 目录 --config 配置 --commit SHA --method 方法 --seed 种子 --hardware 硬件}
shift
[[ "$experiment" =~ ^[a-z0-9][a-z0-9-]{0,63}$ ]]
[[ "$(git branch --show-current)" == "score/$author-$experiment" ]] || {
  echo "先从最新 origin/main 建立 score/$author-$experiment 分支" >&2
  exit 1
}
git fetch origin main
test "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)"
test -z "$(git status --porcelain)"
case "$(git remote get-url origin)" in
  "https://github.com/$repo"|"https://github.com/$repo.git"|"git@github.com:$repo.git") ;;
  *) echo "请使用团队仓库作为 origin" >&2; exit 1 ;;
esac
uv run --no-project --python 3.12 --with pynacl==1.6.2 python src/evaluation/submit_dev.py \
  "$@" --author "$author" --experiment "$experiment" --upload
file="submissions/$author/$experiment.json"
git add -- "$file"
git commit -m "Dev predictions $author/$experiment" -- "$file"
git push -u origin HEAD
gh api "repos/$repo/pulls" -X POST -f head="$(git branch --show-current)" -f base=main \
  -f title="Dev · $author / $experiment" -f body="请求中央复算。请检查 Central Dev 的 Summary 后手动合并。" --jq .html_url
