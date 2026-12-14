#!/usr/bin/env bash
# 独立分支只发布生成的榜单，不覆盖 main，也不强推。
set -euo pipefail
blob=$(git hash-object -w "$1")
verified=$(git hash-object -w "$2")
tree=$(printf '100644 blob %s\tREADME.md\n100644 blob %s\tverified.json\n' "$blob" "$verified" | git mktree)
parent=()
if [[ -n "$(git ls-remote --heads origin refs/heads/leaderboard)" ]]; then
  git fetch --no-tags origin refs/heads/leaderboard
  [[ "$(git rev-parse 'FETCH_HEAD^{tree}')" != "$tree" ]] || exit 0
  parent=(-p "$(git rev-parse FETCH_HEAD)")
fi
commit=$(git -c user.name='github-actions[bot]' \
  -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
  commit-tree "$tree" "${parent[@]}" -m "Dev leaderboard from $(git rev-parse HEAD)")
git push origin "$commit:refs/heads/leaderboard"
