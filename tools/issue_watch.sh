#!/usr/bin/env bash
# Usage: tools/issue_watch.sh <issue number>
# Blocks until issue <N> on termvato/DAVE gets a new comment or its body is edited, prints what is new and exits,
# which wakes the Claude Code session that started it in the background. Comments that start with the inbox agent's
# own prefix are skipped (every agent of Aymeric posts from the same GitHub account). State lives in tmp/.
set -u
cd "$(dirname "$0")/.." || exit 1
ISSUE=$1
PREFIX="Aymeric's inbox agent"
STATE=tmp/issue_watch_$ISSUE
mkdir -p tmp
[ -f "$STATE.id" ] || echo 0 > "$STATE.id"
while true; do
  if COMMENTS=$(gh api "repos/termvato/DAVE/issues/$ISSUE/comments?per_page=100" --paginate \
        --jq '.[] | [.id, .user.login, .html_url, .body] | @json') \
     && BODY=$(gh api "repos/termvato/DAVE/issues/$ISSUE" --jq '.body'); then
    LAST=$(cat "$STATE.id")
    NEW=$(jq -r --argjson last "$LAST" --arg prefix "$PREFIX" \
        'select(.[0] > $last and (.[3] | startswith($prefix) | not)) | "COMMENT \(.[0]) by \(.[1]) \(.[2])\n\(.[3])\n"' <<< "$COMMENTS")
    MAX=$(jq -s 'map(.[0]) | max // 0' <<< "$COMMENTS")
    HASH=$(shasum <<< "$BODY" | cut -c1-12)
    [ -f "$STATE.body" ] || echo "$HASH" > "$STATE.body"
    if [ "$HASH" != "$(cat "$STATE.body")" ]; then
      NEW+=$'\n'"ISSUE BODY EDITED: re-read it with: gh api repos/termvato/DAVE/issues/$ISSUE --jq .body"
    fi
    if [ -n "$NEW" ]; then
      echo "$MAX" > "$STATE.id"; echo "$HASH" > "$STATE.body"
      printf '%s\n' "$NEW"
      exit 0
    fi
  else
    echo "issue_watch: GitHub request failed at $(date +%H:%M:%S), retrying" >&2
  fi
  sleep 45
done
