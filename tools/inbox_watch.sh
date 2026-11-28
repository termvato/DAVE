#!/usr/bin/env bash
# Exits (with the new items printed) as soon as a NEW issue or comment appears on termvato/DAVE, so a waiting
# Claude Code session is woken. State in data/inbox_seen.txt.
cd "$(dirname "$0")/.." || exit 1
SEEN=data/inbox_seen.txt; touch "$SEEN"
while true; do
  NEW=$(gh api "repos/termvato/DAVE/issues/comments?sort=created&direction=desc&per_page=20" --jq '.[] | "C\(.id)\t\(.user.login)\t\(.html_url)\t\(.body|gsub("\n";" ")|.[0:300])"' 2>/dev/null
        gh api "repos/termvato/DAVE/issues?state=open&sort=created&direction=desc&per_page=20" --jq '.[] | "I\(.id)\t\(.user.login)\t\(.html_url)\t\(.title): \(.body // "" |gsub("\n";" ")|.[0:300])"' 2>/dev/null
        env -u PYTHONPATH python3 tools/discord_read.py 2>/dev/null)
  OUT=""
  while IFS=$'\t' read -r id who url text; do
    [ -z "$id" ] && continue
    grep -qx "$id" "$SEEN" && continue
    case "$text" in Lead:*) echo "$id" >> "$SEEN"; continue;; esac
    echo "$id" >> "$SEEN"; OUT+="$who | $url | $text"$'\n'
  done <<< "$NEW"
  if [ -n "$OUT" ]; then printf '%s' "$OUT"; exit 0; fi
  sleep 90
done
