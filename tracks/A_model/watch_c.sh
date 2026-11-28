#!/usr/bin/env bash
# Watch Track C's build folder; on every new build (mtime change, then 60 s quiet), run check_c_build.sh and
# print its SUMMARY lines. Remembers the last checked mtime in tracks/A_model/outputs/.c_last_mtime.
B=${1:-/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy/build}
HERE=$(cd "$(dirname "$0")" && pwd)
STATE=$HERE/outputs/.c_last_mtime
mkdir -p "$HERE/outputs"
while true; do
  m=$(find "$B" -newermt "@0" -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  last=$(cat "$STATE" 2>/dev/null || echo 0)
  if [ -n "$m" ] && [ "$m" != "$last" ] && [ $(( $(date +%s) - m )) -gt 60 ]; then
    echo "$m" > "$STATE"
    echo "SUMMARY new Track C build (mtime $(date -d @"$m" +%H:%M:%S))"
    "$HERE/check_c_build.sh" "$B" public 2>&1 | grep --line-buffered -E "SUMMARY"
  fi
  sleep 60
done
