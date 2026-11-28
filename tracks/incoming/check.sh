#!/usr/bin/env bash
# Do the incoming patches apply to a policy tree?
#   tracks/incoming/check.sh         the newest sub-* tag of the public submission repo (shallow clone in a temp dir)
#   tracks/incoming/check.sh DIR     a policy checkout (the folder that holds rcpolicy/)
# Prints one line per patch: APPLIES, ALREADY IN (the tree has it) or CONFLICT (needs porting). Exit 1 on a conflict.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [ $# -ge 1 ]; then
  T=$1
else
  U=https://github.com/termvato/dave-policy.git
  TAG=$(git ls-remote "$U" 'refs/tags/sub-*' | grep -v '\^{}' | awk '{print $2}' | sed 's#refs/tags/##' | sort -V | tail -1)
  T=$(mktemp -d)
  git clone -q --depth 1 --branch "$TAG" "$U" "$T" 2>/dev/null || { echo "cannot fetch $TAG"; exit 2; }
  echo "newest public build: $TAG"
fi
rc=0
for f in "$HERE"/[0-9]*.diff; do
  if (cd "$T" && patch -p1 -R -s -f --dry-run < "$f" > /dev/null 2>&1); then echo "ALREADY IN  $(basename "$f")"
  elif (cd "$T" && patch -p1 -s -f --dry-run < "$f" > /dev/null 2>&1); then echo "APPLIES     $(basename "$f")"
  else echo "CONFLICT    $(basename "$f")"; rc=1; fi
done
exit $rc
