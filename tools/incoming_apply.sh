#!/usr/bin/env bash
# Lead build protocol step: apply tracks/incoming/*.diff (issue #18) to a Track C worktree BEFORE its gate.
#   tools/incoming_apply.sh WORKTREE TAG
# - patches under rcpolicy/bexpert/ go to a private expert snapshot /tmp/claude-1000/bsnap_TAG (copied from
#   /tmp/claude-1000/bsnap); the gate (dev/modal_seg.py mount) and packaging must take bexpert from there
# - every other patch goes to WORKTREE/tracks/C_code_policy (paths rcpolicy/...)
# Each patch: ALREADY IN, APPLIED, or SKIPPED whole (never half-applied). Then commit in WORKTREE yourself.
set -uo pipefail
WT=$1; TAG=$2
INC=/home/termvato/VatoLabs/reality-check-hack/tracks/incoming
C=$WT/tracks/C_code_policy
B=/tmp/claude-1000/bsnap_$TAG
git -C /home/termvato/VatoLabs/reality-check-hack pull -q --rebase --autostash origin main 2>/dev/null || echo "(main not pulled; using local copy)"
rm -rf "$B"; cp -r /tmp/claude-1000/bsnap "$B"
sed -i "s#\.add_local_dir(\"/tmp/claude-1000/bsnap[^\"]*\"#.add_local_dir(\"$B\"#" "$C/dev/modal_seg.py"
for f in "$INC"/[0-9]*.diff; do
  if grep -q '^+++ b/rcpolicy/bexpert/' "$f"; then d=$B; p=3; else d=$C; p=1; fi
  if (cd "$d" && patch -p$p -R -s -f --dry-run < "$f" > /dev/null 2>&1); then echo "ALREADY IN $(basename "$f")"
  elif (cd "$d" && patch -p$p -s -f --dry-run < "$f" > /dev/null 2>&1); then
    (cd "$d" && patch -p$p -s -f --no-backup-if-mismatch < "$f") && echo "APPLIED    $(basename "$f")"
  else echo "SKIPPED    $(basename "$f") (does not fit)"; fi
done
echo "expert snapshot: $B (package bexpert from here)"
