---
name: rc-sync
description: Coordination protocol for every agent on team DAVE (Reality Check hackathon). Use at the start of each work item and when finishing one.
---
# Sync protocol
Start of a work item: `git pull --rebase --autostash`; read tracks/STATUS.md (focus, owners, open problems) and the
last 30 lines of runs/feed.log. Take ONE open problem, write your name next to it in STATUS.md, say so in Discord.
While working: stay in your track folder and branch; shared code changes go in a small separate commit; run python with
`env -u PYTHONPATH`; stop processes by PID; heavy jobs on Modal, not the laptop; evaluation jobs have priority for Modal GPUs.
Finishing: numbers tagged [measured] / [inference]; log the run (`runlog.py`), post one line (`notifier.py --who <you>`),
update your row in STATUS.md, commit (plain message, no AI attribution lines), push your branch.
Rules that never bend: do not try to learn hidden task names or contents; no secrets in git or chat; only the lead
packages and only Vato submits; a build is "better" only by rc-gate, never by its own track's self-score;
always report scores both normal and with RC_SAFETY_STOP=enforce.
