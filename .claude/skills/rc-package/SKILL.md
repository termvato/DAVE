---
name: rc-package
description: Package a gated Reality Check build as the next submission (git tag in termvato/dave-policy + Hugging Face revision) and hand Vato the four form values. Lead session only.
---
# Packaging protocol (only after rc-gate PASSES; only Vato presses Submit)
N = next free number (`git ls-remote https://github.com/termvato/dave-policy.git 'sub-*'`).
1. Worktree of branch `submit` (orphan; holds ONLY policy code). Replace its content with the build's code dir:
   `rsync -a --exclude __pycache__ --exclude '*.pyc' <code>/ .` ; no binaries, no weights, < 200 MB, < 2000 files.
2. Self-test there with the weights dir -> `ALL PASS`.
3. Weights: `hf upload termvato/DAVE-policy <weights> . --delete "*" --commit-message "sub-N: ..."` then
   `hf repo tag create termvato/DAVE-policy sub-N`. No `.cache/` folder at the root. Repo stays public and ungated.
4. Code: commit, `git tag sub-N`, `git push pub submit:main sub-N` (pub = termvato/dave-policy) and `git push origin submit sub-N`.
5. Verify both tags resolve (`git ls-remote`, HF `/api/models/termvato/DAVE-policy/revision/sub-N`).
6. `python runlog.py start --track C --kind submission ...` then `runlog.py approval` with the 4 form values:
   repo https://github.com/termvato/dave-policy, ref sub-N, model https://huggingface.co/termvato/DAVE-policy, revision sub-N.
7. After judging: `runlog.py update <id> --metric leaderboard=... --post`; paste per-task scores into tracks/STATUS.md;
   send the public log's failure lines to track C. Never delete or re-tag a submitted tag or HF commit.
Commit messages: plain, no AI attribution lines. Never print .env or tokens.
