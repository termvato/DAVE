# Brief for tonight's rehearsal agents (27 Nov 2026, evening)

Project: /home/termvato/VatoLabs/reality-check-hack. Read CLAUDE.md, PLAN.md, research_training_20261127.md and
research_orgrepo_20261127.md there first (skim; the task-specific parts are named in your task).

Hard rules
- REHEARSAL ONLY. Event FAQ: no policy trained before the event may be submitted. Delete all trained weights at the
  end (local and Modal volumes); never push anything to the Hugging Face Hub; never create a repo, post or register.
- Spending: a hard cap is given in your task (Modal dollars). Estimate before each Modal run, prefer the cheapest GPU
  that works (L4/A10G for eval and small models; H100 only when needed), set `timeout=` on every Modal function, and
  report actual cost (`env -u PYTHONPATH .venv/bin/modal billing report --start 2026-11-27` lags; estimate from
  GPU-minutes x price: H100 ~$3.95/h, A100-80 ~$2.50/h, L40S ~$1.95/h, A10G ~$1.10/h, L4 ~$0.80/h).
  Stop and report instead of exceeding the cap.
- Python: `env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/python` (LeRobot 0.6.2 editable
  from ~/VatoLabs/lerobot). Do NOT edit ~/VatoLabs/lerobot source; copy/patch into the project folder instead
  (e.g. a `patches/` or your own module). Do not install into ~/VatoLabs/.venv. Small pip installs into the project
  .venv are fine if needed (say which).
- Local GPU (RTX 4070 laptop, 8 GB) belongs to the Isaac agent tonight; others use CPU locally or Modal.
- Stop processes by PID, never `pkill -f`. Modal image for LeRobot: see modal_latency.py (adds ~/VatoLabs/lerobot
  and pip installs it); reuse that pattern.
- Plain language in reports, no em dashes. Tag claims: [measured] by you, [read], [inference].
- Do not git commit; the main session commits.
Output: write your own files plus a report at the path in your task: what works now, exact commands to rerun it,
measured numbers, cost spent, what broke and how you fixed it, what is still untested.
