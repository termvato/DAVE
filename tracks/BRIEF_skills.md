# Brief: skill library for every part and seat (hidden-task coverage)

For a teammate's Claude Code with a large budget. Paste this file's path into your session and say "do this".

## Why
The judged score is 75 % hidden tasks. Hidden tasks use only the package parts and the same fixture
(contestants/RULES.md): bolts M16x50, M24x70, M30x100; nuts M24, M30, M36; an M33 washer; small M12-M20 nuts and
washers as clutter; fixture = tray + 3 chamfered vertical holes (one per bolt) + 3 hex pockets (one per nut).
The two public tasks cover only some pairings. A policy that can move ANY part to ANY valid seat, from any start
pose the public ranges allow (bolt lying, standing on its head, leaning on the fixture; nut standing on a flat;
washer flat), is ready for hidden tasks by construction.

## Read first
Repo root `/home/termvato/VatoLabs/reality-check-hack` (or your clone of github.com/termvato/DAVE):
CLAUDE.md, docs/team/TEAM.md, PLAN.md, then the organisers' pack `reality-check-contestant-pack/reality-check-practice/`:
AGENTS.md, contestants/RULES.md, docs/api.md (esp. "How actions move the arm" and the IK notes), engine source
`engine/rc_engine/` (tasks/, embodiment.py, assets/fixture, assets/fasteners, assets/variation/public.json).
Run the engine natively: `cd .../engine && uv sync && MUJOCO_GL=egl .venv/bin/python -m rc_engine` (use a port
other than 8090-8092 if on the lead laptop).

## What to build (folder `tracks/B_skills/`)
1. A task generator: new tasks in the engine's own task format for every part x seat pairing (each bolt into
   its hole, each nut into its pocket, any part into the tray, two-part tasks in both orders), with the public
   start-pose ranges. Check the engine's success checks accept them.
2. A privileged-state scripted skill for each pairing (read true poses from the engine, IK on the engine's
   robot model, joint deltas within the API limits: 0.05 rad/step, 1.5 m/s TCP; keep the 2F-140 pads
   parallel; latch the commanded joint target during holds; mind the wrist-1 capsule vs the table).
   Reuse Track B's motion code in `tracks/B_data/` where it exists; coordinate in Discord, don't duplicate.
3. A scoreboard: success, points, precision Q, steps per pairing over 50+ seeds. Then make each skill fast
   (the score gains +10 per halving of steps).
4. Recovery: re-grasp after a drop, re-seat a part that lands tilted, nudge a nut to align its flats.

## Rules
- Run python with `env -u PYTHONPATH` on the lead laptop. Stop processes by PID. Commit plain messages with
  no AI attribution lines. Branch `track/B-skills`; open no PRs without telling the team.
- Log runs with `runlog.py` (track B, owner = your name); post milestones to Discord with
  `python3 notifier.py "..." --who <name>` (setup: docs/team/SETUP_DISCORD.md). Never share .env or tokens.
- Do not try to learn hidden task names or contents (organisers' rule). Build for every pairing instead.
