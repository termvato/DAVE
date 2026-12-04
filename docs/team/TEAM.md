# Team rules for the weekend (Reality Check, 28-29 Nov)

## Who decides
- The lead Claude Code session (on Vato's laptop) keeps the plan: PLAN.md, pre_event/briefing_20261128.md, and the proposal
  for each track's next step. The team decides; Vato has the final word on money and submissions.
- Each teammate's Claude Code works only on its own track, reads the shared files, and logs every run (below).
- Agents never post as a person, never submit, never spend beyond the track's budget without a human yes.

## Roles (Sat 28 Nov)
| person | role |
|---|---|
| Vato | lead (money, submissions) + synthetic data owner (Track B: expert, demo generation, variation, recovery, RL if useful) |
| teammate with the large Claude budget | skill library for every part x seat (tracks/BRIEF_skills.md) |
| teammate 3 | Track C camera controller (code-as-policy) |
| teammate 4 | Track A model (SmolVLA / pi0.5) + Track D eval and packaging |
| a teammate | real-video variations (SAM 3 masks, backgrounds, props) for the real-arm final |
Decision (Vato): ONE model/policy for sim and real-arm final (the final runs the best submission unchanged).

## Tracks and folders (one owner each; merge from the bottom if fewer people)
| track | owner | folder | what |
|---|---|---|---|
| A model | P1 | tracks/A_model/ | pi0.5 / SmolVLA training runs |
| B data | P2 | tracks/B_data/ | scripted expert in the event sim, data generation, dataset store |
| C code-as-policy | P3 | tracks/C_code_policy/ | perception + scripted skills, hybrid seating |
| D eval + packaging | P4 | tracks/D_eval/ | local scoring, failure sorting, hourly submissions, offline-load checks |
Shared code: runlog.py and notifier.py at the repo root; pre-built tools (act_server.py, contract_tester.py, preflight.py, modal_*.py, isaac_standin/) in pre_event/, run from that folder. Change shared code only
in a small, separate commit that says what changed and why, after telling the channel.

## Five rules
1. **Branch per track, merge often.** `track/A-...`, `track/B-...`. Pull main at least every 2 hours and before
   any long run. Never force-push main.
2. **Shared formats only grow.** In runlog.py, act_server.py's request/response handling and the dataset layout:
   ADD optional fields, never rename or remove one, never change a meaning. Readers ignore unknown fields. If a
   breaking change is unavoidable, announce it in #agent-feed first and bump SCHEMA_VERSION.
3. **Every run is logged.** Anything that costs compute or produces a number goes through runlog.py (one JSON
   file per run in runs/, so no merge conflicts). Log device, GPU-hours, cost, data version and the score.
   Score checkpoints on the SHARED eval bank and script, never by loss.
4. **Test locally with fakes before spending.** act_server: `contract_tester.py --url http://127.0.0.1:8000`
   against a dummy policy. runlog/notifier: `python test_runlog.py` (fake Discord, no network). Training: a
   100-step run and `preflight.py` before any long run.
5. **Submissions go through D only.** One per hour. Before each: offline-load check of the package, config.json
   checked (`compile_model` false, `n_action_steps`, `dtype`), and a `runlog.py submit` entry with the score.

## Logging a run
```bash
RID=$(python runlog.py start --track A --kind train --owner p1 --what "pi0.5 full FT, provided data" \
      --device "H100 x1" --data provided@v1 --config steps=12000 batch=32)
python runlog.py update $RID --metric success=31/50 --checkpoint 004000 --note "rising" --post
python runlog.py finish $RID --gpu-hours 6.1 --cost 24 --metric success=47/50 --summary "94 %, best so far"
python runlog.py fail $RID --summary "OOM at step 2k"
python runlog.py approval $RID --summary "Submit ckpt 008000? 47/50 local"   # asks the humans in Discord
python runlog.py table          # everyone's runs + total GPU-hours and cost (writes RUNS.md)
```
In Python: `with Run(track="A", kind="train", owner="p1", what="...") as run: ...` (see runlog.py).

## Discord setup
Teammates: follow docs/team/SETUP_DISCORD.md. Below: how Vato made the webhook (done Sat 28 Nov).
1. In Discord, use a server where you can manage it (or make one: the "+" at the bottom of the server list ->
   Create My Own -> For me and my friends).
2. Make a text channel `#agent-feed`.
3. Hover the channel -> gear icon (Edit Channel) -> Integrations -> Webhooks -> New Webhook. Name it `rc-bot`,
   check the channel is `#agent-feed`, then **Copy Webhook URL**.
4. In this folder: `cp .env.example .env`, open `.env` and paste the URL after `DISCORD_WEBHOOK_URL=`.
5. Test: `env -u PYTHONPATH .venv/bin/python notifier.py --test`. A message appears in #agent-feed.
The URL is a password for the channel: anyone with it can post. It lives only in `.env` (git-ignored). For
teammates, share it by direct message, not in the repo. To revoke: delete the webhook in the same menu.
