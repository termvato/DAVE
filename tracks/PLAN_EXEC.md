# Execution plan (written Sat 28 Nov 14:30 CET by the lead; for any Claude Code session, incl. Opus, to execute)
Goal: highest contest total by Sun 12:30 London, with a build that also survives the real arm.
Total = (pub1 + pub2 + 1.5 x (h1+h2+h3+h4)) / 8. One more solved hidden task = about +13 on the total.
Protocols (skills in .claude/skills): rc-sync (every work item), rc-gate (every build), rc-package (lead only).
Evidence: review_20261128_1430.md, research_opensource_20261128.md, research_synthetic_20261128.md, tracks/D_eval/intel/rivals.md.

## Work items, in order of expected points (owner; done = the stated check passes in rc-gate)
| # | item | owner | done when | est. gain |
|---|---|---|---|---|
| 1 | Sizes: measure each part at its own height + joint assignment vs required sizes; lock identity across surveys | C | 30-episode size self-test >= 95 % | +6..12 |
| 2 | Goals from the goal images (3 views, also tray) first, text second; LLM normaliser (tracks/C_llm_parse) as text reader | C + llm-parse | blind set parse errors = 0; blind PROXY up | +8..15 |
| 3 | Never execute a plan the twin predicts fails; grasp check + regrasp; skip seated parts; no decoy in a seat | C | no repeated plan in logs; dev H-groups up | +6..12 |
| 4 | Ordered tasks end to end (instruction -> plan -> expert) | C + B | ordered tasks in dev/blind solved in order | +3..8 |
| 5 | Expert skills for every part x seat (M30 bolt -> hole, washer inside-grip, standing/leaning parts) | B + Aymeric (tracks/BRIEF_skills.md) | per-pairing success >= 90 % with true state | +4..8 |
| 6 | Gentle contact: safety-stop score = normal score | B, then C | PROXY(safety) within 5 of PROXY | real arm |
| 7 | Timing guards: twin planning capped by remaining steps and /act budget; exceptions re-plan, never hold still | C | no rep > 60 s /act; no "hold" endings | tail risk |
| 8 | Real-arm perception: table-region filter, tape colours, fixture offset from the cell scan, segnet with real backgrounds | C + D + Daniel | real-frame test: 1-3 parts per frame, fixture within 10 mm | final |
| 9 | Speed, only after success rates settle (each halving of steps = +10 x precision) | B | steps per task down, success unchanged | +3..8 |
| 10 | Data recipes with SmolVLA (D0-D4), only on idle containers | A | arm table with paired tests | info |
Stopped: pi0.5, ACT, FLUX 3 Action, public robot datasets, tuning tray speed, self-scored submissions.

## Cadence
- Every hour: the best rc-gate PASS since the last slot is packaged and submitted; if none passed, skip the slot.
- After each judged run: per-task scores + public log lines go to STATUS.md and to track C within 10 minutes.
- Sun 10:00 London: freeze features; only gate, package, submit. Keep the last two slots for the best build and a fallback.
- Real-arm rule: among builds within 2 points of the best PROXY, prefer the one with the best safety-stop PROXY.
