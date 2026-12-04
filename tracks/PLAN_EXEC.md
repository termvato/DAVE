# Execution plan (written Sat 28 Nov 14:30 CET by the lead; for any Claude Code session, incl. Opus, to execute)
Goal: highest contest total by Sun 12:30 London, with a build that also survives the real arm.
Total = (pub1 + pub2 + 1.5 x (h1+h2+h3+h4)) / 8. One more solved hidden task = about +13 on the total.
Protocols (skills in .claude/skills): rc-sync (every work item), rc-gate (every build), rc-package (lead only).
Evidence: docs/reviews/review_20261128_1430.md, docs/research/research_opensource_20261128.md, docs/research/research_synthetic_20261128.md, tracks/D_eval/intel/rivals.md.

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

## Additions from the harsh review of sub-12 (Daniel's session, Sat 28 Nov 19:30 London)
Evidence, code lines and the experiments: `docs/reviews/review_20261128_1900_harsh.md`; scripts, patches and three reviewer reports in
`tracks/D_eval/harsh_review/`. Measured on sub-12 with the stratified dev + hard seeds: 261 of 288 finished. A scene
with every part lying is solved 142 of 143 times; 26 of the 27 failures start with a leaning or standing bolt or a
nut on edge, and each ran the full 1,200 steps repeating one thing. Ten of the 27 are in the two three-placement
tasks, which the rules exclude (RULES.md:114); "of 17" below counts the rest. Owners are suggestions: take one, say
so in Discord.
| # | item | owner | done when | size [measured unless marked] |
|---|---|---|---|---|
| H1 | Leaning or standing bolt: after one missed grasp push it over and pick it lying; attempt k never equals attempt k-1 | C + B | public bolt + nut 16/16 and leaning M16 at least 22/24 on the stratified seeds | 3 of 17 in-scope failures, all on the public task, and the judged miss (+2.4 judged per rep) |
| H2 | Choose the right part: the goal picture is the start scene with only the goal parts moved, so start-against-goal difference says WHICH parts move; never re-type across shapes or two sizes; re-resolve instead of re-target (`agent.py:634-636`); goal count = filled seats; close-look nut-like blobs when a bolt is missing (a standing bolt reads as a nut) | C | decoy tasks, 8 reps each: no decoy seated, no `re-targeted` line | 7 of 17; two of them seat a decoy (score 0); every hidden task that tells parts apart by size [inference] |
| H3 | Gripper as caliper: a width mismatch sets the type and rules the part out; tray goals carry on when something is held | C | no plan repeated after a wider-than-expected grasp | 3 of the same 7, plus 1 tray grasp |
| H4 | Always act: escalation ladder when the twin has no plan; nudge or re-seat when "done" but the episode runs on | C + B | no failed episode with more than 150 idle steps | 2 of 17 directly; every failure today idles to step 1,200 |
| H5 | Bookkeeping: when a plan stops on purpose, record the goals the twin says are already met; identity by place, twin end pose after each plan. The met-goals part is MERGED into `submit` (PR #16, 3b6d6c6; carry it into Track C's tree). MEASURED on sub-14 (`tracks/D_eval/harsh_review/variants/sub14_met_goals_and_speed.diff`): `hd_wbn_three` 2/8, 4/8, 2/8 in three unchanged runs -> 7/8 in both patched runs; hard 81.10 against 78.28 and 78.78 (enforced 81.15 against 78.10); one knife-edge scene lost (`hd_b30_thru_w33` 1935737945, review section 9) | C | no `@last` search for a part the plan has already seated; washer + bolt tasks 8/8 | 2 of 17 in scope, 13 of 27 with the three-placement tasks |
| H6 | Carried-bolt transit that knows the safety box (`bexpert/skills.py` `plan_transit`). With TRUE poses [measured, `harsh_review/expert_ab.py`]: 80 of 420 scenes (38 % of the bolt-into-hole scenes, none elsewhere) end in a protective stop on `plane:right` or `plane:front` in this transit | B | no `plane:right` in twin plans, no relocation detour on public bolt + nut odd seeds | 32 of 288 episodes take 564 steps instead of 349 |
| H7 | Mechanical finish: guided release and M30 set-down as code defaults, washer released at 2 mm, bolts before nuts. With TRUE poses [measured] the M30 still scores only 0.77 where it limits precision (0.50 through cameras) and a change in free-line speed alone moves precision by more than 0.1 in 22 % of heavy-bolt scenes: the seating itself is chaotic | B | M30 position Q at least 0.9 through cameras on 16 seeds, peak force under 135 N | precision is +2.9 to +3.7 proxy in all; the M30 bolt is 38 % of it |
| H8 | Expert speed: heavy-bolt turn 0.02 -> 0.049 rad per step (`skills.py:314`), `v_free` just under the flange cap, waits that run to their cap, tray release above the wall, gripper pre-shape and small release. The first two are MERGED into `submit` (PR #16) and into `tracks/B_data`. MEASURED on sub-14: 369 -> 342 steps on scenes both finish (heavy-bolt tasks 484 -> 430), precision 0.805 -> 0.803. True state [measured, 420 scenes]: same 338 finishes, steps 241 -> 221, precision 0.946 -> 0.945; at the 0.049 turn the M30's height limits precision in 7 of 43 scenes (0 at 0.02, 1 at 0.035), level in points: re-test `SK_ROTSTEP=0.035` once M30 precision improves | B | true-state survey: equal finishes, Q within 0.02, steps down (passed for the first two) | first two lines: -7 % steps [measured]; the rest 20 to 28 steps per washer or insertion, 17 per tray place [reviewer estimates] |
| H9 | Parser: fixes 1 to 3 of `tracks/D_eval/harsh_review/parser_probe/REPORT.md` on top of PR #5 ("fixture tray" goes to a hole, "near the tray" goes to the tray, invented goals); pass the sentence order to the expert | C | probe set has no silent wrong seat; logged wordings unchanged | 2 of 17; one misread hidden wording costs up to 15 total [inference] |
| H10 | Perception steps: first look from the start pose (`variants/homelook.diff`), direct re-look after a planned stop | C | single-part tasks 15 steps shorter, finishes unchanged | +1.2 to +1.9 points per single-part episode |
| H11 | Use the thinking budget (7.8 s of 90 s used, 1 of 8 CPUs): parallel twins, shortest robust plan, pose-class noise in the robustness check | C | planning may use 60 s and 8 processes; fewer steps at equal finishes | feeds H1 and H8 |
| H12 | Gate and slots: pin one GPU type in `dave_eval.py` (same build, same seeds: 9 of 66 episodes differ between two runs); submit every hour at "not worse" (judged runs repeat exactly, best score counts); drop or down-weight the three-placement tasks; add a touching-clutter task and a +y task to the hard set | D + lead | two runs of one build agree on 95 % of episodes | process |
Measured and not worth doing: dropping the fixture close look (-1.0 proxy) or the per-part close looks (-5.4).

## Cadence
- Every hour: the best rc-gate PASS since the last slot is packaged and submitted; if none passed, skip the slot.
- After each judged run: per-task scores + public log lines go to STATUS.md and to track C within 10 minutes.
- Sun 10:00 London: freeze features; only gate, package, submit. Keep the last two slots for the best build and a fallback.
- Real-arm rule: among builds within 2 points of the best PROXY, prefer the one with the best safety-stop PROXY.
