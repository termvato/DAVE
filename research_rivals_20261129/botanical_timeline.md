# Botanical mews: what moved their score, and how fast they are now

Read-only audit of the rival repository (all 72 branches). Newest rival commit: 1290a7b, 28 Nov 23:28 London.
Nothing from the rival was run, imported or installed. Tools used: Read, grep, `git log / show / diff`.

Tags: [read] = seen in a file, diff or commit message (pointer given). [inference] = my reasoning.
Every rival number is their own claim. "oracle" = their true-pose harness. "camera" = their full policy in the
judge image (their team bench). Times are commit times, London (= UTC).

Short names used below
- P = SCRATCH
- E = P/rivals/botanical/wt_speed/datagen/expert.py (origin/stanley/speed @ 5d5d199, their main line)
- SP = P/rivals/botanical/wt_speed/policy/scripted_policy.py
- SAFE = P/rivals/botanical/wt_speed/policy/safety.py, W = P/rivals/botanical/wt_speed/policy/planner/world.py
- INS = P/rivals/botanical/wt_speed/policy/planner/instructions.py
- FIND = docs/FINDINGS.md on origin/perception (6ec17a7, 21:29). LOST = docs/reports/LOST_POINTS.md, same branch.
  Line numbers are those of `git -C P/rivals/botanical/repo show origin/perception:<file>`.
- TB = P/rivals/botanical/wt_suite/docs/team_bench.md
- OURS = P/ours/tracks (B_data/experts.py, skills.py, expert_lib.py; C_code_policy/rcpolicy/*.py)

Hidden-task rule. Per-hidden-task scores (H1 to H4) are quoted as numbers only. Not opened, because they hold the
rival's guesses about hidden-task contents: docs/reports/hidden_mix_analysis.md, modal_app/h1h4_tasks/, the
FIND section "Instruction parsing and hidden tasks" (lines 110-122), the LOST sections "Official ledger" and
"H4 proxies". Three score lines of hidden_mix_analysis.md (12, 13, 15) surfaced in a grep for score values; only
their scores are used. No text aimed at other teams' agents was found; their CLAUDE.md and HANDOFF.md only
instruct their own agents.

---

## 0. Headlines

1. Good news: on the two public tasks we are level with them, and we lead on H1. Judged per task, theirs (run
   #150) against ours: tray 104.30 / 102, fixture 85.15 / 86, H1 76.60 / 83, H2 100.02 / 95, H3 98.76 / 65,
   H4 83.24 / 82 [read FIND:18; ours from the brief]. H3 alone is 6.3 of the 6.5 points between those two rows:
   (98.76 - 65) x 1.5 / 8 = 6.33 [inference]. H2 is 0.94, tray 0.29. Speed on the public tasks is not the gap.
2. Their speed caps did not move their score. Joint step 0.045 rad and flange 0.48 m/s are the same in runs
   #54 (67.01), #104 (89.10), #150 (90.92) and at the tip [read: E at 89e960d:50,67; f37aca4:50,68;
   a82ade9:51,70; 02a406f:53,72; 5d5d199:53,72]. The 89.10 run still closed for 14 steps and lifted at 0.15 m/s
   [read f37aca4:datagen/expert.py:577-586].
3. 67.01 -> 89.10 was finishing, not speed: hidden sum 250.84 -> 352.26, public fixture about 59.6 -> 80.54
   [read FIND:14-15, hidden_mix line 15]. Causes in section 1b.
4. 89.10 -> 90.92 was the public fixture (+4.61: head press, wrist-3 choices) and H3 (+5.87), H4 (+2.52), with
   H1 -2.50 [read FIND:15,18]. The last +0.95 (91.87) is not recorded in the repository and is inside their own
   run-to-run noise estimate (FIND:150).
5. Our gripper timings are already quicker than theirs (close 7 vs 14 or 9 steps, open 4 vs 6). Our extra steps
   are perception moves (survey, fixture look, one close look per goal part), bolt turns at 0.02 rad/step, and
   the per-step ceil splitting of the flange cap (section 2, rows 3, 6, 21).
6. One risk flag for us (section 4b item 1): we reorder goals by rank when we see no order word. They did the
   same at 17:24, lost a hidden repetition in the next official run, and removed it at 18:07.

---

## 1. Timeline

### 1a. Official submissions

| Run | Code (branch) + weights | Commit time | Official | Tray | Fixture | H1 | H2 | H3 | H4 | Pointer |
|---|---|---|---|---|---|---|---|---|---|---|
| #46 | cf0d6cb (submission-v1, Krishnan's own camera policy) | 14:22 | 55.45 | 103.55 | 43.79 | 21.23 | 26.09 | 87.22 | 62.95 | [read FIND:13] |
| #54 | 89e960d (stanley/sim-data) + rc-scripted@9586bf1 | 15:38 | 67.01 | ~100.2 | ~59.6 | sum 250.84 | | | | [read FIND:14, TB:29, HANDOFF.md:45; public split is their approximation] |
| #104 | f37aca4 + rc-scripted@28fbe25 ("the 16:37 slot") | 16:37 | 89.10 | 103.83 | 80.54 | 79.10 | 99.55 | 92.89 | 80.72 | [read FIND:15, TB:28] |
| #119 | c25fbd4 + 28fbe25 | 17:31 | 86.64 | 103.74 | 83.79 | 65.90 | 99.55 | 92.89 | 78.73 | [read FIND:16, 50e2552 message] |
| (no number given) | 99bb23b (stanley/slot) + 28fbe25 | 18:50 | 88.83 | 104.30 | 84.18 | 76.92 | 99.55 | 92.89 | 78.73 | [read FIND:17] |
| not submitted | 536411c (stanley/slot), M16-only press | 20:26 | withdrawn | | | | | | | [read FIND:35] |
| #150 | a82ade9 + rc-scripted@976dad6 (v6) | 20:49 | 90.92 | 104.30 | 85.15 | 76.60 | 100.02 | 98.76 | 83.24 | [read FIND:18: "all finished", "selected for real arm"] |
| ? | not recorded | after 21:50 | 91.87 | ? | ? | ? | ? | ? | ? | [read: no "91.87" in any branch or commit message] |

Which commit scored 91.87 [inference]: most likely 02a406f (stanley/next, 21:45) with weights 976dad6.
Evidence: the 60-minute cooldown after #150 (its result was in their ledger by 21:08, commit 2107c55) opens the
next slot at about 21:50; nine side branches (tips 21:53 to 23:28) are built directly on 02a406f, three carry
"-02a406f" in the name; 440f925 (21:54) says "Pin H1/H4 comparison to next bundle"; gate/decoy-size/GATE.md on
origin/devin/1795903162-decoy-gate-files (22:28) calls 02a406f "Code baseline (origin/stanley/next)".
Alternative: 16fdbf0 (stanley/exp, 22:09); their bench lists "16fdbf0 @v6" and "16fdbf0 enforce real_cell"
(P/rivals/botanical/wt_suite/modal_app/team_bench.py:78-83), and one branch is rebased on it (69ee830).
5d5d199 is also in that bench list (:80-81).

Two facts from the ledger that matter to us:
- H2 and H3 were bit-identical in #104, #119 and 99bb23b. Their words: "the hidden scenes are fixed and the loss
  is something we changed" [read 50e2552 message]. So judged starts repeat between submissions, and a
  deterministic policy gets the same score on an unchanged task.
- Their own noise estimate once code changes: "paired A100 four-rep task means vary by SD 2.2-3.4 points; Q 0.44
  to 1.0 at equal steps" [read FIND:150]. That is about +-1.2 on the total [inference].

### 1b. What explains the jumps

67.01 -> 89.10 (+22.09) = public +3.07, hidden +19.02 (hidden sum +101.4) [inference from FIND:14-15].
Changes between 89e960d (15:38) and f37aca4 (16:37), all [read] from commit messages:
- Fast profile switched on by default (RC_FAST 0 -> 1 in 8ec1a97; 89e960d:policy/scripted_policy.py:67 has "0").
  Run #54 ran the slow profile; "fixture seed 6 needed 1,197 steps" (FIND:14).
- Blended up-across-down transits planned in full, safe reorientation spot, trapezoid joint moves (5ec253a,
  8ec1a97). These removed IK refusals for far-right parts.
- After a topple: wrist look at the landing spot instead of a trip to HOME, "saves ~260 steps per multi-topple
  episode" (e63b072). Several topple drop spots (8ec1a97, f37aca4): whole-suite oracle finishes 1470 -> 1542 of
  1856 (FIND:71).
- Washer grasp and gentle release: bolt_through_washer 8/8 (was 1-2/4), two_bolts 8/8 (was 5/8) (e63b072).
- Parser patch for new phrasings: their held-out set 497/633 -> 633/633 (8ec1a97).
- New perception weights (9586bf1 ResNet34 -> 28fbe25 "ConvNeXt-v3 + real/sim classifier", TB:28).
- Their bench for exactly this step: 5ec253a + old weights 254/280 finishes, public 81.0, variants 78.6;
  8ec1a97 + new weights 270/280, public 93.4 (16/16), variants 87.6 (TB:34-38). Washer over a bore 0/16 -> 12/16,
  "the nut is never seated at seed 6 in 5 of the 7 fixture tasks" -> 8/8 (TB:80-83).

89.10 -> 90.92 (+1.82): tray +0.47, fixture +4.61, H1 -2.50, H2 +0.47, H3 +5.87, H4 +2.52 [read FIND:15,18].
- Fixture: head press on the dropped M16 (ddd623c: Q 1.0 on 7/8 seeds, oracle fixture mean about 81 -> 84.9;
  official 80.54 -> 83.79 in #119), then least wrist-3 headings (2a929b9: 560 -> 522 steps) [read].
- Tray: quick grasp for heavy bolts (e25ef17: 161 -> 155 steps) [read].
- In between they lost and recovered points: #119 (86.64) added bolts-first reordering, push-over topple, the
  press on all three bolt sizes, a new washer release and a 3 mm washer re-plan tolerance (`git log
  f37aca4..c25fbd4`); H1 fell 13.2, H4 fell 1.99. 99bb23b removed the reordering, the push-over, the M30 press
  and the new washer release: H1 back to 76.92, H4 unchanged at 78.73 [read FIND:16-17, 50e2552, e52e9a6].
- #150 also changed the perception weights to v6 and shipped parser fixes (a59a795, 02bc3c3, 16f4454, 0788616),
  nut centring (ff8669f) and the tray finger spin (05cdeec) [read: `git log 99bb23b..a82ade9`].

90.92 -> 91.87 (+0.95): unrecorded. If it was 02a406f, the changes since a82ade9 are: nut push-over, -60 degree
nut tilt, no separate look after a topple, quick grasp for the toppled bolt, tray releases that clear the block,
recovery set-down, standing-tray clearance. Their oracle fixture went 522 -> 470 steps over those commits [read
0e02c27, 3ee7c9a, 65880c5, 2f65eb2]. +0.95 is within their stated noise [inference].

### 1c. Change log, 15:38 to 23:28

Main line = stanley/sim-data, later stanley/next, stanley/exp, stanley/speed. Other branches are marked.
"Effect" is the number in the commit message unless a FIND/LOST/TB line is given. All [read].

| Time | Commit | Author | Change | Their measured effect |
|---|---|---|---|---|
| 15:38 | 89e960d | Stanley | Safety-limited planner: flange retimed to 0.48 m/s, J1/J3 limits, box check on every IK solution | own harness tray 150/150, fixture 128/150, 0 stops in 600. Run #54 = 67.01 |
| 15:58 | 5ec253a | Stanley | Safe reorientation spot, trapezoid joint moves, wrist 3 kept near HOME, all topples before one look | none in message |
| 16:07 | 8ec1a97 | Stanley | RC_FAST on by default; blended transits; parser patch; reachable tilt for hole grasps; several drop spots | parser 497/633 -> 633/633; bench 254 -> 270 of 280 (TB:34-38, with new weights) |
| 16:13 | e63b072 | Stanley | Wrist look after topples (HOME only if not found); gentle washer release; firmer washer grasp | "~260 steps per multi-topple episode"; bolt_through_washer 8/8 (was 1-2/4) |
| 16:15 | c79d872 | Stanley | Topple drop: low route only when the path keeps 20 cm from the fixture | none |
| 16:23, 16:24 | e8dd54b, 31bccb6 | Stanley | Lean the grasp approach outward or inward when straight down leaves the safety box | none |
| 16:37 | f37aca4 | Krishnan | Topple drop spots also toward the workspace centre | oracle 1470 -> 1542 of 1856 (FIND:71). Run #104 = 89.10 |
| 16:43 | 419cba4 | Stanley | Washer: press-unclamp-step-off release, ramped bore clamp with retry in place | washer tasks 15-16/16 oracle. Release later reverted (18:50) |
| 16:51 | ec48e3c | Stanley | Push a straight-standing bolt over with closed fingers | "about 120 steps instead of 290". Off by default since 18:11 |
| 17:11 | ddd623c | Stanley | Head press after the drop (1.5 mm, closed fingertips) | M16 tilt 1.4-1.8 deg -> 0.15-0.7 deg, Q 1.0 on 7/8; fixture about 81 -> 84.9 |
| 17:16 | 5ababfa | Stanley | Topple drop candidate with the least wrist-3 turn | 58-task sweep 1675 -> 1686 finishes, mean 83.13 -> 83.73 |
| 17:24 | 26c070a | Stanley | Bolts first when no order words; skip the press after step 850 | fixture bolt Q 1.0 on 8/8 (was 7/8). Reorder removed 18:07 |
| 17:31 | c25fbd4 | Stanley | Washer over a hole back to a 1 mm rest (the 4 mm press: washer_over_bore_m24 103.5 -> 88.3) | Run #119 = 86.64 |
| 17:32 | 7f7339a | Stanley | Prototype, off: insert a bolt held by its head (RC_BOLT_HEAD) | M16 Q 0.92-1.0 oracle; later rejected (FIND:103) |
| 17:37 | ec1d56a (yubo/devin-planner-speed) | Yubo | Shorter grasps for heavier parts in tray-only plans | 190.06 -> 182.85 mean steps, +0.59 points, 288/288 |
| 17:37 to 20:26 | b11b8ad, fa48013, 97b9456, c05170c, 99ee56b, f5743f5, 70765f5 (yubo/devin-rt-speed, -next; not merged) | Yubo | First transit retiming (cap 0.46), shorter pick yaw, IK retry on dense plans | nut-pocket runs 217.18 -> 207.08 steps, +0.70, peak flange 0.4997; dense plans 1718 -> 1730 finishes, peak 0.5134 |
| 17:54 | e25ef17 | Stanley | Quick grasp for M24+ nuts and for heavy bolts going to the tray: descent 0.12 -> 0.20, close 14 -> 9, lift 0.15 -> 0.25 | tray 161 -> 155 steps; fixture 567 -> 553; all_nuts 499 -> 464. Same on bolts to holes: -4.9, so not used there |
| 17:56 | 7f1ee61 | Stanley | Perception: drop a "small bolt" detected on a bigger bolt's axis | fixed a two-M16 plan that timed out |
| 18:07 | 50e2552 | Stanley | Remove bolts-first reordering; press only M16 and M24 | reason: #119 lost a hidden rep (79.10 -> 65.90) |
| 18:07 | c70a461 | Bowen | Less force: M30 stood in the tray is released 30 mm up; nut tilt-drop 24 mm higher near the fixture | none |
| 18:11 | e52e9a6 | Stanley | Press bolts through washers at any size; push-over topple off by default | "H1 bisect" |
| 18:15 | a241f24 | Stanley | Real-arm mode ghost filter | never fires in sim |
| 18:18 | 23ff6f2 | Stanley | Re-plan: washer counts as seated within 6 mm again | isolates the planner change for the next slot |
| 18:22 | a59a795 | Stanley | Parser: seat-first phrasings, short/long, ring = washer | their rt suite 1920/1920 |
| 18:34 | ff8669f | Yubo | Nut release 0.5 mm toward the robot; M24 nut opens only to flats + 12 mm | shipped in #150 (FIND:75); "camera seed 4 lost 5-10 precision points on three nut tasks" (FIND:90) |
| 18:42 | 6a65d19 | Stanley | Re-plan: washer seated within 4 mm | between the 3 mm and 6 mm failures |
| 18:44 | 4138b2f | Stanley | Public fixture task: size remap for the real arm | never fires in sim |
| 18:50 | 99bb23b (stanley/slot) = 3de1fc8 | Krishnan | Washer over a hole released like f37aca4 again | washer_over_bore_m24 13/16 -> 16/16, Q 0.80 -> 0.91. Submitted = 88.83 |
| 18:54 to 19:05 | 02bc3c3, 16f4454, 0788616 | Stanley (Krishnan's PR #16) | Parser: blind paraphrase fixes | 168 -> 183 of 183 |
| 18:57 | 05cdeec | Stanley | Tray: flat parts turned so the fingers open along the tray's long side | fixes >150 N on the tray rim; hover part left out (175.7 N stop) |
| 20:26 to 20:34 | 536411c, 34bcb44, 4ab3825 | Stanley | M16-only press, then reverted | withdrawn (FIND:35) |
| 20:35 | 2a929b9 | Stanley | Grasp and place headings by least wrist-3 turn | fixture 560 -> 522 steps; bolt_to_hole 256 -> 230 (82.4 -> 90.2); two_bolts 600 -> 500; all_bolts 903 -> 778 |
| 20:45 | 8e7d7fd (devin/1795898568-in-place-recovery; not merged) | Krishnan | Local re-plan before homing on the first plan failure | none |
| 20:49 | a82ade9 | Stanley | Public fixture: bolt sizes by rank (real arm) | never fires in sim. Run #150 = 90.92 with v6 weights |
| 20:58 | 2ca317a | Stanley | Recovery: a part still in hand over the fixture is carried back to its pick spot and set down | oracle wide fixture 12/12, bolt_hole_nut_tray 12/12 |
| 21:01 to 21:07 | 2f00363, a825c80, 127ba49, 0e02c27 | Bowen, Stanley | Push an on-edge nut flat with closed fingers, for any pocket nut | nut_to_pocket 168 -> 159; all_nuts 473 -> 458; fixture 522 -> 509 |
| 21:13 | e3b6412 | Bowen | Tray releases clear the fixture block (yaw, shift, higher release) | 887 -> 892 of 896 finishes, stops 6 -> 1, mean 93.39 -> 93.98 |
| 21:21 | 3ee7c9a | Stanley | Nut tilt-drop: offer -60 deg too, no half turn | fixture 509 -> 487 steps |
| 21:32 | 65880c5 | Stanley | No separate wrist look after a topple; the pick's hover look searches 10 cm | fixture 487 -> 477; two_bolts 15 -> 16/16; all_bolts 15 -> 16/16 |
| 21:35 | 2f65eb2 | Stanley | Quick grasp for the bolt being toppled; no rest wait after the drop | fixture 477 -> 470; bolt_to_hole 228 -> 224; two_bolts 514 -> 506; all_bolts 842 -> 832 |
| 21:38 | 9dc0164 | Krishnan | Three bolts for three bores with a duplicate size read: relabel by class odds | none |
| 21:45 | 02a406f | Krishnan | Standing bolt into the tray: skip headings whose descent brings the wrist camera to the block | 15/16 -> 16/16, max 444 N -> 107 N, +13 steps. Probable 91.87 code |
| 21:46, 22:35 | 0f48cb0, 69ee830 (yubo/tray-settle-skip, -exp; not merged) | Yubo | Tray drops without the servo settle | oracle mean 93.858 -> 93.968; "fast to contact" gave a new 190 N stop |
| 21:54 | ba180e8 (devin/...-lift-on-settle-02a406f; not merged) | Krishnan | Lift once the measured opening is stable | none |
| 21:54 | 57adb47 (devin/1795901276-distractor-grasp-transit; not merged) | Krishnan | Nut grasp yaw chosen among the three flat pairs by clearance and wrist-3 travel | none |
| 22:09 | 961c62c | Krishnan | Continuous retiming for empty-handed transits | none in message |
| 22:09 | 11f1a75 | Krishnan | Bolt first on the public fixture task only | camera n=288: 83.48 vs 80.94, Q 0.835 vs 0.662, costs 77 steps (FIND:99) |
| 22:09 | 16fdbf0 | Krishnan | No pre-release settle for the M30 nut in its pocket | none |
| 22:34 | e800b5a | Stanley | Parser: keep the text's order around a washer goal; "in that order" lists | their red-team instructions 61/64 -> 64/64 |
| 22:34 | 5d5d199 | Stanley | Env knobs for caps and waits, defaults unchanged | none |
| 22:35 | 17b90a0 (devin/1795900530-transit-speed; not merged) | Krishnan | Retiming also while carrying, except washers and stacked parts | none |
| 22:44 | 3e2c1cc (krishnan/suite-gate-files) | Krishnan | Bench: 49 suites, per-policy env overrides | bench only |
| 22:45 | 8cfd013, d9efe6a (distractor branch; not merged) | Krishnan | Nut pickup yaw near the fixture; bolt head in grasp clearance | none |
| 23:16 to 23:28 | 0cf5905, edf4d16, 1290a7b (devin/1795892060-4part-recover; not merged) | Krishnan | Wrist survey only when a 4-part instruction is not resolved from step 0; size repair | none |

---

## 2. Settings side by side

Their numbers are at 5d5d199. Ours are from the export in P/ours. "E:n" = line n of E.

| # | Setting | Theirs | Ours |
|---|---|---|---|
| 1 | Joint step per 50 ms | 0.045 rad planned, RC_STEP_LIMIT (E:53; used E:524, 537, 559). Engine clamp 0.05 (E:52, 466) | 0.049 in the expert (OURS/B_data/expert_lib.py:32, 272); 0.048 in policy moves (rcpolicy/motion.py:15, 83) |
| 2 | Flange cap | Plan 0.48 m/s, RC_FLANGE_SPEED (E:72, 515; tray carry 0.48 or 0.46, E:699). Retimed transits 0.445, RC_TRANSIT_SPEED (E:73, 529). Last guard 0.45, RC_MAX_TCP_SPEED, on every outgoing delta (SAFE:47-48, 104-107; SP:327). Effective 0.45 [inference] | 0.52 default in this export, RCP_FCAP (rcpolicy/twin.py:530; agent.py:67). Speed-search profiles 0.55, 0.55, 0.52 with predicted peak < 0.53 (agent.py:871-875, 922, 927). The brief says 0.45: not seen in this export |
| 3 | A step over the cap | `_stream` splits each planned segment with ceil() (E:524). `_stream_retime` resamples the whole path at the cap, with at least one step per planned segment (E:529-548), only when the gripper command is >= 0.85 (E:594-597, 784-787). SAFE scales a step, it does not split (SAFE:104-107) | Each step is split into ceil(v / cap) equal sub-steps in the twin (twin.py:594-600) and again in the policy (agent.py:107-111). A step at 0.53 m/s runs at 0.265 [inference] |
| 4 | Free transit | One blended up-across-down path, corners rounded 5 cm, min-jerk profile at mean 0.50 m/s, rotation in the first 70% (E:582-598, 737-780). Height 0.30 m (E:57). Rotation 1.5 rad/s (E:491, 765) | Lines at v_free 1.2 m/s, no ramp, joint clamp binds (experts.py:36; expert_lib.py:350-369). Stop at each corner: settle to 0.03 rad, up to 6 steps, twice per transit (experts.py:44, 201-210). z_safe 0.32 (experts.py:48) |
| 5 | Joint-space moves | Trapezoid, 6-step cosine ramps, 0.045 rad (E:559-573). HOME taken at the nearest full turn of wrist 3 (E:550-557) | Constant 0.049 (expert_lib.py:411-421). Looks: 0.048 x 0.9 (perception.py:1329, 1388) |
| 6 | Turning a held bolt | Carry factor 1.0 for every part (E:390, 915). The turn happens inside the transit | w_bolt 0.6 rad/s (experts.py:45). 0.02 rad/step for bolts over 20 g on the way to a hole (experts.py:823-825; skills.py:313-314). 0.02 rad/step for every bolt in stand_bolt_in_tray (experts.py:981, 983) |
| 7 | Before the grasp | Hover 7 cm above (E:833). Wrist look there: hold 3 steps + new observation (E:875-876). Pre-open 2 steps (E:892) | approach_h 0.06 (experts.py:39). No look inside the plan; close look before planning (row 21) |
| 8 | Grasp descent | 0.12 m/s, quick 0.20 (E:895). Then settle: 0.004 rad, up to 25 steps (E:474-481, 896) | v_near 0.25, last 2 cm at 0.08 (experts.py:37, 63-64, 143-150). Settle 0.003 rad, up to 6 (experts.py:163) |
| 9 | Close | 14 steps, RC_CLOSE_STEPS; quick 9, RC_CLOSE_QUICK (E:905-906). Washer: ramp 8 + hold 8 (E:899-903) | close_steps 7 (experts.py:40, 165). Policy grasp check 8 steps after the close command (agent.py:1224-1228) |
| 10 | Who gets the quick grasp | M24, M30 bolts and M24, M30, M36 nuts only (E:56, 926-930): nuts always, bolts going to the tray (E:1266, 1318), the bolt being toppled (E:1821). Never bolts going to holes | One profile for all |
| 11 | Lift | 10 cm at 0.15 m/s, quick 0.25 (E:834, 916). Topple lift 5 cm (E:1821) | lift_h 0.08 at 0.25 (experts.py:42, 394). Nut 5 cm at v_free (experts.py:529) |
| 12 | After the lift | Hold 3, RC_LIFT_HOLD (E:917). Grasp ok if the measured opening > 0.11 (W:280-282) | No hold. holding() check, gripper > 0.08 (experts.py:184-185, 395) |
| 13 | Before the place | Hover 6 cm, 5 cm for holes and pockets (E:932, 1405, 1491). Fixture look there: hold 3 + new observation (E:1016-1017) | Bolt: high pose +6 cm, pre pose +3 cm (experts.py:46-47). Servo at the high pose up to 30 steps, at the pre pose up to 40 (skills.py:354, 383) |
| 14 | Place descent | To 2 cm above at 0.20, last 2 cm at 0.06 (E:1030-1032) | v_near, last 2 cm at 0.08 (experts.py:63-64). Tray: last 6 cm at 0.06 or less (c2plan.py:120-137) |
| 15 | Settle before release | Up to 12 steps (E:1035-1036). None for the M30 nut in its pocket (E:1405-1406) | Nut: 0.002 rad, up to 8 (experts.py:553). Bolt: guarded seat + settle up to 10 (skills.py:276). Tray: none (experts.py:363-365) |
| 16 | Release | 6 steps, RC_RELEASE_STEPS (E:1038); slow profile 10 | open_steps 4 (experts.py:41, 224-225); +2 hold after a bolt (skills.py:411) |
| 17 | Retreat | 8 cm at 0.25 (E:933, 1047) | 6 cm at v_free (experts.py:228-230). Bolt: back out 4 cm, then up to 0.25 m (skills.py:412-417) |
| 18 | Head press | M16, M24 and any bolt through a washer (E:1493, 1504). Skipped after step 850, RC_PRESS_UNTIL (E:1500). 1.5 mm at 0.015 m/s, hold 4 (E:1514-1531). About 60 steps (26c070a) | M16 only (c2plan.py:192). 3 mm over, last 6 mm at 0.02 m/s, holds 4 + 4 (c2plan.py:195-207). No step guard. M24, M30: centre and pre-lower before release (c2plan.py:215-289) |
| 19 | Standing or leaning bolt for a hole | Quick grasp low on the shank, carry upright, tilt 60 deg over a free spot, let go 12 mm above the table, no wait, no look (E:1808-1836, 1567-1639). Push-over is off (E:1742) | Export: lay down at 50 or 40 deg, hold 4, lift, hold 6, push over if still up, hold 8, then a checkpoint and re-perceive (experts.py:559-642; c2plan.py:33-114; twin.py:283-296). The newer pick_side_bolt path is not in the export |
| 20 | Nut on edge | Push flat at 0.08 m/s, hold 14, wrist look from 0.19 m (E:1838-1935, 1649-1676) | Push at 0.08 m/s, up to 3 tries, hold 6 (skills.py:491-522), then a checkpoint |
| 21 | Perception moves | None at the start: plan from the step-0 images (SP:158-207). Looks are the 3-step holds of rows 7 and 13 | Survey move (perception.py:703), second survey unless skipped (765-772), fixture look from 0.50 m when a fixture goal exists (990-995, 1320-1339), close look per goal part from 0.36 m, "~25-35 steps each" (1341-1343, 1388) |
| 22 | End of episode | Lift to 0.32 m, hold up to 40 (E:1131-1133). The episode ends after a 6-step success hold (26c070a message) | Hold 10 to 12 (experts.py:1088; twin.py:301) |
| 23 | Chunks | Up to 16 actions; a chunk ends where the plan needs a new observation (SP:28, 320-322) | Up to 16; 4 in contact windows (agent.py:1249-1251) |
| 24 | Fast profile | RC_FAST = 1 by default since 16:07 (SP:145). RC_SPEED 1.0 (SP:144) | Speed search over three profiles when the plan holds in all perturbed twins (agent.py:865-932). RCP_IDLETRIM off (agent.py:894) |

About commit 5d5d199 [read diff]: it only turns seven constants into env reads, defaults unchanged. No file in any
branch sets them (grep of all 72 branches). RC_STEP_LIMIT, RC_FLANGE_SPEED and RC_TRANSIT_SPEED are read once at
import; the other four at each call. Raising RC_FLANGE_SPEED above 0.45 does nothing unless RC_MAX_TCP_SPEED is
raised too, because SAFE scales every delta to 0.45 [inference from SP:327, SAFE:104-107]. So a sweep was
prepared but no result is committed.

Their measured overshoot: with a commanded cap of 0.46 the peak flange speed in sim was 0.4997 m/s, and 0.5134
in the dense-plan variant [read c05170c, 99ee56b messages]. That is 9 to 12 percent over the command. The 0.445
cap is "matches SafetyLimits 0.45, keeps sim peak < 0.50" (E:73). At a 0.52 command the same ratio gives 0.57 to
0.58 [inference].

---

## 3. Per-task steps and scores: theirs and ours

Their camera rows are 24 repetitions each at 0788616 (19:05), public profile, seeds 8-31, judge image; steps =
sim seconds x 20 [read LOST:58-96]. Their oracle rows are seeds 0-15 from commit messages. No camera table exists
in the repository for anything newer than 19:35. Ours: OURS/C_code_policy/speed_table_20261128.txt, column
combo_e0 (8 seeds); our task names are matched by name only, start poses not checked.

| Task kind | Theirs | Ours |
|---|---|---|
| Bolt or washer to tray (public) | camera 161 steps, 104.04, 24/24 (LOST:63). Oracle 161 -> 155 (e25ef17). Official 104.30 = about 157 steps at Q 1 [inference] | 171 steps, 103.1 (base 198, 101.0). Judged 102, about 180 |
| Bolt + nut to fixture (public) | camera 540 steps, 84.07, 24/24 (LOST:62). Oracle 560 -> 522 -> 509 -> 487 -> 477 -> 470 by 21:35, 86.2 at 477 (2a929b9, 0e02c27, 3ee7c9a, 65880c5, 2f65eb2). Official 80.54, 83.79, 84.18, 85.15. Their floor estimate 373 steps; "press plus topple alone take 207" (FIND:86) | 520 steps, 82.4 (base 530). Judged 86, 500 to 530 |
| Bolt + nut, other sizes | camera 490 to 544 steps, 79.4 to 85.4, all 24/24 (LOST:65-66, 70-72, 76-78). Oracle bolt_and_nut_by_size 431 -> 412, 86.4 (0e02c27) | hd_bn_var 666 (7/8, 69.9); hd_bn_dec 635 (7/8, 71.6); hd_b30n36_nf 667 (8/8, 74.8) |
| One bolt to its hole | camera M16 292 / 89.77, M24 286 / 89.09, M30 290 / 85.32 (LOST:64, 69, 75). Oracle 256 -> 230 -> 224, 90.2 | s_yaw180_b16 221 / 91.8; s_yaw180_b30 285 / 87.7; hd_bolt_var 383 (6/8) |
| One nut to its pocket | camera 212 to 254 steps, 99.3 to 100.3 (LOST:86, 89, 91). Oracle 168 -> 154 | hd_nut_var 228 (6/8, 72.5) |
| Two nuts to pockets | camera 347 to 351, 90.9 to 91.9 (LOST:84, 85, 88). Oracle 305 to 310, 95.0 | hd_two_nuts 438 (7/8, 75.7) |
| Three nuts | oracle 473 -> 458, 88 to 89 | s_three_nuts 399 (8/8, 90.1) |
| Two bolts to holes | oracle 600 -> 500 to 514 -> 506, 16/16, 77.6 to 80.2 | hd_two_bolts 872 (6/8, 58.8) |
| Three bolts to holes | oracle 903 -> 778, later 842 -> 832 (enforce), 16/16, 70.7 to 76.3 | s_three_bolts 1132 (5/8, 49.3) |
| Lying bolt stood in the tray | camera 177 to 183 steps, 102.3 to 102.8 (LOST:68, 74, 80); +10 to 13 steps since 02a406f | s_stand_tray_m16 280 / 95.5; s_stand_tray_m30 274 / 96.3; hd_bolt_stand_tray 191 / 101.8 |
| Nut to tray | camera 154 to 169, 103.3 to 104.7 (LOST:87, 90, 92) | s_n36_tray 169 / 103.2 |
| Washer over a bore | camera 156 to 188, 97.6 to 102.5, 23-24/24 (LOST:95-96) | hd_w33_hole_dec 168 / 91.1 (8/8) |
| Washer onto a standing bolt | camera 133 steps, 98.54 (LOST:94) | s_w33_on_m24 206 / 97.0; hd_w33_on_b30 256 / 86.8 |
| Bolt through a washer | camera 434 steps, 79.0, 24/24 (LOST:81) | s_m24_thru_w33 526 / 81.1; hd_b30_thru_w33 663 (5/8, 51.4) |
| Nut to pocket + bolt to tray | oracle 316 -> 301, 95.2 (0e02c27) | hd_nut_and_tray 390 / 88.4; s_nut_then_bolt_tray 336 / 93.3 |
| Whole suite | camera 839/840 (35 tasks) and 558/560 in the real-cell room (LOST:58, 112). Oracle catalog mean 93.86 at 16fdbf0, 441/443 (69ee830). Four-part red-team tasks on camera: 0/12, 0/14, 0/10 (LOST:36) | 335/384, mean 77.55, mean 399 steps. Different, harder suite |

Reading [inference]:
- Level or ahead: tray (10 steps behind locally, about 23 judged), public fixture (level at 19:35; they are now about 40 to 60 steps
  faster on oracle, with lower precision: their Q about 0.84 to 0.89, ours about 0.93 from 86 at 515 steps),
  M16 to hole, three nuts, nut to tray.
- Behind in steps: bolt stood in the tray (about +90), washer onto a bolt (+70 to +120), two nuts (+90), bolt
  through washer (+90 or more), two and three bolts.
- Behind in finishes: almost every task of theirs with one or two parts is 24/24 on camera.

---

## 4. What to take

### 4a. Items the lead already took: status at the rival, and details

1. Lay-down without push-over (from kestrel-loop). Not a botanical item. Their own way is different: tilt the
   held bolt 60 deg and let go 12 mm above the table; it falls flat; they check and fail if it did not (E:1828,
   1567, 1175-1178). Their closed-finger push-over of standing bolts is still off (E:1742).
2. Transit retiming. Changed since. The branch we ported from (17b90a0, 22:35, not merged) is the wider, newer
   variant: every transit, also while carrying, except washers and parts that go onto another part. The variant
   they merged (961c62c, 22:09) is narrower: only when the gripper command is >= 0.85, so empty-handed only
   (E:594-597, 784-787). Three details of theirs that may explain our lost finishes [inference]:
   - the cap for retimed motion is lower than their normal cap: 0.445 against 0.48 (E:72-73);
   - each planned segment keeps at least one step (E:539), so the min-jerk start and stop ramps of the planned
     path survive. Our `follow` has no ramp (expert_lib.py:350-369), so a retimed path of ours starts at the full
     cap in its first step;
   - measured peak 9 to 12 percent over the commanded cap (section 2).
   A smaller change with the same effect in our code [inference]: add the flange cap to the waypoint choice in
   `_follow` (expert_lib.py:356-363), so no step is ever over the cap and none is split in twin.py:594-600. Their
   only numbers for retiming: nut-pocket runs 217.18 -> 207.08 mean steps (minus 4.7 percent), +0.70 points,
   96/96 finishes (c05170c).
3. Lift once the opening is stable (ba180e8). Still on a side branch, not merged at 22:34, no numbers. Scope is
   narrow: only the M30 bolt going to the tray and the M30 nut going to a pocket, only with the quick grasp; 4
   steps always, then stop when two readings in a row are within 0.002 and the opening is >= 0.15; saves at most
   3 of 9 steps [read diff]. Tray drop without settle (69ee830): also not merged; +0.11 on their oracle mean,
   tray tasks +0.1 to +0.5; going fast all the way to contact gave a new 190 N stop, so they keep the slow last
   2 cm [read message].
4. No settle for the M30 pocket nut: merged (16fdbf0; E:1405-1406), M30 only, no numbers. Quick grasp for a
   toppled bolt: merged (2f65eb2), 7 fixture steps together with "no rest wait after the drop".

### 4b. Ranked: changes DAVE does not have (10)

Expected gains are [inference], with score change = Q x 10 x log2(old steps / new steps).

1. Run goals in the order of the text; do not reorder by rank.
   - What: their parser always executes in text order. It only rewrites "A after B", "A once B", "A as soon as
     B", "before B, A" and "start with B" (INS:178-183), and moves a washer ahead of the bolt that goes through
     it (INS:481-488). The one exception is task_id bolt_and_nut_to_fixture with the nut named first: bolt first
     (SP:115-121, 200-201).
   - Evidence: they added bolts-first reordering at 17:24 (26c070a). The next official run lost a hidden
     repetition (H1 79.10 -> 65.90). Their reason for removing it (50e2552): "an ORDERED task phrased without
     our order words ('once the nut is seated...', 'afterward', 'lastly') counts no placements out of order".
     H1 came back to 76.92 in the next slot (FIND:17). On their own red-team task an out-of-order plan "scored
     7.9 on 4/4 seeds even with true poses" (e800b5a).
   - DAVE today: without an order word the expert sorts goals holes, pockets, tray, stacks
     (experts.py:1045-1051, 1066-1067; called from twin.py:298-300). Our order words are then, first, after,
     before, finally, next, afterwards, followed, second, last (task_parse.py:28, 240). Not in the list: once,
     afterward, lastly, as soon as, start with, begin with, in that order.
   - Gain: if one of our failed repetitions is an order case, +70 on that repetition = +3.3 on the total.
     Not known whether it is; our H3 = 65 means at least one unfinished repetition.
   - Risk: low. Keep the washer-before-its-bolt rule and bolt first on the public fixture task (our M16 press
     only counts if a placement follows it). Effort: small.

2. Turn a held bolt at full speed, inside the transit.
   - What: they carry every bolt at factor 1.0 and blend the turn into the first 70 percent of one transit path
     (E:765-776, 915). No slow mode for the 65 g M30.
   - Evidence: lying bolt stood in the tray, camera: 177 to 183 steps for M16, M24 and M30 alike, 24/24 each
     (LOST:68, 74, 80). Bolt to hole: 286 to 292 steps for all three sizes (LOST:64, 69, 75).
   - DAVE today: 0.02 rad/step for every bolt in stand_bolt_in_tray (experts.py:981, 983) and for bolts over
     20 g on the way to a hole (experts.py:823-825; skills.py:313-314). Our s_stand_tray_m16 is 280 steps.
   - Gain: stood in the tray 280 -> about 195 steps = +5 per repetition of that kind. Heavy bolt to hole about
     40 steps = +2 x Q.
   - Risk: medium. They needed two fixes on this path: a clearance check against the fixture block (02a406f:
     444 N and a stop without it) and a 30 mm release height for the M30 (c70a461). Our own note says the M30
     turned in the grip when knocked (skills.py:295-296). Start with the 9 g M16 at experts.py:981.
     Effort: small.

3. Look from where the arm already is.
   - What: no perception move at the start. The part is re-measured from the 7 cm pre-grasp hover during a
     3-step hold, and the grasp is shifted by at most 3 cm and 20 deg (E:874-891, 1964-1982). The fixture is
     re-measured from the place hover and accepted only within 5 mm and 2 deg (E:1014-1029;
     wt_speed/policy/perception/estimator.py:842-858). After a deliberate topple there is no look at all: the
     predicted pose is kept and the next pick's hover look searches 10 cm instead of 4 (E:1119-1123, 878-886).
   - Evidence: 65880c5 fixture 487 -> 477 steps, "saving the detour (~20-45 steps per topple)"; e63b072 "~260
     steps per multi-topple episode" against a HOME trip. Their unmerged 4-part branch adds a survey only when
     the step-0 view leaves a named part unresolved (wt_4part/policy/scripted_policy.py:221-235, 245-271).
   - DAVE today: survey move, fixture look from 0.50 m, close look per goal part from 0.36 m at "~25-35 steps
     each" (perception.py:703, 990-995, 1341-1343), checkpoint and re-perceive after a topple or lay-down
     (twin.py:283-296; agent.py:1337-1363; the side-view check can skip the wrist survey, agent.py:1352-1361).
   - Gain: one-part task 171 -> about 140 steps = +2.9. Fixture 520 -> about 455 = +1.8.
   - Risk: high, effort large: our plan is fixed in the twin before moving, their look happens mid-plan. A
     smaller first step: make the first goal part's close look the start of its approach, and skip the close
     look for a part that only goes to the tray when the survey already sees it alone.

4. Washer onto a standing bolt in 133 steps.
   - What: no extra look at the bolt; grasp the ring with the pads low and close only to outer diameter minus
     3 mm, because a full close lets the pads ride over the rim (E:1554-1557); place from 4 cm above with the
     normal two-speed descent and no fixture look (E:1562-1563).
   - Evidence: camera 24/24, 133 steps, 98.54 (LOST:94).
   - DAVE today: two close looks at the bolt first (agent.py:1153-1159); full close on the rim
     (experts.py:399-408); guarded descent over the shank with a settle of up to 20 steps (skills.py:623-628).
     206 and 256 steps.
   - Gain: 206 -> about 140 steps = +5 x Q on that kind. Risk: medium. Effort: medium.

5. On a failure, do not drop a held part over the fixture.
   - What: if the tool is within 3 cm of the fixture footprint and holds a part, keep it closed, lift to 25 cm,
     go back over the spot it was picked from, lower to about 3 cm, then open (E:405-446).
   - Evidence: 2ca317a: a bolt dropped on or behind the fixture was misread or lost on re-plan; after the fix
     oracle wide fixture 12/12, bolt_hole_nut_tray 12/12.
   - DAVE today: on a divergence the policy opens at once and lifts 10 cm (agent.py:1339-1350).
   - Gain: finishes in recovery cases; a part left in a wrong seat can zero a repetition. Risk: low. Effort:
     small to medium.

6. Tray: place flat parts with the fingers along the tray's long side, and check the carry against the block.
   - What: for a flat nut or washer the place yaw is chosen so the fingers open along the long side
     (E:1207-1221, 1358). The carry into the tray is checked for gripper-to-fixture distance and can shift the
     drop up to 40 mm, turn a washer, or raise the release (E:643-732; wt_speed/datagen/tray_clearance.py).
   - Evidence: 05cdeec ">150 N" on the rim across the tray; e3b6412: 887 -> 892 of 896 finishes, stops 6 -> 1,
     peak force 130 -> 26 N in their real-arm physics.
   - DAVE today: tray yaw by least rotation; only a lying bolt is aligned with the long side
     (experts.py:329-339). Our enforce run shows 5 tcp_force stops in 384.
   - Gain: fewer force stops on tray drops of nuts and washers. Risk: low. Effort: small for the yaw rule.

7. Step guard for optional precision moves.
   - What: the head press is skipped after step 850 (E:1500-1501).
   - Evidence: 26c070a: without the guard their four-seat red-team task went "3 -> 0/32".
   - DAVE today: press without a step check (c2plan.py:183-210).
   - Gain: protects long multi-part episodes. Risk: none. Effort: one line.

8. Washer grasp by the ring, and its two releases.
   - What: one pad inside the bore, one outside the rim, "a three-point clamp that does not creep" (E:1248-1262);
     close ramped over 8 steps; one retry in place 1.5 mm further out (E:1341-1342, 1412-1413). Tray: let go
     from 6 cm up without a descent (E:1349-1354). Hole: rest 1 mm above the face, open only to ring width +
     6 mm, back off 4 cm (E:1421-1427).
   - Evidence: washer over a bore 0/16 -> 12/16 (TB:80), then 23 to 24 of 24 at 97.6 to 102.5 (LOST:95-96).
   - DAVE today: rim grasp with a full close (experts.py:399-408); guarded washer place (skills.py:598-641).
     Ours: hd_w33_hole_dec 8/8 but 91.1; s_wash_ypos_tray 0/8; hd_b30_thru_w33 5/8.
   - Gain: precision and finishes on washer tasks. Risk: medium. Effort: medium.

9. Two perception guards for several bolts.
   - What: a "small bolt" detected on a bigger bolt's axis is merged away (7f1ee61). With three bolts for three
     bores and two read as the same size, the duplicate with the best class odds for the missing size is
     relabelled (SP:90-112, 187-198).
   - Evidence: 7f1ee61 fixed a plan with two M16 goals that timed out; 9dc0164 has a test, no numbers.
   - DAVE today: not checked.
   - Gain: finishes on two- and three-bolt tasks (ours 6/8 and 5/8). Risk: low. Effort: small.

10. Use the fixed judged starts as a paired test, and pin the GPU locally.
   - What: judged starts repeat, so an unchanged task repeats its score exactly (50e2552). Locally "the same
     seed scored 74 vs 88 across GPU types" until they pinned the GPU (9ab7bdd; FIND:147).
   - DAVE today: not checked.
   - Gain: a failed repetition of ours on H3 will fail again until its cause is fixed; a slot can test one
     change against the last per-task scores. Risk: none. Effort: none.

---

## 5. Tried by them and rejected or reverted

| What | When | Why, in their words or numbers | Pointer |
|---|---|---|---|
| Bolts-first reordering for any instruction without order words | in 17:24, out 18:07 | Official #119 lost a hidden rep (79.10 -> 65.90); ordered tasks phrased without their order words count nothing out of order. Kept only for the public fixture task since 22:09 | 26c070a, 50e2552, 11f1a75 |
| Push a standing bolt over with closed fingers | in 16:51, off 18:11 | Second suspect for #119; it "relies on a wrist look at a freshly pushed bolt", which can take 1.5 s to stop falling and was seen 9 mm off | ec48e3c, ddd623c, e52e9a6, E:1742 |
| Head press on the M30 | out 18:07 | Head rests on the flat face, so the press "only cost ~60 steps; H4 -1.99" | 50e2552 |
| Head press on the M16 only | 20:26 to 20:34 | Withdrawn: M24 gains about 0.1 Q for the same steps, but the bisect showed no gain from dropping it; press off costs M16 fixtures 2.2 to 3.9 points | 34bcb44, 4ab3825, FIND:35 |
| Washer pressed 4 mm into the face | in 17:11, out 17:31 | washer_over_bore_m24 103.5 -> 88.3 | ddd623c, c25fbd4 |
| Washer press-unclamp-step-off release | in 16:43, out 18:50 | Drags the ring 5.4 to 5.5 mm off centre; 13/16 -> 16/16 after the revert | 419cba4, 99bb23b |
| Re-plan "washer seated" at 3 mm, then 6 mm | 17:11, 18:18 | 3 mm re-picked good washers; 6 mm left real misses. Now 4 mm | 23ff6f2, 6a65d19, SP:224-228 |
| Insert a bolt held by its head (all sizes) | 17:32, rejected by 21:23 | "554/560 finishes either way"; speed stops 0 -> 8 (0.60 to 0.73 m/s); lost M30 score | 7f7339a, FIND:103 |
| Quick grasp for bolts going to holes | 17:54 | "bolt_to_hole -4.9 in a 16-seed A/B": the bolt shifts in the fingers | e25ef17, E:861-864 |
| Wider (+-180 deg) heading search for bolt placement | 28 Nov | "cost finishes" | E:946-950 |
| Topple just before the pick instead of all topples first | by 20:13 | Tray unchanged, fixture 84.427 -> 84.276; 33 -> 35 stops | FIND:104, LOST:50 |
| Extra 60 deg self-axis drop candidates | time not given | Did not shorten the nut topple, broke a seed. (The later -60 deg tilt, 3ee7c9a, was kept) | FIND:101 |
| Smaller safety-box margin | time not given | Recovered 15, lost 5; parked | FIND:102 |
| 3 mm slow washer-retreat guard | before 20:49 | Failed on camera (M24 16/16 -> 15/16) though clean on oracle | FIND:106 |
| Slower swing for the standing-tray stop | by 21:29 | Contact and spring-off also at zero commanded delta; fixed by the clearance check | FIND:107, 02a406f |
| M30 release depth, gap, guided release | by 21:29 | Depth 10/20/35/50 mm gives Q 0.70/0.57/0.51/0.68; narrow gap dragged the bolt; guided Q 0.75 -> 0.49 | FIND:108 |
| Washer hover 3 cm over the tray, then descend | 18:57 | New 175.7 N stop on the public tray task | 05cdeec |
| Tray drop fast all the way to contact | 21:46 | New 190 N stop | 0f48cb0 |
| Shorter waits and descents on the fixture task | by 21:29 | "negligible or failed per-task checks" | FIND:86 |
| Dense-plan retiming and IK retry | 18:39 to 20:26 | Helped only before 2a929b9; on it "rescued 0/10 failures"; not merged | FIND:85 |
| Trusting proxy benches | by 21:29 | Proxy favoured 99bb23b by +2.31, official fell 0.27 | FIND:34 |
| Learned policies (SmolVLA, FLUX, pi0.5) for the deadline | by 17:45 | SmolVLA 0/6; FLUX one tray finish; pi0.5 paused | FIND:133-136 |

---

## 6. Open questions

1. Which commit scored 91.87: 02a406f or 16fdbf0. Not in the repository at 23:28.
2. No value for the new RC_* knobs is committed. Their bench file names a commit 6f8cf31 that is not in the
   clone (wt_suite/modal_app/team_bench.py:84-87); it may hold the next candidate.
3. Our flange cap: the export says 0.52 (twin.py:530), the brief says 0.45. Which one is in the judged build
   decides how much the ceil splitting costs.
4. Our H3 = 65: which repetition did not finish, and why. Our own portal result per repetition is the place to
   look. Item 1 of section 4b is one cheap thing to rule out.
5. Their step counts after 19:35 are oracle only. Camera numbers for 02a406f and later are not in the repository.
6. Whether carry retiming (17b90a0), lift on stable opening (ba180e8) and the tray settle skip (69ee830) get
   merged: all three were side branches at 22:35.
7. Does our expert's motion overshoot the commanded flange cap in the judged sim, as theirs does by 9 to 12
   percent? Not checked.
