# Incoming: finished changes waiting to go into the lead's build

**Why this exists.** The policy source lives in the lead's Track C trees, which are not on origin, and packaging
replaces the content of `submit` with each build. Changes that Daniel's sessions merged into `origin/submit` by hand
(PR #4, #5, #11, #16) therefore never reached sub-15 to sub-20 [checked on the public tag sub-20, 21:10 London]. This
folder is the one place where finished, measured changes wait, in a form that goes onto the newest build with one
command. `origin/submit` is no longer used for this: it has diverged from the lead's packaging line since 17:20
(sub-14 + those four PRs). Do not package from it and do not add to it.

## Lead / Track C integrator: taking them (one command, before the gate)
In the build's policy repo (the folder that holds `rcpolicy/`), with `DAVE` = a checkout of main:

    for f in $DAVE/tracks/incoming/[0-9]*.diff; do patch -p1 -s -f --dry-run < "$f" > /dev/null && patch -p1 -s -f < "$f" && echo "applied $f" || echo "SKIPPED $f"; done

Then build and gate as usual; the gate decides. Each patch touches different files, so they apply in any order and
any one can be left out. A patch that no longer applies is skipped, not half-applied: say so on issue #18 and it gets
re-ported. The same content as commits: `git fetch origin incoming`; `origin/incoming` = the newest public build +
one commit per patch.

Please answer on issue #18 in one line ("Lead: took 01 and 02 in build 18"). A patch that is in a public build is
removed from this folder.

## The list (base: sub-21; the patches also apply to sub-20)
Our side measures on Modal with the gate settings (stratified seeds, 8 reps, wide extras, normal and safety stop
enforced) against the plain build on the same seeds. Blind and sealed are not run: those sets are only on Vato's
machine. Two runs of one build differ by about two finishes or half a proxy point per set.

**Status at the lead (issue #18, 22:15 to 22:20 London):** `tracks/incoming` is applied before every gate from now
on. 04 is in build 23 (`origin/explore/REAL`, the real-arm candidate). 01 (then both speed lines) and 03 are in
build 24 (`origin/explore/B24`, the simulator candidate), where the lead replaced the plain `v_free` change by a
distance-based speed profile: 48 tasks x 8 seeds against sub-20, mean 89.15 vs 87.83, finishes 372 vs 373.

Measured on sub-20, 288 scenes (proxy, finishes of 144):

| | plain sub-20 | + 01 turn line | + turn line + `v_free` | all (+ 02, 03, 04) |
|---|---|---|---|---|
| dev, normal | 90.84 (140) | 91.28 (140) | 91.79 (140) | 91.41 (139) |
| dev, enforced | 90.30 (139) | 90.79 (139) | 91.83 (140) | 91.75 (140) |
| hard, normal | 84.79 (134) | 86.10 (136) | 86.39 (135) | 86.33 (135) |
| hard, enforced | 85.58 (136) | 86.01 (136) | 85.97 (134) | 86.32 (135) |

| id | what | files | measured | status |
|---|---|---|---|---|
| 01 | **Take this one.** Heavy bolts turn at 0.049 rad per step in the insertion transit, like light ones (one line; `SK_ROTSTEP=0.049` in the build defaults does the same without code) | `bexpert/skills.py` | Loses no finish: normal 274 -> 276 (0 lost, 2 gained), enforced 275 -> 275. Points per episode +1.04 +- 0.78 (enforced +0.53 +- 0.40). Heavy-bolt tasks: steps 500 -> 461, precision 0.798 -> 0.817; other tasks unchanged. Not tested on the real arm: keep the old turn there (`SK_ROTSTEP=0.02` in the real-arm switches) unless it is tried on hardware | in build 24 |
| - | `v_free` 0.50 (was the second line of 01). No longer offered | (`bexpert/experts.py`) | Adds steps saved (375 -> 364) but flips the same scenes every run, both ways: lost `syn_nut24_pocket` 918820162, `hd_two_bolts` 2146380783, `hd_bn_dec` 509195022; gained two others; points +0.35 +- 1.26. In `hd_bn_dec` the first difference is where a laid-down bolt ends up. The lead's distance-based profile replaces it | superseded |
| 02 | Withdrawn. Seats already met at a planned stop count as placed | (`agent.py`, `twin.py`) | No effect on sub-20: the same scenes finish with and without it | - |
| 03 | Rule parser: seat named before the part, size word after "two bolts / nuts" ("the smaller one"), "littler" (PR #5) | `normalise.py` | Its own tests (PR #5): off-pool hard wordings parsed 66 of 74 instead of 28, held-out 301 of 312 instead of 299, nothing broken. Simulator on the gate sets: neutral, as expected with their mild rewording | in build 24 |
| 04 | Real arm only, behind `robot.real_cam`: blob filter for tape, glare and gripper fingers (PR #4); fitted wrist camera v2 and nominal fixture (PR #11) | `perception.py`, `robot.py` | Real frames [measured by the real-video session, `dataset_check/WRIST_CAMERA.md`]: parts read within 2 mm instead of 16 mm. Simulator: neutral, as intended | in build 23 |

| 05 | Flag `RCP_GENERICNOUN=1` (off by default). An instruction with no part word still gives a goal. "Move the object from the table into the tray." is the organisers' own sentence for `bolt_to_tray` in their real recordings; "Seat both parts in the fixture where they fit." (`hd_bn_var`) sends each part to its own seat unless a decoy makes it ambiguous | `task_parse.py` | 249 wordings from every task file: none that parses today changes. `hd_bn_var`, 8 gate scenes twice: 8/8 (plain 7/8, the other seven scores identical). Real recordings [Codex, issue #18]: tray goal in 4 of 4 first surveys, before 0 of 4 | PR #28, 23:15 |
| 06 | Withdrawn. Real arm only: always the colour-robust segmenter | (`perception.py`) | No gain over what ships: the colour gate already picks the robust net in 86 of 90 real home frames and scores the same 19 of 24 as forced robust [Codex, issue #18]. The 19 against 8 was against a forced plain net | - |
| 08 | Flag `RCP_SIDE_INSERT=1` (off by default, never on the real arm). M16 side insertion (Caliper, issue #22): a standing or leaning M16 bolt is gripped across the shank and inserted in one grasp, only when a spare twin plan finishes it and five perturbed replays (pose noise, lean +-3 degrees) all finish under 90 N | `agent.py`, `bexpert/experts.py` | [measured by Caliper, camera policy, sub-20 + turn line against the same with the flag on, same stratified seeds, normal and enforced] chosen in 12 of 288 scenes (4 dev, 8 hard), every one finished, no divergence after selection; the same 139/144 dev and 136/144 hard scenes finish on both builds, no flips; 286 fewer steps per selected dev scene and 215 per selected hard scene; precision on those +0.119 and +0.082; peak force 22.2 N and 55.8 N | PR #34, 23:40 |
| 12 | Flag `RCP_WORDFIX=1` (off by default; asked by the lead on #43, for the 01:22 build). Parser wordings: (a) a bolt to stand on its head in the tray, said without stand / standing / upright ("head-down", "on its head", "so that it stands", "upside down", "on end"); (b) an instruction that names only a washer and a bolt and no hole, pocket, tray or nut is washer-onto-bolt when the parsers give no goal or only a bolt-through goal; (c) order cues the parsers lack (afterward, lastly, subsequently, later, in that order, start / begin / finish with, as soon as, only when, not until, already), second-named goal first where the cue says so; (d) last resort: no goal from the text and none from the goal view, and exactly one washer and one bolt on the table -> washer onto the bolt | `task_parse.py`, `perception.py` (4 lines after `merge_goal_view`) | Parser alone [measured, `tracks/D_eval/phrasing_test/parser_ab.py`, parser of `explore/S22` at 51dfc0e]: flag off, all 510 collected wordings parse as before; flag on, of our own 294 logged and task-file wordings 2 change, both hard washer wordings that gave no goal before; botanical's 183 blind paraphrases: the 4 standing-in-tray misses are read (one-goal scenes 102 -> 106 of 106); hand-written lists: standing 6 -> 19 of 20, washer onto bolt 17 -> 22 of 22, order 11 -> 22 of 22 (`order_test.py`). Simulator [measured, camera policy, sub-22 against sub-22 + (a) and (b), wording arm `pose` = wordings the shipped parser misses, `RC_EVAL_GPU=A10G`, normal mode, 8 reps]: `s_stand_tray_m16` 0/8 (3.9 points) -> 8/8 (94.9); `s_stand_tray_m30` 0/8 (3.5) -> 8/8 (96.4); `s_w33_on_m24` 0/8 (0.0) -> 8/8 (97.0); the three other single-wording tasks of the group identical episode by episode. Not yet measured in the simulator: (c) and (d); `--safety` | offered, PR #45 |
| 13 | `SK_STANDSTEP=0.049` (default 0.02 = unchanged; asked by the lead on #43, finding 3.1). The held bolt is turned head-down at full joint speed on the way to the tray when a lying bolt has to stand in the tray (the two `ctl.goto` calls in `stand_bolt_in_tray`). Lane patch 01 does not cover this path | `bexpert/experts.py` | True state [measured, expert of `explore/S22` under the policy's safety layer, 43 tasks, 528 scenes per arm, arms 0.02 / 0.035 / 0.049, `expert_ab.py`]: `s_stand_tray_m16` 224 / 192 / 184 steps, `s_stand_tray_m30` 223 / 191 / 183, `hd_bolt_stand_tray` 154 / 143 / 139, 12 of 12 finish and Q 1.000 in every arm, peak force unchanged (7, 21, 18 N); all finishes 413 of 528 in every arm; of the 492 other scenes 484 are step-identical and 8 differ by 1 to 2 steps (one by 110) in tasks that never call this code. Camera policy [measured, sub-22 against sub-22 + 0.049, sweep group H3, 8 reps, `RC_EVAL_GPU=A10G` (all jobs on NVIDIA A10), normal and safety stop enforced]: `s_stand_tray_m16` 8/8 both, 284 -> 246 steps, 95.8 -> 97.9 points; `s_stand_tray_m30` 8/8 both, 274 -> 238 steps, 96.3 -> 98.4; identical in both modes; peak force 10 and 22 N unchanged; the four other tasks identical episode by episode. Not tested on the real arm: keep 0.02 there | offered, PR #47 |
| 15 | Under `RCP_WORDFIX=1` (same flag as 12, applies on top of 12). The parser half of Meridian's base-bolt fix (#43): every washer-onto-bolt mention carries `on_mod`, the words that say WHICH bolt (small / large / mid, a size 16 / 24 / 30, `standing`, near_tray / far_robot ...), read from the words after on / onto / over / around; and `task_parse.on_base(mention, parts, fixture)` returns the bolt those words pick among the bolts on the table, or None when they do not decide. No behaviour change until `agent.py` / `twin.py` call it (the lead's or Meridian's `RCP_ONBASE` half) | `task_parse.py` | Parser alone [measured, `tracks/D_eval/phrasing_test/onmod_ab.py`, parser of `explore/S22` + 12 against + 12 + 15, flag on in both]: over 1,073 collected wordings nothing other than `on_mod` differs; 18 which-bolt wordings (`words_blind.json`) read 18 of 18 ("on the smaller bolt" -> small, "over the M24 bolt" -> 24, "on the standing bolt" -> standing, "on the bolt nearer the tray" -> near_tray, "on the bolt" -> None); before, only "the bigger of the two bolts" was read. `on_base` on a standing M24 + lying M30 scene: small -> M24, large -> M30, standing -> M24, 24 -> M24. Not run in the simulator (nothing consumes it yet) | offered, PR #48 |
| 40 | Flags `RCP_TRAYFAST=1` and `RCP_FULLRATE=1` (both off by default; #40, #60, #57). `RCP_TRAYFAST`: inside an ordinary tray goal (not a bolt that must stand in the tray) the part is released from carry height over the tray, the gripper closes until its opening is stable, the lift is 2 cm, and free moves are scaled to a 0.45 m/s flange cap instead of the safety wrapper's halving. `RCP_FULLRATE`: the same speed scaling on every task, only while no part touches the gripper. Applies to the stripped sub-25 tree. Real arm: add `RCP_TRAYFAST=0+RCP_FULLRATE=0` to the real-arm overrides | new `trayfast.py`, 2 lines in `twin.py` | `RCP_TRAYFAST` [measured, camera policy, judged image, 8 stratified seeds, same seeds, sub-25 weights]: bolt_to_tray 104.48 -> 110.72 (156 -> 102.5 steps), 8/8 in normal and enforced mode (stock enforced: 7/8, one protective stop); bolt_and_nut_to_fixture identical (87.76, 512.1 steps). True positions, 40 seeds: 144 -> 86 steps, 40/40, peak force 239 -> 8 N, peak flange speed 0.459 m/s. `RCP_FULLRATE` [measured, true positions only, 7 tasks x 16 seeds, enforced]: no finish lost, 2 to 10 steps saved per episode, precision unchanged on 6 of 7 (table on #60). Hard set through the camera policy: running | PR, 03:40 |

**Since sub-22 the public builds are published without comments, so these patches no longer apply to a public tag.**
They apply to the lead's source branches, inside `tracks/C_code_policy/` (01 targets `tracks/B_data/skills.py`
there). Check with `tracks/incoming/check.sh DIR`, where DIR is an export of that folder:
`git archive origin/explore/S22:tracks/C_code_policy | tar -x -C DIR`. 05 is also PR #28 and 08 is PR #34, both against `explore/S22`. 07 and 09 are numbers used by Devin's open PRs (#31, #33).

The tree with every patch passes the policy's own self-test (ALL PASS, CPU). Result files:
`tracks/D_eval/results/exp-s20*_r8_safe_*.json` (`s20` plain, `s20r` = turn line, `s20v` = turn line + `v_free`,
`s20p` = that + 02, `s20all` = all). `origin/incoming` = sub-21 + 01, 03, 04, one commit each.
The patches target a packaged build (they need `rcpolicy/bexpert/`); in the lead's source branches the expert
lives in `tracks/B_data/`.

## Our side: landing a change
1. Build it on top of the newest public build. `tracks/incoming/check.sh` prints the newest tag and whether each
   patch here still applies to it; `git fetch https://github.com/termvato/dave-policy.git '+refs/tags/sub-*:refs/pubtags/sub-*'`
   brings the tags into a private namespace of your clone.
2. Measure against the plain build on the same seeds, dev and hard, and run the self-test:
   `modal run tracks/D_eval/dave_eval.py --build exp-NAME --code-dir DIR --hf termvato/DAVE-policy --revision main --set dev --safety --no-post`
   (one Modal app per run: start them 30 s apart, the workspace has an app-creation rate limit).
3. Add `NN-name.diff` here (`git diff BASE CHANGE`, paths start at `rcpolicy/`), a row in the list, and the commit on
   `origin/incoming`. PR to main.
4. Tell the lead: a comment on issue #18 with the numbers (the lead's inbox watcher reads issue comments) and one
   line in Discord.
5. When a new public build appears, run `tracks/incoming/check.sh`; re-port what conflicts and re-measure.

Never push to `submit`, never create a `sub-N` tag, never touch the public repo: those are the lead's and Vato's.
