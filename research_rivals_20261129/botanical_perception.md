# botanical mews: how they perceive, decide and recover, and what DAVE can take

Read-only study, night of 28 to 29 Nov 2026. Nothing from the rival repository was run or imported.
Tags: [read] = seen in a file, diff or commit message, pointer given. [inference] = my reasoning.
Numbers from the rival are their own claims. No hidden task names or contents are reported: their
"rt_*", "hx_*", "x_*", "var_*" tasks are their own guesses.
Text aimed at agents: HANDOFF.md and CLAUDE.md on their main line hold instructions for their own agents.
None is aimed at other teams. Treated as data.

Pointers
- S  = origin/stanley/speed @ 5d5d199 (folder wt_speed), their main line
- 4P = origin/devin/1795892060-4part-recover @ 1290a7b (folder wt_4part), not merged
- F:n / LP:n = origin/devin/1795899865-findings-ledger docs/FINDINGS.md / docs/reports/LOST_POINTS.md, line n
- RR:n, FV:n, SB:n = origin/yubo/real-readiness docs/real_readiness/real_readiness.md, fix_validation_a241f24.md,
  size_bias/size_bias.md
- RC:n = origin/perception docs/REAL_CHECK.md. TB:n = origin/krishnan/suite-gate-files docs/team_bench.md
- C/ = P/ours/tracks/C_code_policy/rcpolicy. B/ = P/ours/tracks/B_data.
  ST = P/ours/tracks/C_code_policy/speed_table_20261128.txt

In short
- Their main line never moves the arm to look. One network pass on the three step-0 images (arm at HOME) gives
  fixture and parts, and the first chunk is already the first transit. Later looks are 3-step holds at poses the
  grasp or the place needs anyway. [read]
- We make about 5 separate look moves before the first grasp motion of a two-part task. [read]
- Most of what they do rests on a keypoint network trained on rendered views. That cannot be copied in the time
  left. What can be taken are rules: goal order, size ranking, grasp check, when to look again, how to recover.

## 1. Looking budget, theirs against ours

| Stage | botanical mews (main line S) | DAVE (export in P/ours) |
|---|---|---|
| Before the first useful motion | 0 steps. Step-0 estimate from wrist + left + right at HOME, side-camera jitter solved together with the fixture on 16 fixture keypoints, parts fused across views. First chunk (up to 16 actions) is the transit to the first grasp. [read S policy/scripted_policy.py:158-168, 170-207, 282-334; S policy/perception/estimator.py:717-761] | Survey 1: joint move HOME to the survey pose, one observation [read C/perception.py:703-706, C/views.py:30-44]. Survey 2: second pose, skipped only when each mention has no size or position word and view 1 shows exactly one part of each named kind [read C/perception.py:679-694, 765-773]. Fixture close look, camera 0.50 m over the fixture, once per episode if any goal is not the tray [read :990-995, 1320-1339]. Close look at every goal part, camera 0.36 m above it, all before the first plan [read C/agent.py:1091-1119, C/perception.py:1341-1390]. |
| Survey moves | None. Branch 4P only: two fixed wrist poses, TCP (0.86, -0.38, 0.34) and (0.73, 0.275, 0.255), 8-step hold each, only when the text names 4 or more parts and the step-0 plan lacks a goal or a named M size. Never in real mode. [read 4P policy/scripted_policy.py:30, 163-171, 221-235, 245-271] | 1 or 2 at every survey. Extra close looks: up to 2 per survey (3 per episode) at side-camera detections in the blind zone, and up to 2 per goal part that the goal side views show staying put [read C/perception.py:1137-1168, 1021-1057; C/sidecam.py:468-497]. |
| Look before a pick | At the pre-grasp pose, 7 cm above the grasp: hold 3, new observation, wrist-only network pass, nearest same-kind detection within 4 cm (10 cm for a part just toppled), then a re-centre move of at least 2 steps. The grasp moves rigidly, at most 3 cm and 20 deg. [read S datagen/expert.py:852-891, 1964-1982; estimator.py:769-792, 825-840] | The dedicated close look above. Code comment: "~25-35 steps each" [read C/perception.py:1342-1343]. A cached close look is reused if the part moved less than 8 mm [read :1344-1355]. |
| Look before a place | At the seat hover (5 to 6 cm): hold 3, wrist fixture keypoints (3 or more, mean error 3 px or less), used only if it moves the fixture by 5 mm and 2 deg or less, then a correction of at least 2 steps. Also for tray places. [read expert.py:932-934, 1014-1029; estimator.py:794-804, 842-858] | None in the plan. The fixture pose is fixed before planning. |
| Grasp check | After the lift: hold 3, gripper reading above 0.11 [read S policy/planner/world.py:280-282; expert.py:916-922] | 0 steps: observation 8 steps after each close command, compared with the twin [read C/agent.py:1224-1228, 1264-1270] |
| After a topple | No look and no wait for the part to stop rolling; the later pick look searches 10 cm; not found means failure and recovery [read expert.py:1119-1123, 1637-1639, 878-886]. Exception: an on-edge nut pushed flat: hold 14, then a wrist look from 19 cm [read :1922-1935, 1649-1676] | Twin checkpoint: hold 4, lift 10 cm, then no wrist re-survey if both side views show the scene as planned, else a full re-survey; then one close look of the moved part [read C/agent.py:1345-1362, 1365-1435] |
| Looking again | Only after a failure: open, lift, go HOME, hold 6, full three-camera estimate, plan the unmet goals. At most 2 per episode. [read expert.py:405-423; scripted_policy.py:29, 296-319] | Full re-survey after every plan that does not end the episode and after every divergence [read C/agent.py:1337-1338, 1362] |

Steps spent only looking, per episode
- Theirs [read, added up from the code]: one part about 10 (two looks of 3 + 2 or more), two parts about 20,
  plus 3 per grasp check. Their episode lengths, own claims: tray 146 to 158 steps and fixture
  425 / 853 / 709 on three seeds each at a241f24 (FV:52-57); fixture mean 470 after later speed work (commit
  2f65eb2, true poses); judged tray 104.30 (F:18), which is about 157 steps at full precision [inference].
- Ours: the code gives a number only for close looks (25 to 35). A look move is
  n = ceil(max joint change / (0.048 x vfrac)) steps, then any step above 0.52 m/s at the flange is split
  [read C/motion.py:15, 151-159; C/agent.py:67, 98-114]. Surveys and the fixture look move the tool 0.2 to 0.3 m,
  so 10 to 15 steps each [inference, not computed: no code was run]. One-part tray task: 2 look moves, about
  35 to 50 steps. Ordinary two-part fixture task ("the smaller bolt ... and the nut", bolt lying, nut flat):
  5 look moves, about 80 to 110 steps before the first grasp motion, 0 re-surveys [inference]. With an on-edge
  nut or a leaning bolt: one checkpoint and one more close look.
- Cross-check: tray, ours 171 to 198 steps (ST) and about 180 judged, theirs about 150 to 157: 20 to 45 steps for
  one survey plus one close look, part of which is distance the arm had to cover anyway.

## 2. Portable items DAVE does not have, ranked

Where the points are [inference from scores, no task contents]. Ours: tray 102, bolt + nut 86, hidden 83 / 95 /
65 / 82. Theirs at run #150 (F:18): 104.30, 85.15, 76.60 / 100.02 / 98.76 / 83.24 = 90.92. Ours minus theirs
in leaderboard points: tray -0.29, bolt + nut +0.11, hidden 1 +1.20, hidden 2 -0.94, hidden 3 -6.33, hidden 4
-0.23 (assumes both teams get the same task ids). So almost the whole gap is one hidden task where we lose a
repetition and are slow. One lost repetition on a hidden task is about 3.5 leaderboard points, on a public
task 2.3. Thirty steps saved are worth 0.7 task points on a 600-step episode and 2.3 on a 200-step one.
Reliability items therefore come first, speed second.

### 1. Keep the text order of goals
- What: their parser returns goals in the order the text does them. It rewrites "A after B", "before B, A",
  "A once B", "start with B" [read S policy/planner/instructions.py:178-183], reverses a multi-part pick only for
  "largest first / descending" [:174-175, 357, 368-369], and moves a washer forward only when a bolt goes through
  that washer [:477-488]. The planner never reorders, except bolt before nut on the public fixture task, keyed on
  task_id [read S policy/scripted_policy.py:115-121, 200-201].
- Their evidence: commit e800b5a (22:34): their own ordered test task (nut, then washer, then bolt through it)
  "parsed washer-first and scored 7.9 on 4/4 seeds even with true poses: an ordered task counts nothing placed
  out of turn"; their red-team instructions 61/64 to 64/64. Commit 50e2552: a "bolts into holes first" default
  was removed after a judged run lost a repetition (their words: "the riskiest of those changes"; not proven).
- DAVE today: (a) C/perception.py:1275-1277 sorts every washer-over-hole goal to the front, also in ordered
  instructions and with no bolt through it. (b) With no order word seen, B/experts.py:1045-1067 sorts goals
  holes, pockets, tray, stacks. (c) "Ordered" needs a word from a short list: C/normalise.py:150-151 and
  C/task_parse.py:28. The longer list at C/normalise.py:82-84 (afterward, lastly, later, subsequently, until,
  begin, start, finish, order, sequence, when, having) is only used to clear the flag (:128-131).
  (d) "all three bolts" is always done largest first (C/task_parse.py:314-319); "smallest first" is not read.
  (e) The twin is built with our own ordered flag and goal order (C/agent.py:681-703), so it cannot catch any of
  this. The engine has an ordered flag per task (B/experts.py:1062). [read]
- Expected gain [inference]: every instruction this hits loses the repetition. One such phrasing in a pool of
  four is one lost repetition, which is the pattern on our hidden task 3. Unknown whether that is the cause.
- Risk: low for (a), (c), (d). Medium for dropping (b): text order can be the physically worse order.
- Effort: small.

### 2. Score our parser on their blind paraphrases, fix what fails
- What: S datagen/paraphrases.json holds 183 instructions written without reading their parser, each with a
  scene and the intended goals; S datagen/test_paraphrases.py shows the comparison; their 49 task files
  (rt_*, hx_*, x_*) carry instruction pools. These are data files. Our parser can be scored on them without
  running their code.
- Their evidence: 168/183 before, 183/183 after (commit 02bc3c3, F:115); other suites 1920/1920 and 700/700
  (a59a795, 0788616).
- Constructs they handle that ours may not (read, not run): seat named before the part ("fill the smallest bore
  with its bolt", "use the tray for the bolt": instructions.py:218-244; ours looks for the seat after the part
  word: C/task_parse.py:188-236, C/normalise.py:216-235); reordering with more than two goals (ours reverses
  only when there are exactly 2: C/normalise.py:258-268, C/task_parse.py:241-244); lists ("the M16, M24 and M30
  bolts", "the smallest and the largest bolt": :163-169); parts that "stay put / stay behind / remain",
  including lists (:136-146, 247-252; ours: C/task_parse.py:43-49); "neither the X nor the Y" = medium
  (:263-265); a bare "finish with the shortest" and "the smaller one" (:267-277); a hole named in mm
  (:102-104); a trailing part takes the last seat named (:456-463); "medium" = the catalogue's middle size if it
  is on the table, else the median (:340-342; ours takes the median of what is seen, C/task_parse.py:324-326,
  so with M30 + M36 nuts it picks the M36).
- DAVE today: rules mode (C/task_parse.py:109), "93.9 % on 312 held-out paraphrases" (:105), goal view as the
  fallback when the text gives no goal (C/perception.py:701-702, 1193-1278). Their parser has no such fallback
  and never reads goal images (RR:9; LP:48).
- Expected gain [inference]: a 6 % miss rate over 16 hidden repetitions is about one repetition if wording
  varies per repetition. Zero if the hidden pools use none of these.
- Risk: low (test first). Effort: small, 1 to 2 h for a harness that maps their scene parts to our part names.

### 3. Rank "smaller / larger" by measured millimetres, not by label
- What: when two parts of a kind carry the same size label they break the tie by measured head-to-tip length
  [read S scripted_policy.py:66-80]; branch devin/1795903162-decoy-size (54122de, not merged) measures that
  length from the raw end points fused over 2 or more cameras [read that branch policy/scripted_policy.py:74-116].
  Relative words are ranks among the parts seen [read 4P scripted_policy.py:237-243].
- Their evidence: a82ade9: with both bolts read one size up, "'the smaller bolt' became a tie the planner could
  lose to the decoy". F:57: the rank rule kept 614 correct goals on real frames; same-label bolts stayed
  unresolved. F:157: "Measure bolt length independently of the detector's size label".
- DAVE today: C/task_parse.py:320-323 sorts by the catalogue size of the label only. On a tie the first
  candidate in map order wins, and the map is filled largest blob first (C/perception.py:746), so "smaller" takes
  the larger blob [read + inference]. The measured sides are already stored per part (C/perception.py:753) and
  used only in dedupe_seats (:601-605). The M24 / M30 bolt labels come from one cut at 48 mm between ranges
  42-47 and 49-59 mm (:481-483).
- Expected gain [inference]: removes one cause of our known failure "wrong part among sizes and decoys".
- Risk: low. Effort: tiny (sort key = label size, then measured mm; or measured mm first).

### 4. Never change a part's size from the grip width alone
- What: their grasp check is one threshold, reading above 0.11 after the lift [read S policy/planner/world.py:
  280-282; datagen/expert.py:916-922]; a washer that slipped is a reading under 0.15 [:908-909]. Width never
  sets a size.
- Their evidence: none measured; it is their design.
- DAVE today: divergence when the reading differs from the twin's by more than 0.06 at the grasp check
  (C/agent.py:1268-1270); a nut is then retyped one size up or down (:1278-1283, 934-977) and the gripper opens
  (:1345-1348). The real-arm switches do not turn this off (C/agent.py:146). The real gripper reads about 0.31 on
  an M30 nut where the twin says 0.36: that uses 0.05 of the 0.06 allowed [inference: a reading of 0.30 drops
  the nut, retypes it M24 and aims at the wrong pocket].
- Expected gain [inference]: sim: removes our known failure "re-typed after a grasp of unexpected width" if the
  retype also needs the close look's across-flats errors to agree (C/perception.py:1435-1457). Real arm: removes
  a likely fatal path on the public fixture task.
- Risk: low. Effort: small.

### 5. Let the side views veto "nut" for a tall narrow blob
- What: their kind, size and state are votes over all three views (weights wrist 2.0, right 1.0, left 0.8) and
  views are merged only within one kind [read S policy/perception/estimator.py:453-458, 498-501, 413-417].
- Their evidence: detection 99.23 % on 3,377 labelled parts, 0.01 false positives per scene (commit 7f1ee61);
  camera path 433/448 against 437/448 with true poses (F:25).
- DAVE today: from above, a standing M24 or M30 bolt shows a hexagon with exactly the nut's width across flats
  (36 / 46 mm), so the wrist view cannot tell them apart [inference from the kit sizes]. C/perception.py:
  1088-1119 already measures height and width of every bolt and nut in both side views (C/sidecam.py:393-456)
  but uses it only to mark bolts lying or standing (:1109-1116; C/agent.py:1099-1104).
- Idea: a "nut" taller than a nut can be (flat 31 mm at most, on edge 64 mm at most and as wide as tall) and
  narrow is a standing bolt; its height gives the size (60 / 85 / 119 mm, C/perception.py:467).
- Expected gain [inference]: removes our known failure "standing bolt read as a nut".
- Risk: low in sim; side views are off on the real arm. Effort: small.

### 6. No wrist re-survey unless the side views show an unexpected change
- What: they look again only after a failure [read S scripted_policy.py:296-319]. A clean pick and place, or a
  topple, is followed by the next goal with no look [read S datagen/expert.py:1119-1130, 1637-1639].
- Their evidence: 65880c5 (no separate look after topples): fixture 487 to 477 steps, two_bolts 15/16 to 16/16,
  all_bolts 15/16 to 16/16. e63b072: a wrist look in place of a trip HOME "saves ~260 steps per multi-topple
  episode". Three bolts into holes: 832 steps, 16/16 with true poses (2f65eb2).
- DAVE today: full re-survey after every plan that does not end the episode and after every divergence
  (C/agent.py:1337-1338, 1362). The side-view skip exists only after a twin checkpoint (:1352-1361). When the
  twin cannot plan all goals at once we run one goal per plan (:692, 718-726), so every goal pays a survey.
  Survey 2 runs whenever a size or position word is used, although the side probe covers the same zone
  (C/perception.py:765-773, 786; C/sidecam.py:484). ST: s_three_bolts 5/8 at 1,132 steps, s_all_tray4 2/8 at
  694 to 996, hd_wbn_three 2/8 at 837 to 926: multi-part tasks run out of the 1,200 steps.
- Idea: use the same side-view test (C/sidecam.py:336-391) after a clean one-goal plan (count that goal placed,
  keep the map) and after a grasp that closed on air (go straight to that part's close look). Run survey 2 only
  when the side views report a part in the blind zone that survey 1 did not map.
- Expected gain [inference]: 15 to 40 steps per skipped survey; finishes on 3 and 4 part tasks that time out now.
- Risk: medium to low (the gate is already trusted after checkpoints). Effort: small to medium.

### 7. After a failure with a part in the hand over the fixture, carry it back before opening
- What: if the gripper is closed and the tool is within 3 cm of the fixture footprint: lift to 25 cm, go over
  the spot the part was picked from, lower to about 3 cm above the table, then open. On an IK failure, open in
  place as before. [read S datagen/expert.py:405-446, commit 2ca317a]
- Their evidence: "the bolt landed on the fixture top (or behind it, hidden from both side cameras and outside
  the wrist view at HOME), and the re-plan misread or lost it". After: fixture 12/12, bolt_hole_nut_tray 12/12,
  all_bolts 11/12 (true poses, wide seeds).
- DAVE today: on divergence: resync, open where the arm is, lift 10 cm, re-survey (C/agent.py:1340-1350). A part
  dropped on the block is only handled as "on the fixture, off any seat" (C/perception.py:909-935).
- Expected gain [inference]: turns some mid-carry divergences into a retry. To size it, count our "diverged at
  plan step" lines with the gripper at 0.12 or more inside guard windows.
- Risk: more motion right after a contact; keep their fallback. Effort: small to medium (pick spot = tool pose
  at the last "close" phase of the plan).

### 8. The +y side of the table
- What: their step-0 view is weak in two corners, so branch 4P adds two wrist poses there (4P scripted_policy.py:
  30). Grasps that would push the wrist out of the safety box are tilted 20 or 35 deg outward or inward, and
  both half-turn twins are tried [read S datagen/expert.py:838-849, 1056-1063].
- Their evidence: LP:36: blind corner found in 1 to 6 of 16; an M36 nut read as M30 in 40/48 near y = +0.40.
  F:54: the survey recovered 14 of 608 finishes. SB:46: on the real cell 74 of 90 demo targets lie at y > 0
  (median +0.09 m; tray demos +0.13 m).
- DAVE today: survey 1 covers y up to 0.20 at 99 % (C/views.py:36-37); anything beyond y = 0.32 is dropped as a
  phantom (C/perception.py:761; C/plausible.py:22); close looks near the base need alternative views
  (C/perception.py:1369-1383); the side cameras that cover that side are off on the real arm (C/agent.py:146).
  ST: s_wash_ypos_tray 0/8 with score 0.0, s_loc_ypos_far 4 to 6 of 8, s_loc_ypos_near 6/8.
- Expected gain [inference]: our own suite loses 12 to 14 of 24 repetitions on these three tasks, and the real
  cell puts most parts on that side.
- Risk and effort: unknown until the 0/8 is traced (detection window, close-look reach, or grasp reach).

### 9. Looks on the way instead of detours
- What: all their looks are at poses the grasp or the place needs anyway (section 1). A look moves the grasp by
  at most 3 cm and 20 deg, or the seat by at most 5 mm and 2 deg.
- Their evidence: camera 433/448 against true poses 437/448, scores 87.6 against 88.3 (F:25). Limits: M30 hole
  position quality 0.74 with true poses, 0.49 with cameras (F:55). In their forced real mode (no wrist looks
  at all, fixture known) 279/280 and 92.19 (LP:49): so their accuracy is mostly the step-0 network (0.4 mm
  fixture, 0.8 mm parts, author's own numbers, F:46).
- DAVE today: dedicated looks (section 1). Dropping the part looks costs 5.4 points and the fixture look 1.0
  (our own measurement), so they have to be replaced, not removed.
- Options, cheapest first: (a) look at part k just before its own pick, not all parts up front
  (C/agent.py:1091-1119); needs item 6 so the next goal does not pay a survey. (b) Take the part look at the
  pre-grasp pose in grasp orientation; our render-and-compare fit accepts any calibrated wrist view
  (C/r2c.py:1-18). (c) A look inside the plan: the in-hand check-point code (C/twin.py:216-233;
  C/agent.py:356-452, 1229-1248; off by default) compares the real wrist image with the twin's render at the
  same plan step and shifts the rest of the plan. Placed at the end of the "approach" phase
  (B/experts.py:153-165) it is their hover look.
- Expected gain [inference]: (a) 20 to 45 steps per extra goal; (b), (c) 15 to 30 steps per part.
- Risk: medium to high (precision; (a) gives up the all-goals twin check). Effort: medium to high. Gate on 48x8.

### 10. No survey for bolt_to_tray, then for other one-part instructions
- What: they move at step 0 from the HOME estimate. Branch 4P moves to look only when the step-0 scene cannot
  bind every named part [read 4P scripted_policy.py:221-235].
- Their evidence: tray 146 to 158 steps (FV:52-54), judged 104.30 (F:18).
- DAVE today: always a survey move (C/perception.py:703). The parts of a HOME start exist: fixture fit from a
  wrist image taken at HOME (used on goal images, C/perception.py:523-557), side cameras calibrated on that
  fixture (C/sidecam.py:64-99), parts triangulated from both side views (:107-187). Public task ids are given
  and bolt_to_tray has one target part.
- Idea: for task_id bolt_to_tray first (then any instruction with one part and no size or position word): if the
  HOME fixture fit and both side calibrations pass and exactly one two-view target part is seen, go straight to
  its close look. Otherwise survey as now.
- Expected gain [inference]: 10 to 25 steps of about 180: +1 to +2 points on tray, the same on any hidden
  one-part task.
- Risk: medium (new start path, with today's path as fallback). Effort: medium.

## 3. Real-arm checklist

1. Grasp reading. Ours compares with the twin inside +-0.06 and then retypes and opens (item 4); theirs asks
   only "above 0.11" [read S world.py:280-282]. On the real arm use a one-sided check and switch the width
   retype off. [read C/agent.py:1268-1283; inference]
2. Public fixture task by task_id. They pin sizes there: the nut is the M30, the smaller-reading bolt the M16,
   the larger the M24 [read S scripted_policy.py:73-87]. On real frames their network read M30 nuts as M36 in
   15/19 and M24 bolts as M30 in 8/8 (SB:13-21); goals pointed at the wrong seat on 21/38 real starts before
   the rule (RR:39); with it and newer weights the M30 pocket was chosen in 22/23 (F:56). Our sizes are metric,
   so that bias may not apply, but the same pin is free insurance: on that task id never retype the nut and
   never take a seat other than bore_m16 and hex_m30 [inference].
3. Goal photo. Our goal-view code fits the fixture silhouette and counts any part-class pixel in a seat, with
   no real-arm branch (C/perception.py:523-557), while the survey uses the nominal fixture on the real arm
   because the fit reads about 20 mm near there (:719-724), and the real-arm blob filter (:163-185) is not
   applied to the goal view. The result can switch seats or add goals (:1216-1262). Check it on the end frames
   of the organisers' real episodes, as they did for their replay (RR:9), or keep the text seats on the real
   arm. [read + inference]
4. +y coverage with the side cameras off (item 8). Real demo targets: 74/90 at y > 0 (SB:46).
5. Real or simulator. Ours: one signal, gripper reading 0.5 to 0.90 at step 0 (C/agent.py:173-184;
   C/robot.py:59-61); the only correction is real to simulator when the fixture fit lands more than 6 cm from
   nominal (C/perception.py:709-718). Theirs: image classifier above 0.99 in 2 or more cameras, wrist counted
   only at HOME, decided once per episode, logged [read S estimator.py:536-567, 719-732]; 90/90 real starts,
   lowest score 0.9918 (RR:19-24); 0 of 16,671 simulator HOME triplets (commit a241f24). A cheap second signal
   from their table: side-camera contrast (luma p95 minus p05) real 176 to 212 against simulator 68 to 151, and
   Laplacian variance real 1152 to 2001 against 367 to 1034 (RC:141-153). Use it as a logged cross-check, not
   as the switch [inference: judged lighting varies more than the public range].
6. Start pose. 13 of 90 real recordings start more than 0.05 rad from HOME, up to 0.58 rad (RC:21). Both
   stacks assume the commanded target starts at HOME [read C/motion.py:75-77, C/agent.py:172; S world.py:
   190-193]. Ask how the real runner starts; log the step-0 joint error.
7. Speed margin. They plan at 0.48 m/s, retimed transits at 0.445, with a last guard at 0.45 on every delta
   that also keeps J1, J3 and the box with margins [read S datagen/expert.py:72-73; S policy/safety.py:47-48,
   91-116; S scripted_policy.py:324-330]. Ours caps at 0.52 and the speed search accepts plans with predicted
   peaks under 0.53 (C/agent.py:67, 871-875, 922-927; C/twin.py:530). Lower the cap and switch the speed search
   off on the real arm [inference].
8. Force (150 N is a real stop). Their three contact causes and fixes: gripper couplers on the tray rim when
   the fingers open across the tray, fixed by fingers along the long side (S expert.py:1207-1221, commit
   05cdeec); wrist camera or mount on the block when a standing bolt goes into the tray, fixed by a 15 mm
   clearance check over gripper, tool0 and wrist 3 (expert.py:244-260, 974-980; commit 02a406f: 382 to 444 N
   down to 107 N at most); a follower pad on the block while carrying a washer to the tray (expert.py:643-732;
   commit e3b6412: 70 force stops in 176 down to 0 under real-arm physics). Ours: gentle re-plan when the twin
   peak is above 135 N (C/agent.py:595, 650-673); ST shows 5 force stops in 384 with stops enforced. Check
   which tasks.
9. Never fit the fixture on real frames. Both teams agree: their yaw fit moved a static fixture by up to 11 deg
   (F:59), ours by 29 deg in 1 of 90 (C/perception.py:711-713). Our survey and fixture look obey this
   (:719-724, 1323-1324); the goal view does not (point 3).
10. Colour. Real fixture saturation medians are 69 (wrist), 130 (left), 112 (right) against 160 to 180 in the
    simulator; a mask with S >= 90 kept 3.6 % of the wrist fixture pixels on a pale frame (RC:118, 175). Our
    cyan mask uses S >= 90 (C/perception.py:27-29) and feeds the segmenter choice (:659-677): confirm which
    segmenter that picks on real frames and that it is the better one.
11. Phantom parts. 22 of their 27 extra detections on real starts came from the left camera only (RR:38). Their
    filter (one-camera detections dropped under confidence 0.5 or within 8 cm of a two-camera part of the same
    kind, S estimator.py:705-709) cut extras from 27 to 11 and wrong picks from 4 to 1, but lost 3 more true
    targets (FV:18-23). We already keep side cameras off there (C/agent.py:146). Their worst case: "the bolt"
    with two candidates took the phantom and the plan dead-ended (RR:54). Ours picks by blob confidence
    (C/task_parse.py:335): same exposure to a large false blob.
12. Wording. The real demo tray sentence names no part kind ("Move the object ..."); their parser found no goal
    in 47/47 (RR:52). Ours has no singular "object" either (C/task_parse.py:16-19) and relies on the goal view
    (C/perception.py:701-702, 1263-1269), which on the real arm depends on point 3. Low risk: the published
    pools name the part.

## 4. Things they tried and dropped

- Bolts-into-holes-first reordering (26c070a): removed (50e2552), kept only for the public fixture task where
  either order counts (11f1a75; F:99: bolt first quality 0.835 and 83.48, nut first 0.662 and 80.94).
- Separate wrist look from 19 cm after each topple (e63b072): replaced by the pick's own look with a 10 cm
  search (65880c5). Waiting for a dropped part to stop rolling: removed in the policy (2f65eb2).
- Push-over of standing bolts (ec48e3c, about 120 steps in place of 290): off by default (e52e9a6), because it
  relies on a wrist look at a part still moving. Push-over of on-edge nuts stayed (0e02c27).
- Just-in-time topple: rejected, tray unchanged, fixture 84.43 to 84.28 (F:104).
- Washer "seated" tolerance at re-plan: 3 mm re-picked good washers, 6 mm missed real misses, now 4 mm because
  their perception reads washer offsets at 0.77 of true (6a65d19; S scripted_policy.py:224-228).
- Real mode: side-camera self-calibration and image rescale: off; it did not fix sizes, and an independent
  check measured scale 1.025 / 1.028, not their 1.108 / 0.963 (a241f24; SB:3, 42, 83). Fixture yaw fit on real
  frames: rejected (F:59). Wrist looks on the real cell: off, their wrist camera model is about 5 cm off there
  (S estimator.py:531-535; RC:40).
- Four-part wrist survey (PR #17, branch 4P): not merged; 14/608 finishes recovered, a review found it could
  relabel a correct M16 and drop its goal (F:54); later commits guard that (43f6840, 0cf5905, edf4d16,
  1290a7b). Their four-seat ordered test stays 0/16 (F:118).
- Side branches with no numbers: local re-plan before going HOME (8e7d7fd: after the first failure lift, hold
  6, estimate from there, accept only if the goal list is unchanged and each goal part type is seen exactly
  once); lift as soon as the gripper reading is stable (ba180e8); grasp yaw chosen for finger clearance from
  neighbours (57adb47, d9efe6a); skip the unused 3-step holds in real mode (9fe63f9).
- Krishnan's older camera stack on origin/perception (colour-mask fixture fit, pocket turn search, washer
  re-grasp and seat checks after placing, policy/controller.py:554-754): 76.24 on public practice (F:22), not
  submitted after the scripted line reached 89.10 (F:19).
- Learned policies (SmolVLA, pi0.5, FLUX action): stopped for the deadline; SmolVLA finished 0/6 (F: Training
  and data section).

## 5. Open questions

1. Which commit and weights scored 91.87? Not in the repository. Run #150 (a82ade9 + rc-scripted@976dad6) was
   90.92 (F:18). If the 91.87 build predates e800b5a (22:34), it still sorted washers first.
2. Do the hidden pools hold ordered instructions? Unknown and not to be looked up. The engine supports an
   ordered flag (B/experts.py:1062); act as if yes (item 1).
3. Our hidden task 3: which failure loses the repetition, and why the finished ones are slow? Their finished
   repetitions on that task id take about 230 steps at full precision; ours, if one repetition is lost and the
   other three are at full precision, about 690 (fewer if precision is lower) [inference from scores].
   Our judged logs decide between items 1 to 7.
4. Our s_wash_ypos_tray 0/8 with score 0.0 (ST): detection, reach, or a crash?
5. Act-time budget: their ledger notes "90 s cumulative action time versus a documented 60 s limit" (F:149).
   We allow ourselves 50 s of compute (C/agent.py:116-118). Worth confirming the 90 s.
6. Noise floor for gating: their paired four-repetition task means vary with a standard deviation of 2.2 to
   3.4 points when code changes re-roll bolt placement (F:150); proxy gains did not predict their judged
   results (F:34).
7. Real runner: start pose and how the commanded target is seeded (checklist point 6).

## Appendix: questions 2 to 6 in short

Sizes and decoys: what each commit fixed, by their account [read]

| Commit | Where | Rule | Failure fixed |
|---|---|---|---|
| 4138b2f | superseded by a82ade9 | public fixture task: sizes the task never uses are mapped (nut M36 to M30, bolt M30 to M24) | real replay: M30 nuts read as M36 in 17/26, nut would go to the M36 pocket |
| a82ade9 | S scripted_policy.py:73-87 | same task, by rank: smaller-reading bolt = M16, larger = M24 (head-to-tip length breaks ties), nuts reading M24 or M36 = M30 | both bolts read one size up, "the smaller bolt" became a tie the decoy could win. Never fires in sim |
| 54122de | branch decoy-size, scripted_policy.py:74-116 | same label on both bolts: length from raw end points fused over 2 or more cameras, within 8 mm of the M16 or M24 length; a lone "M24" of M16 length becomes M16 | exported head and tip use the label's own length, so they cannot break a tie (F:57). Not merged |
| 9dc0164 | S scripted_policy.py:90-112, 186-198 | three bolts for three holes, two with the same label: relabel the duplicate with the best odds for the missing size, keep only if every bolt still has its own hole | no message; test case: middle bolt read M16 at 0.55 against M24 at 0.38 |
| 7f1ee61 | S estimator.py:437-451 | drop a bolt whose centre lies within 25 mm of a more confident bolt's head-to-tip line | raised tip of a leaning M30 seen as a second M16, two M16 goals, timeout |
| 0cf5905 | 4P scripted_policy.py:274-297 | a goal that fell back to a clutter-size part is replaced when the wrist survey finds the requested size | requested nut missed at step 0, parser had fallen back to a small clutter nut |
| edf4d16 | 4P :313-331 | a wrist nut within 5 cm of a side-view nut may change its size if that size is requested, the old one is not, no other part has it and the wrist class score is higher | side cameras read M36 as M30 near y = +0.40 (LP:36) |
| 1290a7b | 4P :237-243, 282-286, 318-320 | smaller, larger, medium resolved against the sizes seen, not the catalogue | with M30 + M36 nuts, "smaller" meant M24 by catalogue, so the M30 was not counted as requested |
| a241f24 | S estimator.py:705-709 | real mode only: one-camera detection dropped under confidence 0.5 or within 8 cm of a same-kind two-camera part | real replay: 24 to 36 of 89 starts had an extra detection, mostly left camera only; one beat the real bolt |

Goals: instruction parser only. Goal images are never read (RR:9, LP:48; no "goal" key is used in S policy/).
Clutter sizes are never the subject of an instruction (S instructions.py:20-21, 307-312). An unqualified part
with several candidates takes one without a goal yet, then the largest (:348-350).

Verification and recovery [read]
- No seat check after placing. Only at a re-plan, from the HOME estimate: bolt within 5 mm and upright; nut
  within 5 mm, flat; washer within 4 mm; tray: inside the rectangle; washer on a bolt: within 8 mm
  (S scripted_policy.py:209-234).
- Re-plan triggers: planner failure (IK, missed grasp, lost part) or "plan finished but the episode goes on"
  (:309-316). At most 2, then zero actions to the end (:29, 317-319). If the re-plan finds no unmet goal it
  stops for good (:304-306). We keep looking; that is better.
- Missed grasp: reading 0.11 or less after the lift, then recovery. Washers get one retry in place: reopen,
  back up, look again, clamp 1.5 mm further out and 1 mm lower (S expert.py:866-873, 908-909, 1341-1342).
- Step cap: only the bolt head press is skipped after step 850 (S expert.py:1500-1501). No cap per goal.
- Memory across episodes: none (state reset in _start, S scripted_policy.py:158-168). We have more.

Thinking budget: under 7 s of the 90 s per episode (TB:18), mean 0.4 s per call (LP:39). No search, nothing in
parallel: one IK-based plan, corrected online. Ours uses up to 50 s for twin plans, robustness replays and the
speed search (C/agent.py:116-118, 695, 827-868, 884-932). Nothing to take here.

Real mode [read S estimator.py:530-567, 654-715, 825-858]: fixture at its nominal pose; side cameras re-solved
against it (6 degrees of freedom with priors of 3 cm and 3 deg); parts from left and right only; wrist looks
off; ghost filter on. Their replay of 90 real starts: real mode chosen 90/90; target missed 9/90; size against
the seat used in the demo wrong in 23/36; extra detections on 24/90; goal at the wrong seat on 21/38 (RR:19-39).
After the ghost filter: misses 12, extras 11, wrong picks 1 (FV:18-23).
