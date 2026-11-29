# kestrel-loop, submissions 7 to 10: what they added, what DAVE can use

Read only. Nothing from the rival repository was run, imported or installed. Source: KES at 9b0c35f.
`T` = `ghost/fastener_teacher.py`. Line numbers are at HEAD 9b0c35f unless a commit is named.
Tags: [read] = seen in a file, diff or commit message. [inference] = my conclusion, not checked by running.
Every number taken from the rival is their own claim.

## 0. Short version

Good news: three of their ideas fit our weak points and are small to medium work.

1. They do not lay a leaning bolt down. The side grip goes straight to the hole; the lay-down is only the fallback
   (T:1668-1685, T:97-98). Our lead ported the grip and the lay-down, not this. Worth about 100 to 150 steps per
   leaning bolt [inference].
2. They never idle. Parked and still being stepped 10 steps later means a goal is unmet, so they look at every seat
   and, if all look full, re-place one (T:3082-3153). We look again and wait 160 steps (agent.py:1072-1089).
3. They do not re-survey after a push or a lay-down. They look once at the predicted landing spot (T:1445-1472) or
   trust the release pose (perception/__init__.py:390-428).

Limits:
- The repository holds no per-task scores or step counts. Evidence is only what code comments say.
- `notes/TEACHER_CORRECTIONS.md` and `notes/SKILLS_PROGRESS.md` are cited (T:281, README.md:36) but not in the repo.
- The checkout has 14 commits, not 30. Tags exist only for sub2, sub3, sub4, sub6, sub9, sub10. So 7, 7b, 8 and 9.5
  were probably never judged on their own [inference]: the board cannot tell their features apart.
- Their motion is not faster than ours. Their parameters did not change from sub 6 to sub 10 [read].
- No text aimed at other teams' agents was found (searched for instruction-like phrases).

## 1. Per-submission feature table

| Sub | Feature | What it does | Pointer | Their evidence |
|---|---|---|---|---|
| 7 f297932 | Ladder | Never park while goals are unmet and more than 90 steps remain. After a round without progress (or 7 rounds): full re-detection (at most every 60 steps, else wait 20), clear every "not now" mark on unmet parts (suspect spot, missed spots, push history, lay-down give-up). Every second rung: swap head and shank grasp, swap leaning-bolt strategy (side grip or push over), re-measure a part that touch had ruled out. | T:282-286, 2880-2915, 2969-2972 | none measured |
| 7 | Ladder, ordered tasks and end of episode | Under 320 steps left with an earlier goal unmet: do the later goals for partial credit. A part still held 15 steps before the end is let go. | T:2869-2878, 2455-2459, 2944-2947; T:201, 425-431 | none measured |
| 7 | Hold check | In carry phases, every step: reading more than 0.03 below the reading taken after the lift, and the grasp test fails: stop, open, re-look, next attempt. | T:287-288, 446-447, 2703, 2779-2792, 2708-2714 | none measured |
| 7 | Verify seat | After an insertion that stalled at least once, the hand's estimate is not enough. Cameras must see the part in the seat. Otherwise full re-detection, look again; a fresh estimate that shows the part resting on a surface re-opens the goal and undoes the seat offset the search taught. If the next grasp there closes on nothing, the look was a misread and the goal is closed again. | T:299-300, 2836-2867, 2820-2834, 2719-2720, 2533-2541 | one case: a seated M16 re-associated to a detection 13 cm away (T:2534-2535) |
| 7 | Insert search | Rim or lead-in stall: lift 3 mm, try offsets. Bore: 1.2 mm (3 directions), rings at 4.5 and 8.5 mm (6 each). Pocket: 2 and 4 mm, then 7 mm (6) and 10 mm (12), then yaw 12 and 24 degrees; the search resumes where it stopped at that seat. A drop-in at an offset over 3 mm shifts every later seat (limit 14 mm). | T:289-294, 1725-1738, 1771-1774, 2036-2049, 2061-2073, 2085-2089, 2806-2818 | design numbers only: bore chamfer 8 mm, pocket lead-in 4 mm |
| 7 | Ordered retry (#115) | Ordered task, blocking goal ruled out by touch or a suspect estimate: clear those verdicts, retry next round; on that retry a touch reject with no other candidate keeps the part. | T:172-174, 546-570, 2664, 2962-2963 | none measured |
| 7 | Soft hold min | Small parts closed softly: held if the gap is 0.05 mm over the soft target (was 0.15). | T:126-128, 1045-1047 | empty reads +0.00 mm exactly; a smaller part under a bigger label +0.10 mm |
| 7 | Also added, off | Press on the bolt head after release; staged release for light parts; search along the approach line. | T:297-298, 1807-1826; T:295-296, 1505-1514; T:292-293, 1729-1734 | none |
| 7 | Palm pose from joints | Palm pose is FK of joint_pos, because the real runner's ee_pos uses another palm frame. | runtime_view.py:124-142 | agrees to 1e-15 m in sim |
| 7b 0f93dde | Push-prediction refutation (#132) | After pushing a nut flat they aim at the predicted landing spot while the estimate stays at the old spot. A miss there refutes the prediction: aim at the camera estimate. | T:245-246, 1100-1103, 2542-2551 | bolt-and-nut seed 7000: aim 44 mm off, 7 times |
| 7b | Phantom bolt reach (#111) | A bolt released in its bore and later "seen" further than its length + 2 cm from the seat is a phantom: placement trusted. | T:88-89, 2281-2291 | verify look put a seated M16 13 cm away at confidence 0.88 |
| 7b | Touch on-edge (#128) | A touch reject explained by the wanted nut held on edge: put down, push over along the pad axis, re-grasp. Off again in sub 8. | T:129-135, 572-594, 606-615, 2607-2626 | readings in the comment at T:129-132 |
| 7b | Also added, off | Keep a lone bolt read on its other hold; full rescan from the start pose after two misses; skip ahead on ordered tasks after stuck rounds. | T:136-140; T:247-249, 2394-2405; T:250-252, 2407-2418 | none |
| 8 e10cb3c | Probe gate (#141) | After the bore probe: no wall found, or bore centre more than 5 mm from the camera's: the bolt is not in the bore. Lift 6 cm, lay down, re-grasp. | T:234-237, 1782-1796 | 64+16 bolt-and-nut reps: every seated bolt probed 2.8 mm or less; the two beside the bore: no wall, 11.2 mm |
| 8 | Teacher restart (#141) | An exception that ends the skill generator: build a new controller from the current state, up to 12 times per episode. | policy/teacher.py:41-45, 307-313 | none measured |
| 8 | Public trace (#141) | Mechanism only: for the two public task ids, compact stdout lines: one scene line (instruction, goals, fixture pose and confidence, camera poses after self-calibration, part list), one roll-up line per 100 steps (phase changes, skill events), every exception with file and line, one end line. At most about 16 lines and 4 KiB per repetition; faulthandler on. Purpose stated: see a shifted camera and skill errors on judged public runs. | policy/teacher.py:46-50, 73-157, 160-165, 314-318; perception/__init__.py:692-696 | none |
| 8 | Soft "then" | "A, then B" is a weak order: goals still go in order, but a stuck goal no longer blocks the next. Strong cues (first, before, must, once ...) keep the hard order. | T:239-242, 2748-2755, 2948-2950; planner.py:509-538 | their claim: the public bolt-and-nut task says "then" and is unordered |
| 8 | Watchdog (#46) | See section 1a. Also drops part estimates more than 15 mm under the table. | T:301-314, 2978-2979, 2983-3153, 3156-3190 | none measured |
| 8 | Touch v2 | See section 1c. | T:141-156, 536-541, 2627-2654, 2659-2663 | readings at T:141-151 |
| 8 | Live servo pocket (#127) | After the pocket probe: shift the command until the live wrist is within 0.15 mm of the probed centre, at most 8 steps. Off for bores. | T:217-226, 2097, 2185-2205 | servo holds the live wrist about 0.6 mm off the command at rest: part let go 0.6 to 0.9 mm off |
| 8 | Also added, off | Stale look after a push; trust a probed part whatever a later look says. | T:210-212, 1400-1409; T:213-216, 2272-2278 | 4 of 11 and 6 of 11 failures in 48 camera reps of bolt-and-nut |
| 9 781d1ff | Part-state head (#145) | Small crop network on detector boxes, per view: bolt head and tip points, part centre, nut axis, pose class, kit size. Fused across views (class: weighted vote, minimum 0.7; points: ray triangulation, 6 mm cut; axis used only if head-to-tip is within 20% of the kit length). Drops a "bolt" lying on a stronger bolt's axis. Size re-label by the head is off. Classical reading kept for seated bolts and for "leaning" away from the lean face. | perception/vlm_local/classical/statehead.py; detector.py:995-1244, 1444-1476, 1533-1534, 1707-1711; perception/__init__.py:583-596 | none in the repo (weights are outside it) |
| 9 | On-edge abort (#146) | A nut read flat at step 0 and on edge at the hover look: abort the grasp, push it over first (once per part). | T:157-164, 957-961, 983-989, 2519-2526 | before the fix: on-edge goal nuts about 45% of points lost, 10 of 39 succeed |
| 9 | Also added, off | Tray goal: carry an on-edge nut as it is. | T:165-168, 1602-1614, 2610-2617 | their estimate: put down, push, re-grasp costs about 150 steps |
| 9.5 09667a9 | On-edge reacquire (#135) | After a nut push: wrist look at the predicted landing spot (pivot + (thickness + across flats) / 2 along the push), then 3 cm further. Perception is told where to expect it. Not found twice: skip the goal this round. | T:104-107, 1442-1472, 2420-2428; perception/__init__.py:165-173, 781-790 | none measured |
| 9.5 | Servo guard (#137) | Models the engine's servo setpoint filter and keeps the flange speed the servo will drive under a cap while nothing is held. See section 1d. | fastener_safety.py:155-179, 235-240, 263-280; T:266-272, 422-423, 437-439 | three protective stops in their evals at 0.60 to 0.61 m/s; the model read 0.81 to 1.14 one step before |
| 10 9b0c35f | Leaning-bolt top-down grasp (#154) | If IK cannot reach the side-grip pose or its hover (safety box included): grip the shank from straight above, pads either side of the lean plane, at the shank point furthest from the block. A touch reading within 3 mm of the shank diameter is accepted. | T:232-233, 1299-1330, 1333-1339, 2595-2601 | public bolt-and-nut seed 7002: 412 steps of approach, the close 12 mm short |
| 10 | Goal step cap (#154) | A goal whose first two attempts took over 450 steps returns once so other goals run. Tasks with more than one goal only. | T:230-231, 2445-2454 | none measured |

## 1a. Failure detection and recovery (question 2)

Theirs:
- Part in the gripper. After the close: reading at least 0.02 above the empty reading (0.073 in sim) and under an upper
  bound (T:1038-1071, T:54). Again after the lift (T:2698-2702). In the carry every step (hold check above). They call
  the policy once per step, so every check sees fresh joints and gripper (policy/teacher.py:222-322) [read].
- Seat filled. After each placement: hold 6, lift 5 cm, wrist look from 22 cm above the seat, hold 6 (T:2715-2718,
  2253-2262). Placed if the hand released at the seat and a newer look sees a part of that shape and size within 8 mm
  of the seat, or the contrary estimate is further than a dropped part can go (T:2264-2318). Then verify seat.
- Goal going nowhere. Two misses within 1 cm: re-look; same spot again: part marked suspect, other goals first
  (T:2558-2580). Six attempts per goal (T:81). Lay-down cap 2 (T:183, 1889-1892). Step cap 450. Seven rounds, then the
  ladder. Then the watchdog.
- Watchdog (T:3082-3153). The engine ends a repetition 6 steps after all goals are met (T:301), so being stepped 10
  steps after parking proves a goal is unmet. Up to 6 passes while 150 or more steps remain: look at every goal seat;
  own placements no longer trusted; re-open goals the fresh look does not confirm. If all look seated: re-place one,
  tightest tolerance first (washer over bore, washer on bolt, pocket, hole, tray; T:3041-3049), a different one each
  pass. Each goal on a 450-step budget (T:3006-3028). Bolts swap head and shank grasp each pass. A part whose grasps
  missed gets looks from viewpoints 3 cm off (T:3058-3080).
- Errors and compute. A skill error skips to the next goal (T:2932-2942). Restart as above. After 35 s of own compute
  perception is skipped, after 50 s it holds (policy/teacher.py:36-40, 273-280).

Ours [read]:
- Grasp check 8 steps after each close: reading against the twin's prediction, tolerance 0.06; joints 0.08 rad, 0.025
  in contact windows (agent.py:1224-1228, 1268-1270). Between checks the same test per chunk (16 steps, 4 in contact
  windows) with tolerance 0.10 (agent.py:1249-1251, 1268).
- On divergence: resync, open, lift 10 cm, full re-survey, re-plan (agent.py:1340-1363). Two fails: goal goes last;
  three: skipped this round (agent.py:1051-1056). Same divergence twice: re-measure the bolt in the other pose
  (agent.py:1289-1299).
- Seat filled: a plan that ran to its end counts its goals placed, unless it covered every goal and the episode still
  runs (agent.py:1319-1335). Then always a re-survey (agent.py:1362).
- Nothing left to do: look again once, then hold 160 steps (32 with the fixer) and re-survey, repeat
  (agent.py:1072-1089). The policy holds to the end after 14 attempts (40 with the fixer), after 3 script errors, or
  when 45 s of compute are used (agent.py:1038-1041, 224-239, 116-118).
- fixer.py: active rungs are look, side, gvtrust, reparse (fixer.py:72). All change perception or goal resolution.

What ours lacks:
1. An action when every seat looks full but the episode continues. We look and wait.
2. A rung that changes how a part is grasped or placed.
3. A step budget. Nothing in agent.py knows how many steps remain.
4. An absolute empty-hand test. From their tables (ghost/calib.json reading and gap arrays; T:47-53) a full close
   reads: empty 0.073; shank M16 0.146, M24 0.215, M30 0.255; nut M24 0.288, M30 0.358, M36 0.421; washer M12 0.154,
   M16 0.213, M20 0.266, M33 0.446 [inference: I converted their gaps with their table]. Our own note agrees for nuts
   (agent.py:936). With our tolerances [inference]:
   - an M16 air close is caught by the 0.06 grasp check with only 0.013 to spare (0.146 against 0.073);
   - our three "closed on air" rules need 0.08 (agent.py:1275, 1284, 1300): they never fire for an M16;
   - an M16 or M12-washer slip during the carry (tolerance 0.10) is not seen;
   - M24 against M30 shank (0.040 apart) and M16 against M20 washer (0.053) pass the grasp check as if correct.

## 1b. Precision (question 3)

Theirs, bolt into hole (T:1637-1808) [read]:
1. Grasp: lying M16 by the hex head, pad edge 1 mm above the bearing face; lying M24 by the head; M30 by the shank at
   45% of the length from the bearing face (T:82-86, 1199-1210, 2504-2509).
2. Pre pose with the tip 30 mm above the top face; servo the held tip over the hole from the live wrist pose, up to 30
   steps, to 0.4 mm (T:1661, 1712, 1897-1919).
3. Descend at 0.06 m/s. Stall = live wrist more than 2 mm behind the command for 10 steps. Sideways give of the wrist
   is followed (gain 0.5, up to 6 mm) (T:1857-1887).
4. Insert search on a stall (table above). List used up: lay the bolt down, re-grasp (T:1761-1765).
5. Bore probe (older than sub 7): slide the held bolt both ways along x and y at 0.02 m/s until the live wrist stops;
   midpoint = bore centre; move there; later seats shifted by the offset (T:1775-1798, 2112-2186, 2207-2218).
6. Probe gate.
7. Release height: bearing face 1 mm above rest, or as low as the pads allow with 4 mm over the block
   (T:1714-1718). M16 head grasp: let go about 5 mm above rest instead of about 35 mm (T:1207-1210).
8. Release: open to the shank or to the head corners + 2 mm, plus 12 mm; wait 4 steps; back off 6 cm along the
   approach, or straight up if that would leave the safety box (T:1801-1806, 1502-1530).
No press (flag off). No wiggle for bolts.

Theirs, nut into pocket (T:2002-2100): grasp high on the nut; two extra squeezes with the wrist turned 60 degrees
(T:991-1017, 108-110); servo over the pocket; descend with compliance; search and yaw tries; probe along two flat
normals; live servo; release, wait 2, back up 7 cm.

Ours [read]: the same kind of steps exist but run inside the twin on twin truth: straighten, slip correction, guarded
seat with spiral (skills.py:205-277, 294-417), centre and pre-lower before release (c2plan.py:215-289), press on the
M16 head (c2plan.py:173-212). The judged run replays the result open loop; skills.py:20-22 says the stop and spiral
only react to twin contacts. Real feedback is the divergence check alone. RCP_LIVE would run contact phases on real
joints (twin.py:436-527) but is off (agent.py:1188). Release depth rule is the same as theirs (fingers 4 mm over the
top face, skills.py:338-349); the difference is the grip place: ours on the shank (skills.py:47-55), theirs on the
M16 head.

What ours lacks: any correction from real contact at the seat. Limit on the gain: our fixture estimate is already
tight (twin.py:153-155: close-look fit bias +0.04 / -0.10 mm over 84 seats); theirs is "often 5-7 mm off" (T:2091).

## 1c. Decoys and identity by touch (question 4)

Theirs [read]:
- When: after every successful close, before the lift (T:2594). Sim only: a self-test close in the air during the
  first transit decides sim or real from the empty reading and the closing time (T:483-502, 946-951).
- How: pad gap from the reading, compared with a table of 16 values, one per kit and hold (bolts by shank and by head,
  nuts, washers; T:47-53, "repeatable to 0.1 mm"). Wrong if another kit fits better by 2 mm and the wanted kit is off
  by more than 3.5 mm (T:522-544). Under a soft close a reading 1.1 mm over the target means the next bigger kit.
- Touch v2: a nut's first disagreeing reading that is not within 1 mm of another kit's own value may be the right nut
  held on edge or tilted (M30 nut read 15.6 or 44.9 mm): put back, push at on-edge height along the pad axis,
  re-grasp. Only a second disagreeing reading rules it out (T:2627-2643). Washer read well under: re-grasp once
  (T:2644-2654). One-goal task with no other candidate: keep the part (T:2659-2663).
- Then: the wrong part is put back and its size fixed for the episode. Next candidate: the part labelled with the
  measured size (labels swapped), then another part of the wanted size, then nearest size; never one already ruled
  out or placed (T:617-634, 2670-2692). None: goal skipped.
- The wanted size never changes. It is fixed at plan time from the instruction and the goal-view check.

Ours [read]: `_f3_retype` (agent.py:934-977). Nuts M24, M30, M36 only. Runs only when the grasp check diverges by more
than 0.06 with a reading of 0.12 or more (agent.py:1278-1283). Rule by order: wider means next size up, narrower next
size down. The new size goes to the registry; if no other part has the assumed size, the goal follows the part to the
seat of its measured size.

Differences:
1. Theirs is a table for every kit and hold; ours an order rule for three nuts. No bolt or washer rule in ours.
2. Theirs runs on every grasp; ours only past a 0.06 divergence, which M24 against M30 shank never reaches.
3. Theirs puts a wrong part back and never moves the goal. Ours can move the goal. Their claim: a decoy in a seat
   zeroes the repetition (T:169-171, planner.py:148).
4. Theirs distrusts in-between readings and re-grasps first. Ours retypes at once; our own note has M30 corners at
   0.41 next to M36 flats at 0.42 (agent.py:936).

## 1d. Speed (question 5)

Their numbers [read]:
- Joint step 0.046 rad (fastener_geom.py:36-38). Ours 0.049 (expert_lib.py:32).
- Flange cap 0.50 m/s (T:257), backstop 0.53 (runtime_view.py:37); 0.15 m/s for 10 steps after a contact
  (T:264-265, 415-419); falls to 0.12 m/s within 3 cm of a safety plane (fastener_safety.py:198, 256-259).
  Ours: code default 0.52 (agent.py:67, twin.py:530), speed-search plans up to 0.55 (agent.py:927). The brief
  says 0.45.
- Servo guard: setpoint filter state `q_filt = target + (q_filt - target) * 0.95^10` per step; predicted flange speed
  = |J (dq / 0.05 + (q_filt - q_live) / tau)|, tau = 0.119, 0.116, 0.053, 0.026, 0.022, 0.020 s; cap 0.65 in model
  units (the model reads 1.3 to 1.6 times the engine peak). Only while nothing is held.
- Cartesian: free 0.55 m/s and 2.5 rad/s, near 0.30, fine 0.06, probe 0.02, push 0.10 (T:69-72, 203, 1497).
  Ours: near 0.25, contact 0.08 (experts.py:36-64).
- Carry height 0.30 m above the table for everything (T:76). Ours: block top + 5 cm for tray and nut carries
  (experts.py:43, 361, 550), 0.32 m or more for bolt insertion (skills.py:151).
- Waits: hover look 12 steps before every grasp (T:954-956); close until the fingers stop, then 2 (T:975-976);
  release wait 6 (tray), 4 (hole), 2 (pocket, washer); after each placement hold 6, lift, verify look, hold 6;
  after a push hold 10 (T:1499).
- All of these are the same in sub 6 and in sub 10.

Recorded steps: none per task. Only these: 412 steps lost on public seed 7002 before sub 10 (T:1301); about 150 steps
for put down, push over, re-grasp of a nut (T:167); about 130 steps for a stalled insertion retry, 25 for a release
(T:200); about 200 steps for a bolt lay-down and re-grasp (commit fe8f39a, T:1316, code later removed).

Faster than ours in the same phase [inference]:
- Looking. One look from the start pose with three cameras, then 12-step hover looks. We move to a survey pose,
  sometimes a second, then a close look per part and one of the fixture (perception.py:696-720, 1320, 1341).
- After a push or lay-down: no re-survey.
- Leaning bolt: no lay-down when the side grip can insert.
Slower than ours: carry height, a verify look after every placement, probes, centring squeezes, one call per step.

## 1e. Leaning and standing bolts as of sub 10 (question 6)

[read] unless marked.
- Reading the pose. A bolt read "tilted" near the lean face is snapped to the engine's lean model: tilt = tip-over
  angle + 5.5 degrees (M16 32.2), only the position along the face is free (perception/__init__.py:77-81, 548-581,
  887-895). A bolt read "standing" within 45 mm outside a block face is treated as leaning at 33 degrees
  (T:191-192, 1108-1113, 2226-2251). Ours uses the same engine model at the top of its range (perception.py:347-362).
- Leaning bolt to a hole:
  1. Attempts 1 and 2: side grip (T:1263-1298). Hand comes from the open side, pointing at the fixture; pads close
     across the lean plane; bolt axis 12 mm in from the pad tips; grip point nearest mid-length that keeps the pads
     4 mm over the table; hover 8 cm back; 12-step look; close.
  2. Sub 10: side pose not reachable: grip from straight above instead (T:1299-1330).
  3. Touch check, lift 5 cm, grasp test again.
  4. Place (T:1668-1698): search a head-up pose with a level hand (36 turns, IK from 3 seeds, collision check at the
     pre pose, 5 cm above it and at release depth). Found: carry, turn head-up in the air, insert, release. This is
     the default (T:97-98).
  5. Not found: lay down (T:1828-1855): land 7 cm away in the freest direction (away from fixture and parts, inside
     0.42 to 0.95 m reach), axis level, 2 mm over the table, hand top-down, release, back up 6 cm. No push-over.
     Next attempt: lying, head grasp, insert.
  6. Attempt 3 on: push over (T:2493-2498, 1474-1483). The ladder can swap to push-first.
- Leaning bolt to the tray: side grip, then set down standing on its head (T:1591-1595); no pose: lay down.
- Standing bolt to a hole: push the shank top over (12 mm under the tip, 0.10 m/s, lift 8 cm, hold 10), then grasp
  lying (T:2494-2498, 1474-1499).
- Standing bolt to the tray: grip the shank top from above along the axis, carry at 0.3 of the step limit
  (T:2510-2512, 1246-1261, 1567).
- Step costs in code: only the four numbers in section 1d.

Changes since our lead read them [read, git blame]:
- `lay_down`: unchanged since sub 4 (a1194a8, ea753cc).
- `pick_side_bolt`: sub 1 code plus the sub 10 fallback and reach test.

Details that decide whether our port saves steps:
1. The lay-down is their fallback, not the route. The saving is the direct insert.
2. After a lay-down they do not survey. The release tells perception; the released part's track is put where the hand
   let go (perception/__init__.py:390-428); the next grasp starts with a 12-step hover look. Our flow raises a
   checkpoint and re-surveys (twin.py:288-295, agent.py:1362). A port that keeps the re-survey keeps most of the
   cost [inference].
3. The hand frame after the grip is not measured: axis forced into the pad plane, part centred between the pads
   (T:736-737, 761-764). The lay-down is as good as the lean model.
4. The grip reading differs by hold: square on the M16 shank reads 2.8 mm, askew from above reads near the true
   16 mm (T:2595-2600). A grip check against one expected value will reject one of the two.

## 2. Ranked portable items DAVE does not have

Score arithmetic used below: a finished run scores 70 + p x (5 + 10 x log2(60 s / time)). At 520 steps one step is
worth about 0.028 x p points, at 300 steps 0.048, at 180 steps 0.080. A lost repetition costs about 65 to 85 points
on that repetition.

### 1. Act when all seats look full but the episode runs on
- What: their watchdog. Still stepped 10 steps after the last plan means a goal is unmet. Look at each goal seat;
  if all look full, re-place one, tightest tolerance first, a different one each pass.
- Pointer: T:301-314, 3082-3153, 3041-3049.
- Their evidence: none measured. The premise (episode ends 6 steps after all goals are met) is from the engine.
- DAVE today: look again once, then hold 160 steps and re-survey, forever (agent.py:1072-1089, 1322-1326).
- Expected gain [inference]: only on repetitions that now idle with every seat looking full. Each one recovered is
  worth about +65 on that repetition. If the hidden task at 65 loses its repetition this way, that task gains 9 to 15
  and the total 1.7 to 2.8.
- Risk: re-grasping a seated part can knock it out. Their guard: no pass with under 150 steps left (T:309). Their
  version for a bolt in a hole looks unusable: it would side-grip a shank that is inside the block, with no collision
  check [inference]. For bolts use our own head re-seat (experts.py:734-787, skills.py:426-475).
- Effort: medium.

### 2. Insert a leaning bolt straight from the side grip
- What: section 1e steps 1 to 4. Lay down only when no insert pose is reachable.
- Pointer: T:1668-1685, 97-98, 1263-1298, 1526-1530, 1801-1806.
- Their evidence: lay-down plus re-grasp costs about 200 steps (fe8f39a T:1316); the side pose can be out of reach
  (412 steps lost, T:1301), fixed by the reach test in sub 10.
- DAVE today: always lay down, then tilted pick, then insert (experts.py:1029-1034); about 150 extra steps (brief).
  The side grip port exists and is not wired. Our insert takes any in-hand pose (skills.py:294-311).
- Expected gain [inference]: 100 to 150 steps fewer per leaning bolt to a hole. Bolt-and-nut 520 to about 400 steps:
  +3.6 points at p = 0.94. Same on hidden tasks with a leaning bolt.
- Risk: precision. The M16 is held at mid-length, so the tip is only about 12 mm in when the pads reach 4 mm over the
  block and it drops about 35 mm [inference from their geometry]. The bolt can pivot in the pads (their M30 note:
  18 to 30 degrees off, T:1730-1732). Keep the lay-down as fallback; keep the reach test.
- Effort: medium.

### 3. No re-survey after a push or a lay-down
- What: after a nut push, look once at pivot + (thickness + across flats) / 2 along the push, then 3 cm further.
  After a release, put the part where the hand let go and go to the hover look.
- Pointer: T:1445-1472, 1517-1521; perception/__init__.py:165-173, 390-428, 781-790.
- Their evidence: none measured. Reason given: cameras often lose a nut that just fell flat (T:1446-1448).
- DAVE today: checkpoint, then full re-survey (twin.py:279-302, agent.py:1362). MV2 does this with a side-view gate
  but is off by default and off on the real arm (agent.py:146, 1352-1361, 1365-1435). Our table: on-edge nut to tray
  301 to 328 steps against 169 to 190 for a flat nut (speed_table_20261128.txt).
- Expected gain [inference]: 40 to 80 steps per push or lay-down. +2 to +4 points on those tasks.
- Risk: low to medium. If the close look finds nothing, fall back to the survey.
- Effort: small to medium (the MV2 path exists).

### 4. Grip-reading table for every kit and hold, with an exact-match rule
- What: section 1c. Classify every grasp against a table; put a wrong part back; do not move the goal; re-grasp once
  before trusting an in-between reading.
- Pointer: T:47-53, 522-544, 617-634, 2594, 2627-2692.
- Their evidence: table repeatable to 0.1 mm; tilted nuts read between kits by more than 1 mm, a flat decoy reads its
  own value to 0.2 mm (T:141-145).
- DAVE today: agent.py:934-977, 1268, 1278-1283. Gaps: section 1a point 4 and section 1c.
- Expected gain [inference]: finishes on size and decoy tasks (our stated weak point). Cannot size it from the code.
- Risk: medium. Head and shank holds overlap (M16 head 14.3 mm, M24 shank 13.8 mm), so the hold must be known. Our
  tilted pick may read differently: measure our own table in the twin, use theirs as a cross-check.
- Effort: small to medium.

### 5. Per-step feedback in contact windows
- What: they see joints every step. A joint more than 0.05 rad behind the command beyond normal lag: step the command
  halfway back and run 10 steps at 0.15 m/s. A descent stops when the wrist is 2 mm behind for 10 steps.
- Pointer: fastener_safety.py:146-149, 228-234; T:411-419, 1857-1887.
- Their evidence: examples in fastener_safety.py:207-218 (1.2 m/s on release of a held-back joint).
- DAVE today: chunks of 4 steps in contact windows, joint tolerance 0.025 rad (agent.py:1250-1251, 1269). At 0.08 m/s
  that is up to 16 mm of commanded push before we look. Our table lists 5 `tcp_force_n` stops per 384 repetitions
  in the e1 runs, none in e0 (speed_table_20261128.txt, last lines).
- Expected gain [inference]: fewer force stops. All five avoided would be about +0.8 on that run's mean.
- Risk: more calls. Their figure is about 23 ms transport per call (policy/teacher.py:36-38).
- Effort: small (chunk size 1 or 2 in contact windows).

### 6. On-edge nut to the tray: carry it as it is
- What: for a tray goal skip the push-over. Their code keeps the on-edge hold and lowers by the grasp height.
- Pointer: T:165-168, 1602-1614, 2610-2617.
- Their evidence: none. The flag is off and its trigger was retired in sub 8. Their claims: any orientation counts in
  the tray; put down, push, re-grasp costs about 150 steps.
- DAVE today: topple first for every seat kind (experts.py:1018-1019).
- Expected gain [inference]: about 130 steps on such repetitions; 300 to 170 steps is +8 x p points.
- Risk: [CHECK] the public engine's tray test accepts a nut on edge at rest. Grasp across the thickness is untested.
- Effort: small to medium.

### 7. Head grasp for a lying M16 going to a hole
- What: pads on the hex head, lower edge 1 mm above the bearing face; release about 5 mm above rest.
- Pointer: T:82-86, 1205-1210, 2504-2509; fallbacks T:253-254, 1056-1069.
- Their evidence: about 5 mm instead of about 35 mm, "it lands leaning in the bore" from 35 mm; the M24 slips on the
  head strip, so M16 only.
- DAVE today: shank grip (skills.py:47-55), then a press on the M16 head (c2plan.py:173-212).
- Expected gain [inference]: less tilt on M16 bolts in holes; the press (about 25 steps) may go.
- Risk: medium. They needed two fallbacks for head-grasp misses.
- Effort: medium.

### 8. Absolute empty-hand test, also during the carry
- What: held means reading at least 0.02 above 0.073, and during the carry not more than 0.03 under the reading
  taken after the lift.
- Pointer: T:1038-1071, 2779-2792.
- Their evidence: none measured.
- DAVE today: relative tolerances 0.06 and 0.10 (agent.py:1268). Gaps: section 1a point 4.
- Expected gain [inference]: small. Saves the rest of a plan after an M16 or small-washer slip.
- Risk: low. Effort: a few lines.

### 9. Budgets instead of terminal holds
- What: their limits are in steps: no ladder rung under 90 left, no watchdog pass under 150, no insertion retry under
  170, let go at 15. Twelve restarts. Past 35 s of compute they act on the last state instead of stopping.
- Pointer: T:283, 309, 200-201; policy/teacher.py:36-45, 273-280.
- Their evidence: the 90 s per-episode limit includes transport, about 23 ms per call (their claim).
- DAVE today: 14 attempts, 3 restarts, 45 s of compute, then hold (agent.py:1038-1041, 224-239, 116-118). We make
  about 100 calls an episode, they make 1,200, so our 50 s cap copies a number that fits them, not us [inference].
- Expected gain [inference]: only on repetitions that hit one of these limits. [CHECK] logs for "compute budget used".
- Risk: the hard limit. Effort: constants.

### 10. Wall probe and live servo at the seat
- What: section 1b steps 5 and 6, plus live servo for pockets.
- Pointer: T:2112-2205, 1775-1798, 2090-2097.
- Their evidence: probe moves up to 2.8 mm on seated bolts; live servo removes 0.6 to 0.9 mm.
- DAVE today: not present. Needs closed-loop steps; `_shift_base` could apply the offset (agent.py:476-506).
- Expected gain [inference]: small for us (fixture fit already tight), and it costs about 40 to 60 steps per seat.
  Only worth it where precision is low, for example the M30.
- Risk: medium. Effort: high.

## 3. Tried and dropped (off at HEAD) [read]

- Touch on-edge (#128): on in 7b, off in 8, "superseded by touch_v2" (T:133).
- Press on the bolt head after release (T:297-298). Live servo in the bore (T:222). Search along the approach line
  (T:292-293). Staged release (T:295-296).
- Trust a probed part whatever later looks say (T:213-216) and stale-push (T:210-212): both off although their
  comments tie them to 6 and 4 of 11 failures. They shipped verify seat, phantom reach and reacquire instead.
- Keep the only candidate after a touch reject (T:169-171): off, because a decoy in a seat zeroes the repetition.
- Keep a lone bolt read on its other hold (T:136-140). On-edge nut kept for the tray (T:165-168).
- Rescan from the start pose after two misses (T:247-249). Skip ahead on ordered tasks after stuck rounds
  (T:250-252). Step budget in the first rounds (T:312).
- Size re-label by the state head (detector.py:1043). Held-part tracker: on and off gave identical results
  (controller.py:20-24).
- Sub 5 to 5b removed a batch ("no G1 round 2"): tray spread for several parts, side-held bolt stood in the tray,
  rise before crossing, washer re-centre (diff of 8db7122).

## 4. Open questions

1. Which of 7, 7b, 8, 9.5 were judged. Tags suggest only 9 and 10.
2. [CHECK] Does the public tray test accept an on-edge nut (item 6).
3. [CHECK] Is the public bolt-and-nut task unordered in its task file. They say so (planner.py:509-513). We mark any
   "then" as ordered (task_parse.py:28, 240).
4. [CHECK] The 90 s limit and the 23 ms per call (item 9) against the organisers' text.
5. Our real flange cap: brief 0.45, code default 0.52.
6. How many steps our survey and close looks cost per episode. Theirs: 12 per grasp.
7. Tilt of an M16 released from the side grip about 35 mm above rest (item 2). Measure in the twin before wiring.
8. Their state head: no measured effect in the repository; weights are not in it.
9. Whether their forced re-place works for bolts (item 1 risk).
10. Do we get stdout back from judged public runs. If yes, a trace like theirs would explain our 500 to 530 steps.
