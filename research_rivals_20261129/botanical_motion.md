# Botanical mews: how their expert moves through a fixture episode, and where it is faster than ours

Reading pass only, nothing was run. Written 29 Nov, about 00:50 London.

- P = SCRATCH
- Theirs: `P/rivals/botanical/wt_speed` = origin/stanley/speed at 5d5d199 (28 Nov 22:34). "B:123" = `datagen/expert.py` line 123 there. Other files are named in full. Commits by short hash.
- Ours: `P/ours/tracks`. "X:" = B_data/experts.py, "S:" = B_data/skills.py, "L:" = B_data/expert_lib.py, "C2:" = C_code_policy/rcpolicy/c2plan.py, "T:" = rcpolicy/twin.py, "A:" = rcpolicy/agent.py. "Speed table" = C_code_policy/speed_table_20261128.txt.
- [read] = seen in a file, diff or commit message. [inference] = my reasoning from the code, not run. Rival numbers are their own claims, from true-pose ("oracle") runs unless said.
- Their step counts below follow their own timing rule: a move of length d at speed v is planned as ceil(d / (v x 0.05 s)) points with min-jerk spacing (B:497-513), and a point is split when a joint would move more than 0.045 rad or the flange more than 24 mm in one step (B:515-527). [read]

## 0. Bottom line

Good news:
- On the public fixture episode their expert is not faster than ours. Theirs: 470 steps at about 86 points with true poses (65880c5, 2f65eb2) [read]. Ours: 451 with true poses (lead's measure). Their lead on the board does not come from this episode.
- Our grasps are 20 to 25 steps shorter than their slow grasp. Our nut pick already uses all six yaws, our bolt place already picks among 24 headings by joint travel, and we already place the bolt first. [read]
- Their main line does not retime carried transits. The version we ported is a side-branch version that their integrator did not take (section 3). [read]

Limits, the places where they are leaner:
1. Heavy bolts. We turn M24 and M30 at 0.02 rad per step during the carry; they turn every bolt at up to 0.045. About 40 to 60 steps per heavy bolt. [read + inference]
2. Slow moves. Theirs take d / (v x 0.05) steps. Ours take up to twice that, because of how `follow` picks waypoints. [inference]
3. No push-over after laying a bolt down, and no stop-and-look after a topple. [read]
4. Release into the hole in about 30 steps with no servo loops. It is less precise; they recover with a head press on M16 and M24 only. [read]
5. Tray: one slot per part along the tray, and only the last 2 cm slow (ours: all parts at the centre, last 6 cm slow). [read]

## 1. Phase table

Steps for ours come from the code plus the lead's measurements (lay down 48, push over 46, re-approach 31, descend 14, close 12).

| # | Phase | Botanical: what, pointer, steps | DAVE: what, pointer, steps | Faster |
|---|---|---|---|---|
| 1 | Looks | Scene from the three cameras at step 0, no survey move (policy/scripted_policy.py:158-207). A look is 3 held steps at each pick hover (B:874-891) and each fixture hover (B:1014-1029). [read] | Wrist survey, a close look at every goal part before planning (A:1090-1105), twin plan, replay. After each plan or checkpoint: hold 4, lift 10 cm, side-view check or re-survey (A:1338-1362). 451 steps with true poses against about 520 with cameras (speed table line 2): 50 to 80 steps of looking per fixture episode. [inference] | Theirs |
| 2 | Empty-hand transit | One path: up to TCP 0.30 m, across, down to 7 cm short of the grasp; corners rounded with legs up to 5 cm; the turn is finished at 70% of the path; min-jerk timing (B:582-598, 624-627, 737-780). Retimed to a steady 0.445 m/s flange and 0.045 rad per joint, only when the gripper command is 0.85 or more open (B:529-548, 594-597). About 30 to 35 steps for 0.5 m, 45 to 50 with a quarter turn of wrist 3. [inference] | Joint-space move at 0.049 rad per step to 3 cm above the pre-grasp, collision checked, then a short line (X:122-140; L:375-421). Flange cap by cutting a step into ceil(v / cap) equal parts in the twin (T:583-600) and again in the agent (A:98-114). About 25 to 45 steps. [inference] | Equal |
| 3 | Grasp, lying bolt for a hole | Across the shank at the centre of mass, tool leaned 15 degrees toward the tip (0 and 30 as fallbacks), camera on the head side (B:1223-1246, 1481-1485). From hover: look 3, pre-open 2, down 7 cm at 0.12 m/s = 12, settle 0 to 4, close 14, lift 10 cm at 0.15 = 14, hold 3, then the gripper must read over 0.11 (B:874-924; policy/planner/world.py:280-282). About 50 steps. [inference] | Tool leaned 15 degrees toward the tip, pad tip edge 40 / 65 / 100 mm from the shank tip for M16 / M24 / M30 (X:679-731; S:47-55). Down 4 cm at 0.25 = 4, last 2 cm at 0.08 = 5 to 10, settle up to 6, close 7, lift 5 cm = 4 (X:143-168, 728-729). About 22 to 30 steps. [inference] | Ours by 20 to 25 |
| 4 | Grasp, standing or leaning bolt | Straight down, fingers parallel to the wall it leans on, pad tips 6 mm above the head, clamp centre 12 mm (leaning) or 22 mm (standing) higher, 4 mm off the wall (B:1280-1306). Quick grasp for M24 / M30 since the bolt is only dropped: down at 0.20 = 7, close 9, lift 5 cm at 0.25 = 4 (B:1821, 895-917, 926-930). About 30 to 35 steps from hover, M16 about 45. [inference] | Upper shank: 30 mm below the top end, pad tips 45 mm below it, raised until the gripper clears the fixture (X:254-271; S:647-667). About 22 to 30 steps. [inference] | Ours, a little |
| 5 | Lay the bolt down | Carry upright to a spot 9 / 6 / 12 cm further from the fixture and 7 cm from other parts (B:1698-1736). Tilt in place 60 degrees about the finger axis; both signs and their half-turn twins; take reachable, gripper body not facing the fixture, then least wrist-3 turn (B:1828, 1583-1610). Lower to 12 mm above the table, open 6, straight up 6 cm, rise to 0.20 m, go on at once (B:1567, 1633-1639). No push-over exists. About 80 to 85 steps from the lift: the tilt is about 30, and `_place` seems to add an up-and-back to 0.30 m of about 15 (B:1013, 624-627). [inference] | Tilt 50 then 40 degrees toward the best scoring of 12 directions, head 4 mm above the table, open 4, lift 5 cm, hold 6; push it over if it is still more than about 17 degrees off flat (C2:33-114; X:625-642). Lay down 48 + push over 46 (lead). | Equal in steps; theirs has no push-over |
| 6 | Push topple | Closed fingers sweep the top of a bolt that stands straight and clear of the fixture: down 6 cm at 0.12, sweep at 0.10, rise, wait 24 steps for the fall (B:1738-1806). Off by default since e52e9a6 (B:1742). Their claim: about 120 steps for the topple instead of 290 (ec48e3c). [read] | No direct push for bolts; `push_over` only follows a lay-down (X:625-642). | Theirs, when on |
| 7 | After the topple | Nothing. The next pick's hover look searches 10 cm instead of 4; a miss goes to recovery (B:1119-1123, 878-886). Their claim: fixture 487 to 477 steps (65880c5), then 470 with the quick grasp and no rest wait (2f65eb2). [read] | Checkpoint: hold 4, lift 10 cm, side-view check or re-survey, close look, new plan (T:283-303; A:1345-1362). Re-approach 31 (lead). | Theirs |
| 8 | Carry to the hole | One path to 5 cm above the release pose, bolt swung head-up on the way, heading by least wrist-3 turn (1.1). Carried, so not retimed: flange 0.48 m/s by step splitting, joints 0.045 rad per step, the same for every bolt size (B:515-527, 594-597, 834, 915). About 40 to 60 steps. [inference] | 24 headings, least joint travel, first one with a swept collision-free transit (S:305-333, 151-189). Up-line, corner wait up to 6, then one joint move at 0.049 rad per step for the M16 but 0.02 for M24 / M30 (S:313-314, 192-198). About 30 to 45 steps for M16, 70 to 110 for M24 / M30. [inference] | Theirs on M24 / M30 by 40 to 60 |
| 9 | Release into the hole | Look at the fixture 3 (target shifts up to 3 cm and 0.35 rad; B:1014-1029); 3 cm at 0.20 = 3, last 2 cm at 0.06 = 7, settle 0 to 12; let go with the shank tip 10 mm below the top face, full open in 6; straight up 8 cm = 7 (B:1030-1047, 1488-1492). About 26 to 34 steps. Their own quality for this drop before any press: M16 Q 0.49 to 0.9, M30 about 0.25 (7f7339a). [read] | Servo up to 30, straighten up to 2 rounds, servo up to 40, guarded seat at 0.08 m/s with side compliance and spiral, final xy, settle up to 10 (S:352-400); plumb and centre, 2 rounds each with servo up to 8, and a 1.5 mm pre-lower for M24 / M30 (C2:215-289); open 4, hold 2, back out (S:409-417). Tip 5 / 30 / 65 mm deep at release plus auto-depth (S:58-60, 338-349). About 60 to 110 steps. [inference] | Theirs by 40 to 70; ours more precise |
| 10 | Head press | M16 and M24 (head sinks into the chamfer) and any bolt through a washer; not after step 850 (B:1496-1531). Press 1.5 mm past touch at 0.015 m/s, hold 4. About 60 steps (their comment, B:1501). [read] | M16 only, 3 mm past the head top, no step guard (C2:173-212). About 55 steps. [inference] | Equal |
| 11 | Nut on its edge | Closed-finger push: pad tips 0.55 corner radii above the nut centre, start 18 mm before the face, travel half thickness + 32 mm at 0.08, rise, open, hold 14, wrist look from 19 cm (B:1838-1935). Needs a clear corridor, 44 mm between gripper and block, and a graspable landing 2 cm either side. Else pick, tilt 60 degrees either way, drop (B:1937-1961). Their claim: fixture 522 to 509 steps (0e02c27), to 487 with the second tilt sign (3ee7c9a). [read] | Same push: 12 mm below the top, to half thickness + 30 mm at 0.08, up to 3 tries (S:491-522), then a checkpoint. | Equal, less our checkpoint |
| 12 | Nut pick | Across one flat pair only; sign by current finger direction, or camera side near the fixture (B:1372-1374, 816-828). Held by its top: pad tips 6 mm above the fixture top once seated (B:1375-1382). Quick grasp: about 32 to 36 steps from hover. [inference] | Nearest of the six equal yaws (X:522-523). Pad tips 11 mm below the nut top (X:525-527). About 20 to 28 steps. [inference] | Ours |
| 13 | Nut seat | Turn at most 30 degrees to a pocket flat, level, 3 mm above the floor, aim 0.5 mm toward the robot base (B:1389-1402). Look 3, down 10, settle up to 12 (none for the M30 nut, B:1405-1406), open 6 (M24 nut: only flats + 12 mm, B:1404), up 8 cm = 7. [read] | 12 candidates, least tool turn (X:539-546); two corner waits up to 6; last 2 cm at 0.08; settle up to 8; open to 0.75; up 5 cm (X:550-556). | Equal |
| 14 | Tray | Slot i of n along the tray's long side (policy/planner/world.py:234-236, 260-266). Carry checked against the block with the gripper meshes; drop shifted up to 40 mm from the block or raised 6 to 30 mm (B:643-732; datagen/tray_clearance.py). Flat parts: fingers along the long side (B:1207-1221). Look 3; 0.20 m/s, last 2 cm at 0.06 = 7; settle up to 12; open 6. Bolt let go 15 mm above rest (B:1999-2000). Their claim: 155 steps, 104.6 points (e25ef17). [read] | Every part at the tray centre (X:356). Yaw from 8 by least turn (X:328-339). Last 6 cm at 0.06 m/s, about 30 steps (C2:120-137 with L:350-369). Open to 0.6. 171 steps, 103.1 points (speed table line 3). | Theirs by 15 to 25 |
| 15 | Washer | Clamp the ring: one pad in the bore, one outside the rim, on the side away from the fixture (B:1248-1262); close ramped over 8 steps; retry in place 1.5 mm further out and 1 mm lower when the opening reads under 0.15 (B:866-873, 899-909, 1341-1342). Tray: let go from 6 cm above the tray floor (B:1348-1354). Hole: 1 mm above the face, open to ring + 6 mm, up 4 cm (B:1421-1427); their claim 16/16, Q 0.91 to 0.93, 160 to 164 steps (3de1fc8). On a standing bolt: rim grasp closed to diameter less 3 mm (B:1547-1563). [read] | Rim grasp across the outer diameter at the current yaw, pad tips 1.2 mm above the table (X:399-408); guarded descent, let go 7 mm above the face (X:58; S:598-641). 168 steps and 8/8 on our washer-over-hole dev task (speed table line 21). | Equal |
| 16 | Goal order | Text order; a washer before the bolt through it (policy/planner/instructions.py:481-482). Only on the public fixture task, nut-then-bolt is swapped to bolt first (policy/scripted_policy.py:115-121, 200-201; 11f1a75). [read] | Unordered: holes, pockets, tray, stacks (X:1045-1051, 1066-1067). Already bolt first. | Equal |
| 17 | Miss, or part still in hand | Opening checked after the close (washers retry in place) and after the lift (over 0.11, else fail). A fail: open, lift to 25 cm, HOME, re-estimate, plan the unmet goals; at most 2 per episode (B:405-423, 908-924; policy/scripted_policy.py:29, 296-316). A part still held within 3 cm of the fixture footprint is first carried back over its pick spot and set down (B:425-446; 2ca317a). [read] | Gripper reading 8 steps after the close command against the twin, tolerance 0.06 (A:1224-1228, 1268-1270). On a mismatch: open at once, lift 10 cm, re-perceive (A:1340-1362). | Ours on a plain miss; theirs with a part in hand |
| 18 | Whole fixture episode | 560 steps before the wrist-3 change, 470 after the 21:35 commit, about 86 points, 16/16, true poses (2a929b9, 0e02c27, 3ee7c9a, 65880c5, 2f65eb2). [read] | 451 with true poses (lead). 520 to 530 at 82.4 with cameras (speed table line 2). Judged 86. | Equal |

### 1.1 Heading choice (question 4)

Theirs [read]:
- Grasp. The strategy gives one finger line. `finger_choice` picks its sign: within 20 cm of the fixture centre, the side that keeps the wrist camera away from the block; elsewhere the side nearer the current finger direction (B:816-828). `_pick_orientation` then compares the grasp with its half turn about the approach. Both must reach the grasp and the pre-grasp and keep wrist 3 at least 0.6 rad from its 2 pi limit (B:1049-1054). Near the fixture the camera-side grasp wins if feasible. Otherwise the winner is the one whose wrist-3 angle at the grasp (IK from the current joints) is nearest the current wrist-3 angle; before 2a929b9 it was nearest HOME's (B:1065-1089).
- Place of a bolt (hole, or standing in the tray). The pose may spin about the vertical. Offset 0 is the tool approach pointing back at the robot base. Offsets 0, 30, -30, 60, -60, 90, -90 degrees: each must reach the place pose, its hover and a point at transit height. Cost = wrist-3 change to the hover + 0.002 per degree of offset. Least cost wins. 120 to 180 degrees only if none of the first group reach. The full circle was tried and cost finishes (B:945-990).
- Other places. Pose fixed by the seat; a half turn only when wrist 3 would come within 0.6 rad of its limit (B:992-1000). Nut: the smallest turn, at most 30 degrees, to a pocket flat (B:1393-1394). Flat part into the tray: fingers along the tray, of the two ways the one with more wrist-3 room (B:1207-1221).
- Tilted drop: sort by reachable, body not facing the fixture, least wrist-3 turn (B:1598-1606). HOME: wrist 3 goes to the nearest full turn (B:550-557).
- Their numbers: about 130 of about 590 steps waited on wrist 3 (40 in pick transits, 50 in place transits, 38 in topples); fixture 560 to 522 steps; single bolt to hole 256 to 230 steps and 82.4 to 90.2 points (2a929b9). A half turn of wrist 3 alone costs about 70 steps (5ababfa).

Ours [read]:
- Grasp yaw: of the equal yaws (180 degrees apart for bolts, 60 for nuts) the one nearest the current tool yaw in the world frame (X:103-112, 248, 260, 523). Washers keep the current yaw (X:402). The tilted bolt pick takes the half-turn twin with the smaller tool rotation (X:702-705, 457-471).
- Place: bolt: 24 headings, least largest-joint travel, with a collision-free swept transit (S:305-333). Nut: 12 candidates, least tool rotation (X:539-546). Tray: 8 yaws, least turn (X:328-339). Standing in the tray: 24 headings by joint travel (X:966-972).
- Wrist 3 always takes the nearest turn (L:388-389; S:172, 179).
- So we have an equivalent at every point. One gap: our pick choice is by tool yaw in the world, theirs by the wrist-3 joint. When the base joint swings far between the current pose and the grasp, the two can disagree by one symmetry step: up to a quarter turn for a bolt, about 32 steps at 0.049 rad per step. [inference]

### 1.2 Bolt first (question 6)

- Why [read 26c070a, 7f7339a]: the press only counts before the 6-step success hold, so a bolt placed last is never pressed (the episode ended while the arm turned to press). It saves no steps. It lets the press count. Their claim: the press takes the M16 from Q 0.5 to 1.0 for about 60 steps, and the public fixture from 80.5 to 84 (34bcb44).
- History [read]: bolts first whenever the text has no order word (26c070a, 17:24). Removed at 18:07 because a task that fixes the order without their order words would score nothing placed out of turn (50e2552). Back at 21:39 for the public fixture task only, and only when the parse gives nut then bolt (11f1a75). They note that 7 of 9 public phrasings name the bolt first anyway (50e2552).
- Ours: already bolt first when unordered (X:1045-1051). Nothing to port.

### 1.3 Status of the items our lead already took

1. Lay the bolt down lying (kestrel). Botanical's main line does not do this; it tilts 60 degrees and drops (row 5). An older, abandoned expert of theirs did set the bolt down flat by turning about the finger axis until the shank was level (49b4c3a, `expert/scripted.py`, present on origin/main and older branches; stanley/speed has no such file). [read]
2. Retimed transits. On the main line: empty-handed moves only (961c62c). The branch version (17b90a0) retimes carries too. Details in section 3. [read]
3. Lift when the measured opening is stable: still only on the side branch origin/devin/1795902831-lift-on-settle-02a406f (ba180e8), not on the main line at 5d5d199 (B:905-917 still waits a fixed 9 or 14 steps). It is narrow there: only the M30 bolt to the tray and the M30 nut to its pocket, quick grasp only; 4 steps, then it waits for three readings in a row within 0.002 of each other and above 0.15 (6 steps at best, 9 at most). No servo settle on tray drops: still only on origin/yubo/tray-settle-skip-exp (69ee830); the main line still settles (B:1035-1036). Their note there: also skipping the slow last 2 cm gave a new 190 N stop. [read]
4. Skip the pre-release settle for nuts: on the main line for the M30 nut only (16fdbf0; B:1405-1406). Quick grasp for a bolt about to be toppled: on the main line (2f65eb2; B:1821). [read]
5. Their newest branch (origin/devin/1795892060-4part-recover, 23:28) is based on 02a406f and has none of the 21:39 to 22:34 speed commits: no retime, no bolt first, no M30 settle skip (diff of `datagen/expert.py` against stanley/speed). The main-line tip only adds environment knobs for the speed caps and the gripper waits, defaults unchanged (5d5d199). [read]

## 2. Portable items DAVE does not have, ranked

### 1. Honest slow speeds in `follow` [speed, force]
- What: their moves are planned with as many points as the speed needs, so 2 cm at 0.06 m/s is 7 steps (B:497-513). [read]
- Ours today: `plan_line` puts a waypoint every 4 mm (L:319-335). `follow` takes the farthest waypoint inside the speed limit; when not even the next one fits, it steps to it anyway and then spends a second step holding there (L:350-369). So any limit under 4 mm per step (0.08 m/s) gives 4 mm jumps with a pause: half of 0.08 m/s on average, and a peak of 0.08 m/s whatever lower limit was asked. At exactly 0.08 m/s it is a coin toss per waypoint (IK tolerance 0.1 mm, L:147-161). Affected: `descend_slow` (X:143-150), the tray slow zone at 0.06 (C2:131), the gentle profile (T:746-772), the press at 0.02 (C2:205). The lead's 14-step descent fits 4 + 10 where the design says 4 + 5. [inference]
- Their evidence: their step counts match the formula (press about 60 steps, B:1501). [read]
- Gain: 3 to 5 steps per slow descent, 10 to 20 per fixture episode, about 10 in the tray zone; lower contact speed peaks. [inference]
- Risk: low. Every plan gets a little shorter and contact timing shifts; re-gate.
- Effort: tiny. Waypoint spacing from the speed (about 0.9 x v x 0.05 s), or a part-way step in the `j == i` branch.
- [CHECK] one twin run with a step log on a 2 cm descent confirms or kills this.

### 2. Heavy bolts: ramped carry at the joint limit [speed]
- What: every bolt is carried on a min-jerk path whose points are split at 0.045 rad per joint, with no slow factor for heavy parts (carry factor 1.0: B:390, 834, 915; B:497-527, 737-780). Joint-space moves use a trapezoid with 6-step cosine ramps (B:559-573). [read]
- Their evidence: three bolts including the M30, 16/16 in 832 steps; two bolts 16/16 in 506 steps (65880c5, 2f65eb2). Caveat: their M30 quality is poor (about 0.25, 7f7339a); they tie it to the drop, not to the carry. [read]
- Ours today: the transit to the hole is one joint move at 0.02 rad per step when the bolt weighs over 20 g and 0.049 otherwise, at a constant rate with no ramp (S:313-314, 192-198; L:411-421; same in X:823-825). M24 and M30 are over 20 g [inference from their volumes]. Our own table: the M30 version of one dev layout takes 285 steps, the M16 version 221 (speed table lines 48-49).
- Gain: 40 to 60 steps per M24 or M30 placed in a hole [inference]. At about 500 steps that is 1.2 to 1.8 points per rep, and it pulls our two-bolt and three-bolt episodes (872 and 1,132 steps, speed table lines 19 and 43) back from the step limit.
- Risk: the bolt turns in the fingers, which is why 0.02 was chosen: lower precision or a jam. The ramp is the mitigation; keep the in-hand re-measure (S:355-378).
- Effort: low. The knob exists (SK_ROTSTEP); add a 6-step ease in and out to `joint_move`.
- [CHECK] is SK_ROTSTEP still 0.02 in the live build? The brief says the 0.05 clamp is the limit.

### 3. Tray: slots, and a short slow zone [finish, speed]
- What: (a) slot i of n along the tray's long side, which is the engine's own seated pose for tray goals (engine rc_engine/tasks/tabletop.py:1415, 1429-1431; theirs policy/planner/world.py:234-236, 260-266; B:1101-1102, 1130, 1204-1205). (b) the drop point moved up to 40 mm away from the block, or raised, until the gripper meshes clear the block by 6 mm (B:643-732). (c) flat parts turned so the fingers open along the tray (B:1207-1221). (d) only the last 2 cm slow (B:1030-1032). [read]
- Their evidence: block clearance: finishes 887 to 892, stops 6 to 1, mean 93.39 to 93.98; under real-arm physics 104/176 to 174/176 and peak force 130 to 26 N (e3b6412). Fast all the way to contact gave a 190 N stop, so the slow last 2 cm stays (69ee830). Tray task 155 steps (e25ef17). [read]
- Ours today: all parts go to the tray centre (X:356). Slow for the last 6 cm (C2:120-137). The part's lowest point is 12 mm above the tray floor at release, 6 mm below the wall top (X:340, 360; fixture_v3.json: floor 4 mm, wall top 22 mm). The engine counts a bolt as in the tray only if head, tip and centre are all inside (tabletop.py:1560-1566). Dev table: three tray goals 3 to 4 of 8, four tray goals 2 of 8 (lines 18, 24).
- Gain: finish rate on tasks with two or more tray goals [inference: the cause of our failures is not confirmed]. 15 to 25 steps per tray placement, about +1.5 points on a 170-step tray episode.
- Risk: low for slots; bolts longer than a slot overlap their neighbours (the M30 is 119 mm, a slot of three is 74 mm). A shorter slow zone brings back the wall-contact risk that C2:120-137 was written for, unless the release is above the wall top.
- Effort: low for slots (take i and n from `env._tray_slots()`, already called at T:199); medium for the clearance check.

### 4. Lean the approach when a straight-down grasp leaves the safety box [finish]
- What: if the top-down grasp or its pre-grasp is unreachable or outside the box, lean the approach 20 then 35 degrees outward (wrist back toward the robot), then inward for parts close to the base (B:838-849, 1056-1063). IK retries from 6 perturbed seeds and never accepts a far solution (B:320-336). [read]
- Their evidence: no A/B in the commits (e8dd54b, 31bccb6). Their handoff note names IK refusals for far parts as one of two causes of fixture failures, then fixed (HANDOFF.md:65). [read]
- Ours today: grasps are top-down only (X:253, 271, 405, 528); the tilted bolt pick leans only along the bolt (X:679-731). A grasp whose joint origins leave the box makes the twin plan fail (T:565-573), and relocation needs the same grasp. Dev table: far and positive-y layouts finish 4 to 6 of 8 and 0 of 8 (lines 32, 33, 47) [cause not confirmed].
- Gain: finishes on parts near the box edges. [inference]
- Risk: a leaned grasp holds the part skewed: in-hand offset, lower precision, pads near the table.
- Effort: medium.

### 5. Lay-down: 60 degrees about the finger axis, let go 12 mm up [speed]
- What: row 5 (B:1808-1836, 1567-1647). The tilt is about the finger axis, so the pads move away sideways and the bolt falls in its own plane. Offering both tilt signs avoids a half turn of wrist 3. [read]
- Their evidence: there is no push-over code after a drop, and fixture and bolt tasks finish 16/16 (65880c5, 2f65eb2). [read]
- Ours today: 50 or 40 degrees toward a direction picked for clearance, with no link to the finger axis (C2:54-82), head 4 mm above the table. If the direction lies along the fingers, the bolt falls onto the lower finger [inference]. The push-over that follows costs 46 steps (lead).
- Gain: up to 46 steps per standing or leaning bolt, about +1.2 points per rep at 500 steps. [inference]
- Risk: the tilted gripper body next to the block. Their rules: drop spot 6 to 12 cm out, body not facing the fixture, tilt only over the spot (B:1614-1632); their handoff says most of their speed stops were the camera or bracket hitting the fixture (HANDOFF.md:53). The landing scatters more than a set-down.
- Effort: low: direction along tool x (for a straight-standing bolt choose the grasp yaw to suit), 60 degrees, 12 mm.
- Overlaps the kestrel lay-down port in progress; this is the smaller change.

### 6. A part still in hand at a failure is carried back, not dropped [finish]
- What: B:425-446 (2ca317a). [read]
- Their evidence: re-plan dumps where a bolt dropped on or behind the fixture was misread or lost; after the change fixture 12/12, a three-goal mixed task 12/12, all bolts 11/12 (2ca317a). [read]
- Ours today: on any divergence the gripper opens at once (A:1346), wherever the tool is.
- Gain: finishes after a failure in mid-carry over the fixture. [inference]
- Risk: low; about 40 extra steps in a failure case.
- Effort: low: if the gripper reads over 0.12 and the tool is within 3 cm of the fixture footprint, lift, move over the plan's grasp point, lower, open.

### 7. Smaller openings at release, and nuts held by the top [force]
- What: the M24 nut is let go at flats + 12 mm because a bolt may sit in the next bore (B:1404); washers at ring + 6 mm (B:1353, 1427); nuts are held so the pad tips end 6 mm above the fixture top (B:1375-1382). [read]
- Their evidence: none measured for the nut gap. For washers, an unclamp that was too small let the ring hang on a pad (3de1fc8), so not below + 6 mm. [read]
- Ours today: nuts and washers open to 0.75, about 93 mm (X:555; S:640). The tray release opens to 0.6, about 72 mm (X:224, 365), with the tray centre 47.5 mm from the block face (fixture_v3.json). Pad tips sit 11 mm below the nut top (X:525-527): 0.5 mm (M24) and 1.6 mm (M30) above the fixture top when the nut is fully down, 2 mm more at our release height (rcpolicy/geometry.py:24-26). The speed table shows 5 force stops in the varied profile (line 53) [cause not confirmed].
- Gain: fewer force stops and no knocked neighbour. [inference]
- Risk: low; a shallower nut grip (5 to 7 mm of flat) can slip.
- Effort: tiny.

### 8. Skip the optional press late in the episode [finish]
- What: no press after step 850 (B:1500-1501). [read]
- Their evidence: before the guard the press took one of their dense four-goal test tasks from 3 to 0 finishes of 32 (26c070a). [read]
- Ours today: no step guard (C2:183-210). The press also runs when the bolt is the last goal, where it cannot count.
- Gain: about 55 steps back on long episodes. [inference]
- Risk: none. Effort: tiny (`ctl.env.step_count` is set in the twin, T:195).

### 9. Push a straight-standing bolt over without grasping it [speed]
- What: B:1738-1806. Conditions: within about 14 degrees of vertical, head 8 cm from the fixture, fall line 3 cm from the fixture and 6 cm from other parts, landing inside the workspace; wait 24 steps. [read]
- Their evidence: about 120 steps instead of 290, and 24/24 on four tasks (ec48e3c). Then switched off after a judged-run loss they could not reproduce, on the suspicion that the look at a freshly pushed bolt is weak (e52e9a6). Still off at the tip. [read]
- Ours today: lay down 48, then push over 46 (lead).
- Gain: about 40 steps on such bolts: one push of about 55 steps instead of 94. [inference]
- Risk: medium. The landing pose is less certain, so our re-perception carries the risk; and they doubt it themselves.
- Effort: low (`push_over` exists, X:625-642).

### 10. Pick heading by joint travel, and by pad clearance to neighbours [speed, finish]
- What: of the equal grasps, the one whose wrist-3 angle at the grasp is nearest the current one (B:1065-1089). Side branch only: three flat pairs for nuts, scored by 15 mm pad clearance to other parts and the fixture, camera side, then wrist-3 turn (57adb47, d9efe6a on origin/devin/1795901276-distractor-grasp-transit; not merged). [read]
- Their evidence: 560 to 522 steps for pick and place headings together (2a929b9); none for the clearance branch. [read]
- Ours today: nearest equal yaw to the current tool yaw in the world frame (X:103-112, 248, 260, 523); no pad-to-neighbour check at the grasp pose (`feasible` ignores loose parts: X:446-454; L:178-223).
- Gain: 0 to 30 steps on picks where the base swings far; fewer knocked neighbours. [inference]
- Risk: low. Effort: low for the joint-travel choice (`choose_tool(by_joint=True)` exists, X:457-481), medium for the clearance.

Not ranked: in-line looks (row 1). It is their largest structural saving against our checkpoint and re-survey flow, but a large change for a twin-replay policy. Our `_shift_rest` (A:406-452) already shifts the rest of a plan by a measured offset and would be the hook.

## 3. Why our transit port may have failed where theirs works

What their main line really does [read]:
1. Carries are not retimed. On stanley/speed the retime runs only when the gripper command is open at 0.85 or more (B:594-597, 784-787; 961c62c, committed 22:09 by their integrator). The branch we ported (origin/devin/1795900530-transit-speed, 17b90a0, re-committed 22:35) retimes carries too and skips only washers and parts that go onto another part. Their integrator did not take that version. So the answer to "which carries do they skip" is: all of them.
2. A lower cap for the steady profile: 0.445 m/s for retimed moves against 0.48 for split moves (B:72-73). A steady cap speed has no slack; split moves average well under the cap. Their measured peaks: 0.4997 and 0.5134 m/s at a 0.46 cap (c05170c, 99ee56b, side branch), "under 0.50" at 0.445 (B:73), and 0.51 at a 0.45 command in their other expert (d484acf). Roughly the command plus 10%.
3. Their safety guard scales, it does not split. An over-speed step is shrunk to the cap, and the expert computes the next delta against the tracked target, so the plan catches up (policy/safety.py:104-107; B:465-468; policy/scripted_policy.py:324-329). A step 1% over costs 1%.
4. Joint steps of 0.045 rad, under the 0.05 clamp (B:53, 537), so the engine never clips a retimed step joint by joint.
5. The ramps come from the plan, not from the retime. `_plan_path` samples the path with min-jerk spacing and the retime gives every planned segment at least one step (B:539, 765-776). Start and arrival stay gentle; only the middle is packed.
6. Shape. Up to TCP 0.30 m, which puts the pad tips about 5 cm above the block top. Corners rounded by a quadratic curve with legs up to 5 cm and at most 45% of a side (B:753-757), which strays about 1.25 cm sideways at most [inference]. The pick lifts 10 cm straight up first (B:916). The turn is over at 70% of the path (B:773-776). The whole path is solved before moving, every point checked against the box with a 2.5 cm margin (B:306-313, 320-325), and any IK failure falls back to the old stop-and-go transit (B:589-622).
7. Tray carries are planned separately with mesh clearance and are not retimed (B:643-735).

Where our stack differs:
- a. Both of our speed guards split a step into ceil(v / cap) equal parts (T:594-600; A:106-111), from the flange Jacobian at the end of the step (T:575-581). A retimed step planned from chord lengths at the cap reads a hair over the cap on a curved path and is cut in two. The transit then runs at half speed and the plan grows. [inference]
- b. Our lines have 4 mm waypoints and no speed profile (L:319-335). With their "at least one step per segment" floor a retime crawls at 0.08 m/s on such a path. Without the floor it starts and stops at full cap speed. Our stack lives with abrupt stops today through corner waits (X:139, 206, 209), which exist so that no corner is cut over the block edge. [inference]
- c. Our transit heights are lower than theirs: part 5 cm over the block (X:361), 3 cm above the pre-grasp away from the fixture (X:129-131), and our joint moves are collision checked as straight joint lines (L:375-404). A rounded or re-sampled path sweeps a different volume from the one that was checked. [inference]
- d. If the port fed waypoints further apart than one step, `follow` commands the far waypoint and the per-joint clip cuts the step (L:364, 272), which bends the path. Their other expert saw a joint chord sag up to 8 cm below the planned line and hit the tray rim at 184 N when the cap made the target lag (b06f9b0). [read]
- e. Our cap. The export shows 0.52 (T:530, A:67) and speed-search plans up to 0.55 (A:871-875); the brief says 0.45. By their overshoot numbers a steady profile at 0.52 would peak near 0.57 to 0.59. [inference]

What I would port, in this order [inference]:
1. Empty-handed moves only, as on their main line.
2. Keep our path shapes and collision checks; change the timing only. For a joint move: sample the joint line, give each piece max(joint travel / 0.049, flange chord / (cap x 0.05 s)) steps, resample at unit time, and add a 6-step ease in and out (their `_move_joints`, B:559-573).
3. Plan 3% under whatever our guards enforce, so that neither guard ever splits a retimed step; or make the guards scale.
4. Expect little. Their own gain was 217 to 207 steps on nut-only episodes with carries retimed (c05170c): about 5%.

## 4. Open questions

1. [CHECK] SK_ROTSTEP in the live build (item 2).
2. [CHECK] `follow` at low speeds (item 1): a step log on one descent settles it.
3. Which of their branches is submitted? The newest one lacks the evening's speed commits (1.3, point 5). The new knobs on the main line point to a sweep of close, lift and release waits, which is where they are slower than us. [inference]
4. Why was the M16-only press (34bcb44) reverted after 8 minutes (4ab3825)? No reason is given. The M16-only variant lives on origin/stanley/slot (536411c). At the tip M16 and M24 are pressed. [read]
5. Our multi-tray and far-part failures: are they stacking and reach? Needs our failure logs.
6. Does the 60 degree finger-axis drop remove our push-over in the twin? A 16-seed A/B on the standing and leaning dev tasks would say.
7. On the M16, where a press follows anyway, would a plain drop plus press match our guarded seat in quality for 40 to 60 fewer steps? Their claim is Q 1.0 on 7 of 8 seeds (ddd623c). Not for M24 or M30: their M30 quality with the drop is about 0.25 (7f7339a).
8. Their slow grasp for bolts that go into holes is deliberate: a quicker descent, close and lift cost them 4.9 points on single bolt to hole (B:861-864; e25ef17). Our close is 7 steps and our lift 0.25 m/s (X:40, 729). Is our in-hand shift the same in the twin and in the judged run? Not checked.
9. The up-and-back in their tilted drop (row 5) is read from the code, not observed.

Not opened, by our rules: their documents on hidden tasks (docs/red_team_hidden_tasks.md, docs/reports/hidden_mix_analysis.md and docs/reports/LOST_POINTS.md on other branches). Some commit messages quote judged scores and guessed phrasings; none of that is used here. No text aimed at other teams' agents was seen; their CLAUDE.md and HANDOFF.md address their own agents.
