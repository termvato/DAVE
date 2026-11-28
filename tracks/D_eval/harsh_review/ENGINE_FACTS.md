# Engine and runner fact sheet for a fast, precise scripted policy (reviewer agent, Sat 28 Nov 2026, 18:20 to 18:51 London)

All nine questions are answered from the source. Best news: physics is never randomised, thinking time costs no
score, and goal images share the episode's cameras and lighting. Limits: no MuJoCo was run, so the lag and settle
numbers come from a 1-DOF arithmetic model, and the organisers' eval profile and judged worker are not in the pack.
Daniel's main session re-read 4b and 6a in the source.

## Tag legend
- `reality-check-contestant-pack/reality-check-practice/engine/rc_engine/`: T = tasks/tabletop.py,
  V = tasks/variation.py, F = tasks/fixture.py, A = arm_limits.py, EM = embodiment.py, S = schema.py, SC = score.py,
  EE = episode.py, server.py, __main__.py, C = assets/cell/cell.json, P = assets/variation/public.json,
  G = assets/robotiq_2f140/2f140.xml, U = assets/ur12e/ur12e.xml
- `reality-check-contestant-pack/reality-check-practice/runner/rc_runner/`: RE = episode.py, PC = policy_client.py,
  PR = practice.py, M = motion.py, JP = judged_plan.py
- `docs/api.md` and `contestants/RULES.md` in the same pack

## Fact sheet

**Arm**
- 1a. Deltas (clamped to +-0.05) add to a persistent target, not to joint_pos; it winds up against contact.
  [T:2158-2161]
- 1b. Each 5 ms substep: `q_cmd += 0.05*(target-q_cmd)`; `ctrl = q_cmd + (KV/KP)*delta/0.05`; torque =
  KP(ctrl-q) - KV*qvel. KP 2000/2000/2000/500/500/500, KV 237/232/105/13/11/10, torque limits 330/330/150/54/54/54
  N m. No acceleration limit. [T:1769-1774; EM:107-108; U:99-104; api.md:159]
- 1c. Exact: q_cmd trails the target by 1.49 deltas (0.075 rad at 1 rad/s); gap x0.599 per idle step. Joint, 1-DOF
  arithmetic (not MuJoCo): 0.068 rad behind at 1 rad/s (40 mm at 0.6 m/s); 9-13 idle steps to under 1 mrad.
- 1d. The 0.6 m/s stop tests actual simulated `tool0` speed after every 5 ms substep; box, J1, J3 likewise.
  [A:117-130; T:1774-1777]
- 1e. 0.4 m: floor 13.3 steps. Model, constant command: within 10 mm by step 17-20, 3 mm by 22-23, 1 mm by 24-26;
  shaped braking saved only 2-3.

**Gripper**
- 2a. ctrl = 255*(1-g), immediate; drive force clamp +-6.2. Fingertips close about 190 mm/s, open about 80 mm/s
  (XML comment, not run): full stroke about 15 steps closing, 35 opening. [T:2167; G:218-225]
- 2b. 45-48 N per pad, friction 0.7: about 100 times the heaviest part's weight. [G:55-56, 216-217]
- 2c. Released = no contact between the part and any robot geom (fingers, palm, wrist camera, arm); a touching
  finger blocks it. [T:1632-1642, 1654]

**Success**
- 3a. Met = pose ok, released, at rest (centre-of-mass linear speed <= 0.08 m/s, spin unchecked), not in a wrong
  seat (tip or centre inside another hole's mouth below top + 2 mm, or 2 mm down another pocket). Not latched.
  [T:1618-1630, 1653-1661]
- 3b. Decoy: the same position test, for task decoys in their listed seats and all clutter in the goals' seats
  (tray included). Position only, not latched: scores 0 and blocks success while true. [T:1669-1672, 2001-2004]
- 3c. `_low_in_tray`: underside below 0.052 m, so the tray test passes while held low over the tray. [T:1609-1616]
- 3d. Tray: bolt head centre, tip and centre inside the 95x222 mm inner rectangle, no measurements (Q = 1).
  "standing" adds head-down tilt <= 10 degrees. [T:1471-1473, 1565-1571]
- 3e. Ordered: `_first_met` latches the first step the geometric test alone passes, even in the gripper; a later
  goal passing first fails the episode permanently. [T:2173-2175, 1674-1679]
- 3f. Per step: physics, observation, evaluate, hold. Six consecutive good steps end the episode immediately; Q =
  minimum over those six. Arm motion is untested; a protective stop during the hold voids success. [T:2168-2183]

**Variation**
- 4a. Public: light azimuth +-35 degrees, elevation 55-78, intensity 0.85-1.15, 4800-6800 K, ambient 0.9-1.1; tints
  +-6 % (parts +-4 %); side cameras +-15 mm, +-1.5 degrees; 4 rooms; fixture +-40 mm, +-15 degrees; clutter 0-2.
  [P:3-12]
- 4b. Judged: 1 of each task's 4 repetitions uses "eval" (file not in the pack). Code caps: fixture +-60 mm, +-35
  degrees; side cameras +-50 mm; clutter 4. Eval-only: phrasings replacing the pool, unseen clutter parts, clutter
  0-6 mm from a task part. "nominal" (no variation) is internal only. [JP:41-43; V:135-142; T:1888-1892,
  1947-1948, 1969-1980]
- 4c. Never varied: mass, friction, servo, gripper, wrist camera, HOME start. Part poses and start states: task
  file only. [T:1864-1872, 1895]
- 4d. Legal spawn (base frame): x 0.334-0.95, y -0.561 to 0.279, within 1.05 m. x = 0.95 is the front safety plane;
  y = -0.561 is 39 mm inside the right one. Parts >= 10 mm apart; clutter (nuts, washers) >= 20 mm from everything
  and outside goal grasp zones. [T:180-194, 704-709, 1962, 1988]

**Cameras**
- 5a. 640x360 pinhole. Side fovy 54.9 degrees (fy 346.5 px). Wrist 61.1 degrees (fy 305 px), 0.11 m off the tool
  axis, tilted 22.5 degrees to the fingers, never jittered. [C:111-115; EM:75-85]
- 5b. Left at (1.03, 0.30), 0.19 m above the table, 6 degrees down. Right at (1.12, -0.20), 0.56 m above, 42 degrees
  down, aimed at the fixture. Provisional. [C:85-131]
- 5c. JPEG 90 by default (judged value unverified), 4:4:4, no noise. Images and proprio: same instant.
  [__main__.py:20; S:254-259; T:2280-2302]
- 5d. Table resolution, public spawn areas (arithmetic): right 1.7-2.6 mm/px; left 1.4-2.3 across but 4-11 along
  its view. 6 % of the legal spawn area (x >= 0.84, y <= -0.06) is outside both side frames.

**Goal**
- 6a. Rendered at reset on the same model (same fixture pose, lighting, camera jitter): start state with every goal
  part teleported to its seat, settled 80 substeps; arm HOME, gripper open; decoys and clutter unmoved.
  [T:1819-1826, 2111-2127]
- 6b. `goal_metadata` = {seed, variant, wrist_joint_pos, views{width, height, encoding, sha256}}: engine side only.
  The runner forwards `observation` alone; the policy never gets it or `simulator_state`. [T:2230-2231; EE:80-82;
  RE:326]

**Observation**
- 7a. schema_version, task_id (public id or "1"-"4"), instruction, goal{wrist, left, right}, images{same}, step,
  episode_id (random), proprio{joint_pos[6], joint_vel[6], gripper (measured), ee_pos[3], ee_quat[4] wxyz; palm,
  base frame}. Not sent: target, q_cmd, seed, variant, profile, success, contacts. [S:273-300; RE:326]

**Timing**
- 8a. 90 s = wall time of each HTTP request; the simulator is frozen meanwhile. Checked before and after each call;
  the crossing call's action is dropped; ends `act_budget_exceeded`, scored on the last state. [RE:41, 509-525,
  543-544, 597-608; PC:118-146; server.py:1-3]
- 8b. Warmup (practice code; judged worker absent): 3 untimed calls, identical body, episode_id "warmup-...",
  actions not executed. [PR:309-359]
- 8c. Chunk: validated whole, then one element per /step; stops on done; next observation only after the last
  element. [M:159-168; RE:648-706]
- 8d. `deadline_monotonic`: engine /step option to cut a chunk at a time; the shipped runner never sets it.
  [EE:106-133; RE:670-671]
- 8e. 90-minute cap: docs only. 24 x 90 s = 36 min of /act plus about 5 min of simulation; thinking cannot reach
  it. [RULES.md:207]

**Hazards**
- 9a. Fixture friction 0.4 overrides the parts' 1.2; 8 mm hole chamfers and 4 mm pocket lead-ins are real
  colliders. Contacts are soft (solref 0.01 s); reset settles 40 substeps; leaning bolts creep about 2 degrees per
  minute. [F:13-17, 58-64; T:136-138, 936, 2108-2109]
- 9b. Quality: full inside 25 % of each tolerance, linear to 0. Ideal: bolt off-axis 0.75 mm, tilt 2.5 degrees; nut
  centre 0.875 mm, yaw 3.7 degrees (M30). A bolt resting on the bore wall scores 0.44 (M16, M24) or 0.22 (M30); a
  nut on a pocket wall 0.38. M16 head sinks 4.1 mm into the chamfer (self-centring), M24 1.2, M30 0.
  [SC:45, 68-75; T:1428-1432, 1538-1594]
- 9c. Force, momentum, power are measured, never scored. A protective stop is scored on the state reached, under
  15. [A:12-22; T:2183-2190]
- 9d. The wrist camera housing collides; its lowest point is about 0.11 m above the fingertips, below the 0.115 m
  block top (derived). [EM:86-90, 191-197]

## Implications
1. **Think long, move few steps.** Only control steps count, /act time is free up to 90 s, and the simulator waits.
   Key episode state on episode_id so the three "warmup-" calls never pollute it. (8a, 8b, 8c, 3f)
2. **Limit the flange yourself** and budget a move as distance / 0.03 plus an 8 to 11 step tail. Start the descent
   or gripper inside the tail and trigger on measured ee_pos, because the arm trails the target by about 40 mm at
   cruise. (1c, 1d, 1e)
3. **Pre-shape the gripper during transit.** Opening is the slow direction, so arrive closed to part width plus a
   margin and open only a few mm to release. (2a)
4. **The episode ends 5 steps after the first clean release.** Hold the part until it sits inside the ideal band,
   let go without grazing it, then keep the arm still. A stop during the hold voids the run. (2c, 3a, 3f, 9c)
5. **Precision beats a few steps.** Q multiplies 5 + B, and B is about 36 to 43 at 60 to 100 steps, so a bolt left
   against the bore wall (Q 0.44) loses about 23 points. Seat under grip, centred to under 0.75 mm (nut 0.9 mm, yaw
   3.7 degrees); the M30 bolt and all nuts get no self-centring. (9a, 9b)
6. **Tray goals need no precision (Q = 1).** Carry low and release just above the tray floor. (3c, 3d)
7. **Keep clutter and decoys out of the tray and goal seats.** A clutter washer lying on the block over a goal hole
   mouth already counts. The decoy test is not latched: a decoy taken back out no longer blocks success. On ordered
   tasks keep a later part out of its seat region until the earlier one is in. (3a, 3b, 3e)
8. **Goal minus start image gives the targets on hidden tasks**, since only the goal parts differ. Use the right
   camera for metric work; the left is grazing. Public jitter shifts side images by up to about 16 px. (4a, 4b, 5b,
   5d, 6a)
9. **One repetition in four is eval.** Expect unseen wording, up to 4 clutter parts, unknown clutter shapes and
   clutter touching task parts. Dynamics never change, so a twin built from this engine matches. (4b, 4c)
10. **For the real arm, keep contact forces low and avoid target wind-up.** Force, momentum and power are free in
    sim but stop the real UR. Watch the wrist camera housing near the block, and parts near x = 0.95. (1a, 4d, 9c, 9d)

## Not verified
- Judged worker: not in the pack, so per-task restart, warmup shape, the 90-minute cap and judged JPEG quality
  come from docs or the practice path.
- Eval profile: the organisers' eval.json is absent; only the code caps are known. `tracks/D_eval/profiles/eval.json`
  is the team's own stand-in.
- Arm dynamics (1c, 1e): a 1-DOF arithmetic model with assumed inertias, not MuJoCo.
- Gripper stroke times (2a): taken from the organisers' XML comment.
- Cameras (5b, 5d): arithmetic on cell.json at nominal poses, occlusion ignored.
- Camera housing clearance (9d): derived from constants.

[CHECK] Run the twin once to confirm 1c, 1e, the gripper stroke steps in 2a, and 9d.
