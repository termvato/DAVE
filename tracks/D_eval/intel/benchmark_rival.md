# Rival comparison: tng4480 / kestrel-loop vs our sub-05 (reading only, Sat 28 Nov ~15:10)

## Status: no measured benchmark

- The planned run of their policy through `dave_eval.py` was stopped by the lead. Their GitHub repo has no top-level
  licence: only the vendored `ghost/perception/` part (w3joe) is Apache-2.0 and the detector weights are AGPL-3.0.
  Their own code (policy, teacher, planner, kinematics) has no licence grant, so default copyright: no permission to
  run it. Running external code was also flagged by our security check.
- What happened: one launch at ~15:02 local, aborted by PID after about 2 minutes, before any task finished. No
  result file was written. The Modal app (ap-iTnsjX5ysTy7eoFMQDpuam) shows as stopped. The uploaded copy
  `builds/rival-kestrel` was deleted from the `rc-track-d` volume, and the local clone and weights were deleted from
  the scratchpad. Nothing of theirs is in our repo.
- So there are NO per-task or per-group numbers for them. Everything below comes from reading their public README,
  file layout and the behaviour of their teacher, written in words. Treat it as leads to test on our own code,
  not as measurements.

## Score context (known numbers only)

- Our judged sub-04 (leaderboard 31.06): bolt_to_tray 103.52, bolt_and_nut 64.38, hidden ids 1-4: 19.61 / 3.67 /
  24.79 / 5.63 [read: runs/feed.log 14:44]. Weighted total about 248 points.
- 55.47 needs about 444 weighted points [read: rivals.md]. Even if their public tasks were perfect (~210), about
  235 of their points must come from hidden tasks, i.e. a hidden mean around 39 against our 13.4 [inference].
  **Most of the gap is on hidden tasks (~150 weighted points), then bolt+nut quality (~40)** [inference]. That
  55.47 is theirs is itself an inference (rivals.md, rank 1 of candidates).
- sub-05 (Track C build 3) claims hidden-like 36/48 on our packs [read: tag message]; Track D's sub-05 gate is the
  number to put next to the leaderboard.

## What their stack does differently (behaviour, from reading)

Their policy is a scripted teacher on top of camera perception: classical multi-view vision (w3joe) plus a learned
YOLO11s-pose part detector (20 MB, trained on renders of the two public tasks) that gives identity and size. A rule
planner turns the instruction into goals. No learned policy and no VLM at judge time.

1. **Retries driven by a seat check, up to 6 per goal.** Before every attempt it asks "is this goal already met?",
   and after each placement it backs off, takes a deliberate look from the wrist above the seat, then checks again.
   When the part is hidden from the cameras it trusts its own record of a placement it made. Ours: up to 3 attempts per
   goal, retried mainly when a skill raises an error [inference from a scan of function names, not a full read].
2. **Pose class decides the skill, and failure escalates.** A nut on its edge is tipped flat with a push. A
   standing bolt bound for a hole is pushed over first. A tilted bolt that has failed twice is pushed over too. Grasp
   choice depends on the destination: hex head for a hole (so it is released closer to the seat), near the tip when
   the bolt must end up standing, coaxial for a standing bolt going to the tray, a side grasp for leaning bolts.
3. **A missed nut grasp counts as evidence.** If the grasp misses and the cameras could have mistaken an edge-on nut
   for a flat one, it pushes at edge height: that tips the nut if it really was on edge, and passes over it if it
   was flat.
4. **Grasp verified twice.** Once after closing and again after lifting ("dropped on lift" leads to a re-plan from
   the live state).
5. **It places the part, not the gripper.** The in-hand part pose is measured right after the grasp and again during
   the carry. If the bolt turned in the hand, it re-plans the heading. Before descending, it servos the measured part
   over the seat (for a bolt, the TIP is the reference point), and builds up an XY correction for sag and slip.
6. **Contact-aware insertion from proprio only.** The descent is compliant: it follows the wrist when a chamfer pushes
   it sideways (a small admittance term, capped at a few mm). It detects a stall when the live wrist lags the
   command. On a stall it backs up about 3 mm and tries offsets on rings around the axis (bolt about 1.2 and 2.4 mm,
   6 angles each; nut 2 and 4 mm, then yaw plus or minus 12 and 24 deg; washer on a shank 1.5 and 3 mm). With camera
   estimates it only lets go of a bolt once the tip is about 2 cm into the bore, so a bolt jammed shallow does not
   tip over.
7. **Nut yaw goes to the nearest flat** (period 60 deg), then lower to the top face, then a watched descent to the
   floor.
8. **Washer on a standing bolt:** hover and look at the base bolt first, follow the shank's XY during the descent,
   and use ring offsets when it stalls on the shank tip. A washer over a hole is a plain centred flat placement.
9. **Ordering:** when the order is not stated, holes first, then pockets, then the tray (so a nut in place never
   blocks a bolt). A part stacked "on" another part goes after its base. Stated order is kept.
10. **Speed profile:** about 0.55 m/s in free space, 0.20 near parts and 0.06 for the final descent. The carry runs
    at 0.55 of the joint step limits (0.45 with a bolt in the hand, because heavy bolts slip), at a 0.30 m transit
    height. It parks high when done.
11. **Robustness at the call boundary:** a bad estimate (NaN pose, a part vanishing) drops the hand frame, holds 5
    steps and retries the goal once more instead of ending the episode.

## Where we likely lose points, and the idea to fix it (ranked)

Ranked by expected weighted points (hidden counts 1.5x). Each idea needs a measured A/B on our dev and blind sets
before it ships.

1. **Hidden ids 2 and 4 (3.67, 5.63): two-part and nut tasks** [inference on which ids those are].
   - B/skills: a seat check before each attempt and a look-then-check after each release, with up to 5-6
     attempts while the step budget lasts, instead of retrying only on errors. Re-plan from the live state after
     every attempt.
   - C: a wrist-view "verify" pose above the seat after each release, feeding that seat check.
2. **Insertion stalls (bolt to hole, nut to pocket).** Skills: watch for a stall (live wrist vs command lag), then
   back up 3 mm and search on rings of about 1-2.5 mm (bolt) and 2-4 mm (nut). For a nut, try yaw plus or minus 12
   and 24 deg next. Add a small compliant term during the last centimetres. With camera estimates, do not release a
   bolt until the tip is well inside the bore.
3. **bolt+nut precision (64.38; Q limited by bolt_m16x50 / nut_m30 position).** B: servo the measured PART (the bolt
   tip) over the seat just before descending, and re-measure the in-hand pose after the carry. Skills report that
   place_nut already targets the part pose (15:03 feed), so focus on the bolt and on the re-measure after the carry.
4. **Pose-class escalation.** Skills: after 2 failed grasps of a tilted bolt, push it over and treat it as lying. A
   standing bolt bound for a hole: push it over first. A missed grasp of a nut that might be on edge: push at edge
   height. Choose the grasp point by destination (head for a hole, near the tip for "standing").
5. **Ordering rule for unordered multi-part goals** (B/C planner): holes, then pockets, then tray, and stacked parts
   after their base. This is cheap to check against our parser on the blind set.
6. **Perception identity and size** (C): their learned detector gives identity and size as a second source next to
   classical vision. Our equivalent is segnet plus geometry. Track C to check, on blind tasks with mixed sizes,
   whether wrong-size picks are a measurable failure stage in fail_mine output before investing.
7. **Speed after success** (B): carry speed lowered with a heavy bolt in the hand. Only matters once tasks finish.
   The log2 time term is worth a few points per task. Also watch TCP over 150 N (our 2/8): slower carries with heavy
   parts help both.
8. **Exception tolerance** (all): on a bad estimate, hold, re-look and retry the goal instead of ending it.

Skip for now: copying their detector approach wholesale (AGPL weights, and it was trained on public-task renders
only), any use of their code.
