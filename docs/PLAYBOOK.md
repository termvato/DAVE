# Real-robot playbook: what three top teams did to get a sim policy onto a real arm

Written 4 December 2026, after Reality Check (London, 28 to 29 November 2026). It compares the real-arm code of the
three teams that reached the real-arm final:

- **Stephen's children** (`ZidongChen25/CAP`, 97.39 in simulation, a perfect real-arm run).
- **botanical mews** (`krishnanefx/reality-check-hack-2026`, 99.21 in simulation).
- **DAVE** (us: `termvato/dave-policy`, tag `sub-35`, 97.57 in simulation, third on the real arm).

The real-arm final was one run per public task, the fixture fixed at its nominal pose, ranked by mean real score.
With so few runs, a single failure costs far more than any speed gain, which is why everything below trades speed
for certainty.

Labels: **[measured]** we checked it ourselves in code, data or a run; **[reported]** the named team states it in
its repo and we did not rerun it; **[inferred]** our reading, not tested.

## The playbook

### Knowing you are on the real arm

1. **Decide which way detection should fail, and make that the safe way.**
   - botanical mews run in real-cell mode unless at least two cameras vote "simulation" with confidence above 0.95;
     every sim-only speed-up needs positive proof of simulation (`datagen/expert.py`, `_public_sim_here`).
     [measured, code read]
   - DAVE did the opposite: speed-ups on by default, off only when the real arm is detected
     (`rcpolicy/agent.py:122`, `REAL_FLAGS_DEFAULT`). A missed detection leaves every speed-up on. [measured, code read]
   - Stephen's children also default to simulation, but require three checks to agree before entering real mode (2).
2. **Use several independent signals, not one.**
   - Stephen's children: (a) the top of both side images shows fine background texture (the workshop; simulator
     backgrounds are smooth), (b) the fixture solved from the left and right cameras agrees within 10 mm and 2°,
     (c) the calibrated wrist camera fits the fixture better than the simulator's camera model
     (`policy13/real_camera.py`, `identify_rig`). [measured, code read]
   - botanical mews: a small image classifier (MobileNetV3) trained on real recordings and on their renders. Their
     first rule misread real as sim in 646 of 2,250 perturbed real frames; the shipped rule in 0 of 2,250, and read
     0 of 1,536 sim starts as real. [reported]
   - DAVE: step-0 gripper reading between 0.5 and 0.9, or joint readings that differ from the simulator's start by
     between 3 µrad and 0.05 rad (`rcpolicy/agent.py:154-160`). On the organisers' 90 real recordings at least one
     of the two fires on every episode. [measured, 4 Dec] But a later check can switch the real camera off if the
     fixture reads more than 6 cm from nominal (`rcpolicy/perception.py:662`). [measured, code read]
3. **Log the decision and its evidence at step 0**, so the real run can be audited afterwards. All three teams print
   it. [measured, code read]

### Seeing correctly

4. **Calibrate every camera from recorded joint states: pose, intrinsics and table height.** The simulator's camera
   models were several centimetres off on the real cell:

   | Camera | Stephen's children's fit vs simulator | Our own fit |
   |---|---|---|
   | Left | 35.5 mm, 0.60° | 40 mm, 1.6° |
   | Right | 48.4 mm, 0.79° | 61 mm, 0.9° |
   | Wrist | 26.3 mm, 0.47°, own focal length and centre | about 5 cm (botanical mews' estimate); Aymeric's fit |
   | Table surface | 4.75 mm off the nominal plane | not measured |

   Their numbers [measured, our script on their files]; ours [measured, `docs/research/research_sim_vs_real_20261128.md`].
   With our wrist fit, parts read -0.6 / +1.5 mm from where the arm picked them, against +16.1 / +8.0 mm before.
   [measured, `dataset_check/WRIST_CAMERA.md`]
5. **Locate fixed objects with the fixed cameras, not the moving wrist camera.**
   - Stephen's children solve the fixture from the two calibrated side cameras as a stereo pair. [measured, code read]
   - botanical mews take the fixture at its nominal pose, calibrate each side camera against it (6 degrees of freedom
     plus focal scale) and read parts from the side views only, with no wrist refinement. [measured, code read]
   - DAVE in sub-35: side cameras switched off on the real arm (`RCP_SIDECAM=0` in `REAL_FLAGS_DEFAULT`); the fixture
     is taken at nominal or at the recorded offset (-21, -2) mm, and parts come from the calibrated wrist camera
     (`rcpolicy/perception.py:638-672`). [measured, code read]
6. **Use an image only when the arm is still.** Stephen's children wait for two still encoder readings before any
   image is used (`policy13/entry.py`, `camera_settle`). That removes the one-frame image lag and motion blur at
   once. We modelled the lag instead (`RCP_LAGTOL=2`). [measured, code read]
7. **Measure the part when unsure.** Stephen's children measure the hex edges of a nut in the calibrated image when
   two views disagree on M30 vs M36, then confirm with the gripper width after the grasp. botanical mews found the real
   parts read one size too big and pin the public task's known parts. [measured, code read; size bias reported]

### Moving safely

8. **Close the loop every step on hardware.**
   - Stephen's children send one command per step on the real arm (16 in simulation) and shrink each command
     (0.007 to 0.016 rad) as the arm falls behind it. [measured, code read]
   - DAVE and botanical mews kept up to 16 moves per call on the real arm (DAVE: 4 near contact,
     `rcpolicy/agent.py:1511-1513`). [measured, code read]
   - Principle [inferred]: compress control (long chunks) in free space, little near contact, and tighten the loop
     only as far as the feedback is fresh.
9. **Predict speed with a model of the real controller and cap well under the protective stop (0.6 m/s).**
   Stephen's children simulate UR's servo (published gains, torque limits, 100 ms target filter) one chunk ahead and
   cap the flange at 0.44 m/s on hardware; botanical mews cap every delta at 0.45 m/s (`policy/safety.py`).
   [measured, code read]
10. **Detect jams and back off in small steps, with a retry cap.** Stephen's children treat a large gap between
    commanded and measured joints as a jam, step back 0.009 rad at a time, and retreat at most twice.
    [measured, code read]
11. **Map the gripper's real scale.** The real 2F-140 reports opening on a different scale (closed on nothing 0.009
    real vs 0.07 sim). botanical mews map both the command and the reading; with real-scale readings emulated, the
    old code finished 0 of 13 fixture runs and the mapped code 13 of 13. [reported] We rescale readings at grasp
    checks (`RCP_REALGRIP=1`, `rcpolicy/gripper.py`). [measured, code read]
12. **Turn off every sim-tuned shortcut on hardware, and write the list down.** All three teams do this: about 30
    real-mode branches at Stephen's children; DAVE's list is `REAL_FLAGS_DEFAULT` (`rcpolicy/agent.py:122`).
    [measured, code read] Wrap each real-only guard so an error falls back to the plain plan instead of ending the
    run (botanical mews). [measured, code read]

### Testing before the real run

13. **Build your own judge first and forecast your score.** Ours forecast 97.57 and the judge gave 97.57.
    [measured, `docs/AGENT_HARNESS.md`]
14. **Rehearse real-arm quirks in simulation:** late readings, slow fingers, fixture offset, real gripper scale.
    Ours: fixture 21 mm closer, 0 of 8 → 6 of 8; fingers about 3 times slower, 1 of 16 → 16 of 16; one-frame-late
    pictures, 5 of 24 → 22 of 24. [measured, `README.md`]
15. **Gate every submission with a forced-real run.** botanical mews ran each candidate in forced real mode on the
    judge's GPU type, in the real-cell room, with the protective stop enforced; the public tasks had to finish and
    match the previous build. [reported]
16. **Use real recordings to measure, not to train.** We used the organisers' 90 recordings to fit cameras and the
    fixture offset (fixture seen within 10 mm: 0 of 80 → 75 of 80 frames). [measured]
17. **Treat smooth motion as a reliability metric.** Log tracking error (commanded minus measured joints) and its
    oscillation near contact, in rehearsal and on the real run. [inferred: none of the three repos logs it]

## Open questions from our real run

Vato watched our real run: a bolt was dropped into the tray from a height, and a bolt wiggled near its seat.
What the code says, before any real-run logs:

- **The drop is intended.** On the real arm the tray release is raised by 2 cm (`RCP_TRAYDROP=0.02`, applied in
  `rcpolicy/bexpert/experts.py:369`) on top of the 12 mm drop used in simulation. [measured, code read]
- **The wiggle has two candidate causes.** [inferred]
  1. Planned search motions: on contact the bolt insertion (`guarded_seat`, `rcpolicy/bexpert/skills.py:251`)
     probes rings 2 to 10 mm out and makes up to three small centring moves; nut seating also rotates the nut by up
     to ±0.08 rad (`hex_wiggle`). These are planned in the twin and replayed open-loop, so if the twin met an edge
     the real arm replays the probes.
  2. Lag: corrections against a late reading overshoot, made worse by 16-move open-loop chunks.
- **Was real mode on for the whole run?** On the 90 recordings our detection fires every time [measured], but the
  final's runner may report the gripper differently, and the 6 cm fixture check can switch the real camera off
  mid-run. The policy log of the real run would settle all three questions.

## Sources

- Stephen's children: `policy13/real_camera.py`, `policy13/entry.py`, `policy13/motion.py`,
  `policy13/vision_perceiver.py`, `policy13/planner.py`, `policy13/data/`, `docs/DESIGN.md`.
- botanical mews: `README.md`, `policy/perception/estimator.py` (`_detect_real`, `_estimate_real`),
  `policy/scripted_policy.py`, `datagen/expert.py`, `policy/safety.py`.
- DAVE: readable source of `sub-35` (`rcpolicy/agent.py`, `rcpolicy/perception.py`, `rcpolicy/robot.py`,
  `rcpolicy/bexpert/`), `dataset_check/`, `docs/research/research_sim_vs_real_20261128.md`.
