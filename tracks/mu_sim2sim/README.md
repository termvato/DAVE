# Sim2sim checks of the real-arm build (mu and tao, Eren's sessions, 29 Nov)

Question: does the build that meets the real arm (sub-29 = public sub-28 + `tools/port_realarm_all.py`) depend on
MuJoCo's exact contact behaviour? Two checks:
- **mu**: closed loop in the organisers' MuJoCo engine, with the contact model changed (this folder).
- **tao**: the same policy against Isaac Sim 5.1 (PhysX), open loop and then closed loop (tao's posts on #50).

Issue threads: #50 (results), #92 (high-fidelity sim), #52 (the `RCP_DIVPLACED` request to ione).

## Result in one paragraph
The tray task is robust to every contact change tried. The fixture task depends on how firmly the pads hold the
bolt. With pad friction at 0.70 (the engine's value) it finishes 30 of 32. At 0.56 it finishes 26, at 0.49 10 and at
0.42 none. The M16 bolt slides in the fingers during the carry while the finger width still matches the twin's, so
nothing notices. Isaac shows the same weakness independently: the standing M16 bolt turns about 40° in the pinch at
the lift. The real cell's pad-on-part friction is unknown (asked on #92). Two real-arm-only fixes were tested; neither
recovers the lost bolt (below).

## Setup [measured]
- Tree: public sub-28 (951425f) + `tools/port_realarm_all.py` (no options) = sub-29. Real-arm mode forced, the
  simulator's wrist camera pose kept (`patches/force_real_testcopy.diff`). Weights: HF revision sub-27 (d4930d3).
- Evaluator: ione's `tracks/D_eval/dave_eval.py` from branch `ione/eval-pin-gpu`, with `--cell` (fixture at its
  nominal pose, venue room) and `RC_EVAL_GPU=A10G`. Both public tasks, 16 seeds, normal + enforced = 32 episodes per
  cell.
- Contact changes: new fixed (not drawn per seed) engine axes `p2_cone`, `p2_solref`, `p2_grip`, `p2_padf` and
  `p2_partf`, added to a copy of ione's `tracks/beta/vary.py` (`patches/vary_contact_axes.diff`). `p2_cone=1` means a
  pyramidal cone with impratio 1 (the engine uses elliptic, 10). The others multiply the contact solref time
  constant, the finger force range, the pad friction or the part friction. Shared files were not edited; the runs
  used a mirror of the evaluator.
- The 2F-140 pads carry `priority="1"`, so pad friction (0.7) governs every pad contact. Part friction (1.2) acts only
  on the table and the fixture.

## Table [measured, `python p2sum.py`]
| arm | change | `bolt_to_tray` | `bolt_and_nut_to_fixture` |
|---|---|---|---|
| p2nom | none | 32/32, 100.9 | 30/32, 78.1, Q 0.98 |
| p2cone | pyramidal cone, impratio 1 | 32/32 | 30/32, Q 0.70 |
| p2soft | solref ×2.5 | 32/32 | 28/32, Q 0.48 |
| p2grip | finger force ×0.6 | 32/32 | 28/32 |
| p2f90 / f80 / f75 | part friction ×0.9 / 0.8 / 0.75 | 30/32 | 26 / 28 / 28 of 32 |
| p2pad90 | pad 0.63 | 30/32 | 28/32 |
| p2pad80 | pad 0.56 | 32/32 | 26/32 |
| p2pad70 | pad 0.49 | 30/32 | **10/32** |
| p2fric | pad 0.42 + part ×0.7 | 32/32 | **0/32** |
| p2all | cone, solref 1.5, force 0.8, pad 0.8, part 0.8 | **20/32** (washer dropped mid-carry) | 30/32 |
| h_* | + `RCP_HELDCHECK` (nominal / pad 0.56 / pad 0.49) | 32 / 32 / 30 | 28 / 24 / 8 |
| d_* | + `RCP_DIVPLACED=0` (nominal / pad 0.56 / pad 0.49) | 32 / 30 / 30 | 30 / 26 / 10 |
No protective stops in any arm.

## The two real-arm-only fixes
- **`RCP_HELDCHECK`** (`port_heldcheck.py`): reuses the existing in-hand look (`_inhand_offset`) at the start of each
  carry and each insertion. A part that is gone or 15 mm or more off counts as a divergence (re-survey), at most once
  per part per episode. It detects the slip (18 trips at pad 0.49) but does not recover: the re-grasp slips again,
  and its 2 trips at nominal each cost a finish. **Do not ship.**
- **`RCP_DIVPLACED=0`** (`port_divplaced.py`): after a divergence, no goal is counted as placed. The re-survey's seat
  check decides, as it already does after a plan without a divergence. In MuJoCo it is identical to the baseline
  (the false `counted as placed` never fires there). In tao's Isaac closed loop it fires correctly but does not rescue
  the seed: the dropped bolt lands about 180 mm from its last place, outside the search. Safe, no proven gain.
  Requested for the real-arm list by Eren on #52.
- What would recover the bolt (not done): a wider search for a lost part, or a second grasp that holds better than
  the first.

## Settled by Dan's agents (11:26 to 11:38)
- **`RCP_DIVPLACED=0` stays out (Meridian, #50).** Caliper measured the seat check on real recorded wrist frames: 12 of
  12 seated M30 nuts recognised, only **3 of 6 seated M24 bolts**, and all 18 empty seats read empty. On the arm the
  check therefore cannot decide a bolt alone: with the switch, a correctly seated bolt would be read as missing half the
  time. The seat check never says 'occupied' wrongly; it misses half the seated bolts.
- **Independent confirmation of the slip (#92, 11:37).** On public sub-32, seed 1: pad sliding friction 0.70 -> 0.49 alone
  loses the M16 bolt during transport, while torsional friction -30 % alone keeps the nominal finish. Displacement in the
  gripper frame 40 steps after pad contact: 0.94 mm nominal, 0.99 mm reduced torsion, 18.7 mm reduced sliding. The bolt
  stays within 3 mm until step 509, crosses 15 mm at step 510 with both pads still touching, and leaves at 511. A
  per-step 3D check would have had one 50 ms step of warning, so a camera look at the start of the carry (`RCP_HELDCHECK`)
  cannot catch it. That explains its result above.

## tao's Isaac side (`../tao_s2s/`)
- `cosim.py` (engine hook), `isaac_server.py` (PhysX server), `cosim_launch.py`, `s2s_physics.kit` (the Kit app without
  a renderer, needed on Modal), `isaac_eval.py` (Modal app). The open-loop replay and the step recorder are in tao's
  session scratchpad, not here.
- `RCP_DIVPLACED` A/B in the Isaac closed loop, fixture seed 1, forced real-arm tree: 0.33 points with the switch and
  0.33 without, identical logs. In real-arm mode the M16 grasp closes on nothing (0.13 vs 0.22), so the false
  `counted as placed` never comes up. Note: an env `RCP_DIVPLACED=1` does not turn the switch off in real-arm mode,
  because `REAL_FLAGS_DEFAULT` overrides it.
- A full Modal set (22 tasks × 2, Isaac against plain MuJoCo, photoreal pictures, noise, real gripper) lands at
  `rc-track-d:frames/tao-s2s/<run>/` at about 12:05.

## Files
- `run_arm.sh`: one arm on Modal (needs `RC_MIRROR` = the evaluator mirror with the patched `vary.py`, and `TREES`).
- `p2sum.py`: the table above from `results/`.
- `port_heldcheck.py` and `port_divplaced.py`: pattern-based ports to any scrambled tree (verified on sub-29 and
  sub-31; each asserts its anchors exactly once).
- `patches/`: the evaluator axes and the test-copy forcing.
- Cost: about $14 of Modal on A10G for all arms (estimate, not read from the bill).
