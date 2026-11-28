# 17: Code as policy on the Isaac stand-in (27-28 Nov 2026, night)

Owner: code-as-policy agent. Rehearsal only: stand-in task (UR10e + 2F-140, 30 mm square part into a pocket with 3 mm
clearance per side), synthetic data, trained weights deleted at the end, Modal volume deleted, nothing pushed.
Tags: [measured] = run by me tonight; [inference] = my reasoning, not tested.

## 0. Bottom line

The question: can a hand-written controller that sees only one wrist camera image, the joint state and the gripper
opening (no sim state) pick and seat the part about as reliably as the privileged expert? Yes, on this stand-in. The
controller is a small learned perception net plus scripted skills.

- **Closed loop, the 160 logged initial states the data-mix ACT evals use** (110 in range, 25 parts and 25 fixtures
  outside the training ranges) [measured]:

  | Controller | What it sees | Success | Wilson 95 % | Median time to success | p90 |
  |---|---|---|---|---|---|
  | Privileged expert (standin_gen.py logic, no noise) | sim state | **160/160** | 97.7 to 100 % | **7.95 s** | 8.55 s |
  | Same code-as-policy controller, perfect estimates (`cap_priv`) | sim state | 160/160 | 97.7 to 100 % | 8.72 s | 10.15 s |
  | **Code as policy v2** (perception net) | wrist RGB + joints + gripper | **155/160** | **92.9 to 98.7 %** | **9.0 s** | 10.4 s |
  | Code as policy v1 (before two fixes, section 4) | same | 151/160 | 89.7 to 97.0 % | 9.4 s | 12.3 s |
  | v1 with the in-hand offset assumed instead of seen | same | 137/160 | 79.4 to 90.2 % | 9.1 s | 10.4 s |
  | v2, camera rotated up to +-2 deg per axis (training saw +-1 deg) | same | 135/160 | 78.0 to 89.2 % | 8.85 s | 10.3 s |
  | ACT, best data-mix arm (16_datamix_prelim 1.3: A2R, 40k steps, 1.03 A10G GPU-h, 3 cameras) | 3 cameras + joints | 2/160 | 0 to 4 % | 7.4 s | |

- **Outside the training ranges**, v2 got 25/25 for the out-of-range part and 24/25 for the out-of-range fixture
  [measured]. The perception works in the gripper frame, so once the arm hovers over an object the view looks the
  same wherever the object is [inference].
- **Perception error on held-out images** (another seed, so other camera poses and other states) [measured]:
  - Part held in the hand: 0.5 mm median xy error.
  - Pocket seen from 0.15 to 0.30 m: 1.3 to 1.5 mm median, about 3 mm at p90.
  - Coarse estimates from the home view, at 0.5 to 0.7 m: 5 to 6 mm median.
  - Closed loop, the error at the moment the controller froze its estimate: pocket 1.1 mm median (1.9 mm p90), part
    1.5 mm median (3.3 mm p90).
- **Cost** [measured]:
  - Data generation: 7.7 min of local Isaac time for 82,500 labelled wrist images.
  - Training: 4.3 min on one Modal H100 (0.07 GPU-h, about $0.35 with CPU and memory).
  - Eval: 4.3 min per 160-state run on the laptop.
  - Perception per /act call (one 640x480 JPEG): 10.8 ms on the laptop CPU, 5.2 ms on the 4070.
- **Speed**: 9.0 s median against the expert's 7.95 s. About 0.8 s of the gap is the extra look at the pocket before
  the grasp (the controller with perfect estimates already takes 8.7 s) [measured]. Speeds are code constants, so they
  can be tuned up to the 0.05 rad/step joint clip [inference].
- **What did not work**:
  1. Retries never rescued a failed first insert: 0 of 4 in v2, 0 of 6 in v1. The part sits tilted on the rim and the
     re-grasp from there fails [measured].
  2. The cylinder variant (the hidden-task proxy) could not be measured. The stand-in's cylinder physics is broken:
     the PRIVILEGED expert gets 9/160 on it, with parts thrown off the table [measured]. This is a stand-in physics
     problem (never run before tonight), not a controller result.
  3. A camera rotated beyond the trained range costs 20 points (155 to 135/160). The failures cluster on a few camera
     poses: env slot 30 failed all 5 of its states, slot 22 failed 4 of 5 [measured]. A calibration offset, not noise.

## 1. What was built (all in `isaac_standin/cap/`)

| File | What |
|---|---|
| `cap_standin.py` | One Isaac script, three uses. The scene, physics, privileged expert and `seated()` are copied from `../standin_gen.py`, which runs at import so cannot be imported; it was not modified. Contents: wrist camera only (224 px, same mount, same +-5 mm per-env jitter draws as standin_gen for the same seed, plus optional rotation jitter); the code-as-policy controller; `--mode gen` (labelled image generation); `--mode eval` (closed loop on a bank with `--ctrl expert / cap_priv / cap`, per-episode success, time, failure type, retries, estimate errors at freeze, verify false positives and negatives) |
| `cap_net.py` | Perception net: ResNet-18 (ImageNet init) to 7x7 features, 1x1 conv to 64 channels, flatten (keeps the spatial layout), MLP. Extra inputs: TCP height (forward kinematics) and gripper opening. Outputs: part visible, part xyz and yaw (cos 4psi, sin 4psi) in the gripper frame, the same for the pocket, seated, in hand. 13.1 M parameters |
| `modal_cap_train.py` | Modal H100 trainer. Decodes all JPEGs into GPU memory (11 GB uint8), applies brightness, contrast, colour-shift and noise augmentation on the GPU, 20 epochs, AdamW 5e-4 one-cycle, fp32 with TF32, batch 256. Evaluates on held-out seeds and returns the weights and per-image predictions |
| `cap_analyze.py` | `perc`: held-out error tables by distance and phase. `loop`: Wilson 95 %, failure types, times, estimate errors |
| `gen_percep.sh`, `eval_bank.sh`, `eval_all.sh` | The exact runs below |
| `run_when_free.sh` | Waits until no other Isaac or policy-server process exists and the GPU is below 85 C (shared laptop) |
| `bank_eval160.json` | Copy of `data/datamix/bank_eval160.json` (seed 777, 32 envs x 5 batches), so the states are identical to the ACT evals |
| `results/` | Every eval JSON, held-out perception metrics, training summary, `closed_loop_summary.json`, a wrist-view contact sheet of env 0 (`sheet_cap_env0.png`) |

### The controller (vectorised torch state machine, 20 Hz, joint deltas clipped to +-0.05 rad)

Phases:
1. **view0**: hold 3 steps at the start pose and take coarse estimates of the part and the pocket from the wrist
   image.
2. **go_pocket**, then **look_pocket**: hover 14 cm above the pocket, average the estimates for at least 6 frames,
   then freeze the pocket pose in the world frame. The pocket does not move, and forward kinematics is exact.
3. **go_part**, then **look_part**: hover 10 cm above the part, re-estimating every frame (visual servoing).
4. **descend**: open loop to the frozen grasp point.
5. **close**, **lift**, then **transit**: move above the place point. During **pause**, the in-hand offset is
   measured by the net: the part's position and yaw relative to the gripper.
6. **insert**, **release**, **retreat**.
7. **verify**: 4 frames of the net's "seated" output. If it says not seated, re-grasp the part from where it lies
   (up to 3 retries). **home**.

Recovery:
- Empty close (finger above 0.755 rad) or a drop (the gripper closes fully while carrying): rise and re-look.
- Part not seen during a look: go home and look again.

Estimates are fused in the world frame: TCP pose from forward kinematics, plus the net's gripper-frame prediction. A
running mean is used, which becomes an EMA (alpha >= 0.25) after 4 frames. Grasp and place logic is the expert's:
grasp yaw snapped to 90 deg symmetry, release above the floor, yaw correction of the in-hand offset.

v2 settings (section 4):
- Release 7 mm above the pocket floor (the expert uses 4 mm).
- Table-plane prior: the part's z snaps to "standing on the table" when within 12 mm; the fixture floor snaps to its
  known height when within 8 mm; the grasp never goes below the table clearance.

What the controller is allowed to know [inference, a design choice]:
- The table plane, the part's dimensions and symmetry, and the fixture floor height. It would know these from the
  task's CAD or a one-time calibration.
- It never reads part or pocket poses from the sim.

### Perception data: the controller drives itself with privileged estimates plus injected errors

`--mode gen` runs the same controller, but its estimates are the true poses plus errors drawn per phase:
- Coarse phases: 15 mm xy, 4 mm z, 8 deg yaw.
- Fine phases: 1.5 mm and 2 deg.
- At the insert, the pocket gets 1 mm, except in 15 % of episodes, which get 5 to 9 mm. These produce failed
  inserts, so the "seated" head sees negatives and the recovery views exist.
- Hover heights vary per episode (part 7 to 14 cm, pocket 11 to 18 cm).

So the camera visits the states the real controller visits, including offsets and failures. Labels are recorded every
2nd step (every step in view0), with JPEG at quality 90 (the real contract sends JPEG):
- Part and pocket pose in the gripper frame.
- Visibility, computed by projecting into the actual camera.
- seated, in hand, camera-to-target distance.

Wrist camera jitter: +-5 mm (as standin_gen), plus +-1 deg rotation per axis. The jitter is fixed per env slot, so 64
envs give 64 camera poses per launch.

| Launch | Use | Envs x batches | Controller success | Images | Wall |
|---|---|---|---|---|---|
| seed 101, 102, 103 | train | 64 x 3 each | 157, 163, 158 of 192 (the failures are mostly the deliberate bad inserts) | 74,196 | 3 x 2.2 min |
| seed 909 | held-out test | 64 x 1 | 55/64 | 8,309 | 0.9 min |

40 s of sim per 64-env batch of up to 400 steps (20 s episodes); about 10,700 labelled images per minute; 481 MB of
JPEG [measured].

### Commands (project root)

```bash
# 1. labelled wrist images (each launch waits for a free, cool GPU)
bash isaac_standin/cap/gen_percep.sh "101 102 103 909" 3
# 2. train on Modal (H100), test on seed 909; weights -> data/cap/capnet.pt, metrics -> isaac_standin/cap/results/
env -u PYTHONPATH .venv/bin/modal volume put rc-cap data/cap/percep /percep
env -u PYTHONPATH .venv/bin/modal run isaac_standin/cap/modal_cap_train.py --test-seeds 909 --epochs 20 --out data/cap/capnet.pt
env -u PYTHONPATH .venv/bin/python isaac_standin/cap/cap_analyze.py perc data/cap/capnet_testpreds.npz
# 3. closed loop on the 160-state bank
bash isaac_standin/cap/eval_bank.sh expert --ctrl expert
bash isaac_standin/cap/eval_bank.sh cap_priv_v2 --ctrl cap_priv
bash isaac_standin/cap/eval_bank.sh cap_v2 --ctrl cap --weights data/cap/capnet.pt
bash isaac_standin/cap/eval_bank.sh cap_v2_rot2 --ctrl cap --weights data/cap/capnet.pt --cam_rot_jitter_deg 2.0
#    v1 = --z_prior 0 --release_gap 0.004 (and no release timeout, which is not a flag); nominal in-hand = --inhand nominal
env -u PYTHONPATH .venv/bin/python isaac_standin/cap/cap_analyze.py loop isaac_standin/cap/results/eval_*.json
# 4. clean up
env -u PYTHONPATH .venv/bin/modal volume delete rc-cap --yes; rm -f data/cap/capnet.pt
```

## 2. Perception error, held-out launch (seed 909: unseen camera poses and states, 8,309 images) [measured]

Positions in the gripper frame. Error = |predicted - true|. xy in mm, yaw in deg (mod 90).

| Target, slice | n | xy median | xy p90 | z median | yaw median | yaw p90 |
|---|---|---|---|---|---|---|
| Part, all visible | 7,395 | 0.8 | 3.9 | 0.8 | 0.87 | 2.66 |
| Part on the table, camera 0.15 to 0.20 m | 1,579 | 0.6 | 1.4 | 0.5 | 0.78 | 1.87 |
| Part on the table, 0.20 to 0.25 m | 361 | 1.1 | 2.7 | 1.9 | 1.1 | 2.51 |
| Part on the table, 0.25 to 0.30 m | 819 | 1.8 | 4.0 | 2.5 | 1.09 | 2.84 |
| Part on the table, 0.30 to 0.40 m | 412 | 2.7 | 7.7 | 3.4 | 1.66 | 4.34 |
| Part on the table, 0.40 to 0.50 m | 149 | 6.1 | 33.2 | 4.5 | 2.28 | 10.1 |
| Part on the table, 0.50 to 0.70 m (home view) | 611 | 5.3 | 11.0 | 3.2 | 1.96 | 4.78 |
| Part in the hand | 3,464 | **0.5** | 1.9 | 0.6 | 0.71 | 2.15 |
| Pocket, all visible | 5,454 | 1.7 | 5.6 | 1.2 | 0.68 | 1.69 |
| Pocket, 0.15 to 0.20 m | 1,067 | 1.3 | 3.1 | 0.4 | 0.61 | 1.43 |
| Pocket, 0.20 to 0.25 m | 1,013 | 1.4 | 2.9 | 0.9 | 0.65 | 1.46 |
| Pocket, 0.25 to 0.30 m (hover look) | 1,507 | 1.5 | 3.3 | 1.2 | 0.60 | 1.48 |
| Pocket, 0.30 to 0.40 m | 984 | 2.4 | 5.7 | 2.1 | 0.75 | 2.0 |
| Pocket, 0.40 to 0.50 m | 245 | 5.0 | 12.4 | 4.0 | 1.05 | 2.91 |
| Pocket, 0.50 to 0.70 m (home view) | 638 | 5.5 | 12.3 | 3.6 | 0.92 | 2.32 |
| Pocket during insert/release (part in hand, partly occluding) | 2,095 | 1.3 | 2.9 | 0.6 | 0.59 | 1.42 |

Classification on the same images:
- Visibility: 99.7 % for the part, 99.8 % for the pocket.
- "Seated" on retreat/verify frames: 98.5 % (7 false positives, 0 false negatives, of 455). The controller averages 4
  frames; closed loop it made 1 false positive in 160 episodes.
- "In hand": 99.0 % overall.

Error grows with distance, roughly linearly up to 0.4 m, so the controller only trusts estimates frozen at hover
range. That is why it looks at the pocket before grasping [measured shape, inference on the reason].

Training [measured]: 74,196 images, 20 epochs, H100.
- Time: 13.6 s per epoch at about 5,400 images/s with augmentation; 210 s training, 36 s loading.
- Loss: the sum of the part and pocket position errors fell from 7.0 cm to 0.38 cm.

## 3. Closed loop on the 160-state bank [measured]

Success means `seated()` (xy within 5 mm, z within 4 mm, tilt under 8 deg) with the fingers released. Time is the
first step where that holds, the same definition as `standin_gen.py run_eval` and the ACT evals. All runs: 32 envs,
up to 500 steps (25 s), no action noise.

| Run | All | In range | Part out of range | Fixture out of range | Failure types | Episodes with a retry | Final xy (successes, median) |
|---|---|---|---|---|---|---|---|
| expert | 160/160, 7.95 s | 110/110 | 25/25 | 25/25 | none | 0 | 2.6 mm |
| cap_priv v2 | 160/160, 8.72 s | 110/110 | 25/25 | 25/25 | none | 0 | 2.9 mm |
| **cap v2** | **155/160**, 9.0 s | 106/110 | 25/25 | 24/25 | 3 insert_fail, 1 drop, 1 timeout_holding | 4 (0 rescued) | 2.9 mm |
| cap v1 | 151/160, 9.4 s | 106/110 | 23/25 | 22/25 | 6 timeout_holding, 2 insert_fail, 1 drop | 6 (0 rescued) | 2.0 mm |
| cap v1, nominal in-hand | 137/160, 9.1 s | 97/110 | 19/25 | 21/25 | 17 timeout_holding, 5 insert_fail, 1 drop | 24 | 2.1 mm |
| cap v2, camera +-2 deg | 135/160, 8.85 s | 98/110 | 19/25 | 18/25 | 13 insert_fail, 11 timeout_holding, 1 drop | 24 | 2.9 mm |
| expert, cylinder | 9/160 | | | | 103 drop, 46 insert_fail | | |
| cap_priv v2, cylinder | 0/160 | | | | 141 drop, 18 insert_fail | | |

The cap v2 failures, one by one:
- 3 states: the first insert landed on the rim (pocket estimate off by 3.2 and 4.5 mm in two of them). The re-grasp
  from the rim then failed 3 times.
- 1 out-of-range fixture: the pocket was estimated 239 mm away, with a 12 deg yaw error. The net locked onto the
  wrong thing from the home view, and the verify said "seated" (the only false positive).
- 1 timeout while still holding.

Every success happened on the first attempt.

Pairing: every run used the same 160 bank states. The expert solved all of them, so every cap failure is a state the
expert solved.

## 4. What broke and how it was fixed

1. **The arm drifted about 3 cm while the gripper closed** [measured in the smoke run].
   - Cause: the copied expert's "hold" re-targets the MEASURED joints every step, so contact forces push the arm
     with no restoring force.
   - Fix: holds latch the joint command. This is also what the real contract does: `joint_delta` is added to the
     joint COMMAND, so a zero delta keeps the command where it was.
   - [inference] The privileged expert hides this drift because it re-measures the part each step. A learned policy
     trained on the expert's data inherits it.
2. **The part shifts 3 to 6 mm in the hand during close and lift** [measured]. With only 3 mm clearance, assuming
   "centred under the TCP" loses 14 states: nominal 137/160 vs perceived 151/160 on v1. The wrist camera sees the
   held part at 0.5 mm median error, so measuring the in-hand offset is the single most valuable perception output
   here.
3. **v1 to v2 (9 failures to 5)** [measured]:
   - 2 runs were stuck in RELEASE: the pocket z estimate was 3 mm low, so the fingers opened against the walls.
     Fixed by releasing 7 mm above the floor and moving on after 25 steps.
   - Part z estimates 6 to 10 mm low gave grasps too low. Fixed by the table-plane prior.
4. **Shared GPU**. The data-mix agent's eval queues start a new Isaac launch within seconds of the last one ending.
   - My first two launches collided with theirs: one CUDA out-of-memory error, and once their policy server had
     started but was not yet on the GPU. Both times I stopped my own process by PID; theirs went on.
   - `run_when_free.sh` now also waits while any `datamix_eval`, `policy_batch_server` or `standin_gen.py` process
     exists, and needs 10 s of quiet.
   - Total wait for the GPU tonight: about 50 min.
5. **Cylinder**. Not fixed. The stand-in's cylinder fails for the privileged expert too: parts thrown metres away and
   many drops. It needs physics debugging (collision approximation, finger contact on a curved surface); I stopped
   after the 30-min rule.
   - Code that changes for a new part in the controller: the grasp yaw (no symmetry for a cylinder), the place yaw
     (none), the grasp height. About 6 lines behind `--part`.
   - Perception: square-trained, not tested on cylinders. [inference] It needs a new 8-min image run plus a 4-min
     training run per new part family.

## 5. Compute and cost per stage [measured]

| Stage | Where | Wall | Compute | Cost |
|---|---|---|---|---|
| Smoke (8 envs) | 4070 | 25 s | | 0 |
| Perception images, 4 launches, 640 episodes, 82,505 images | 4070 | 7.7 min (40 s of sim per 64-env batch) | about 4.5 GB GPU | 0 |
| Upload to the Modal volume | network | 19 s for 481 MB | | |
| Modal image build + CPU ping | Modal CPU | about 3 min | | about 0.02 |
| Train ResNet-18 perception, 20 epochs | Modal H100 | 260 s container wall (36 s load, 210 s train) | 0.07 GPU-h, 1.48 M image-steps | about 0.35 (H100 $3.95/h plus CPU and memory; billing lags) |
| Expert / cap_priv eval, 160 states | 4070, no camera | 48 s / 54 s per launch | | 0 |
| cap eval, 160 states | 4070, wrist camera + net | 4.3 min per launch (52 s per 32-state batch; perception 46 ms per step for 32 envs, mostly the CPU JPEG round trip) | | 0 |
| Perception latency, one 640x480 JPEG | laptop CPU / 4070 | 10.8 ms / 5.2 ms median (decode + resize + net) | | |

Total Modal spend for this task: about $0.37 (cap 5). Volume `rc-cap` deleted, weights deleted locally, local
images deleted (regenerable in 8 min). Logged in RUN_LOG.md.

## 6. What it means for the event

Where code as policy wins (stand-in evidence [measured], event transfer [inference]):
- **Precision and reliability per training dollar.** 97 % at 3 mm clearance, from about 12 min of total compute,
  against about 1 % (2/160) for ACT on the same states after 1 A10G GPU-h. The gap is about the action head, not the vision.
  Perception at hover range is 1 to 1.5 mm, the in-hand offset 0.5 mm. The controller then does exact geometry
  (forward kinematics, latched holds, separate xy and z speed limits), which imitation has to learn from data.
- **New positions of the same parts.** Out-of-range part positions 25/25 and fixture positions 24/25, because
  perception works in the gripper frame after the arm hovers over the target.
- **Speed is a knob.** 9.0 s now, 8.7 s with perfect estimates.
  - [inference] Merging the pocket look into the transit (pocket estimate while holding, `--pocket_refine 1`,
    untested) and raising vmax should approach the expert's 7.95 s.
  - At the event formula, 9.0 s vs 7.95 s is 2.74 vs 2.92 on log2(60/t): about 1.8 points per run at precision 1.
- **Latency.** 5 to 11 ms per call, far inside the 50 to 100 ms /act deadline, with no chunking needed.

Where it loses or is unproven:
- **Hidden tasks (1.5x weight).** Every new task needs its own skill script and perception labels, made in sim with
  a privileged expert. A VLA can at least attempt an unseen instruction; this cannot.
  - [inference] Practical split: use code as policy for the public tasks, and as the demo generator for the learned
    policy (as in the AMP1 note, an agent writes the per-task script), not as the only entry.
- **Camera calibration.** +-2 deg of unseen camera rotation costs 20 points, clustered on a few camera poses.
  - Train with wider jitter (at least +-3 deg), or estimate the camera offset once from the visible fingers.
  - [inference] On the real arm this matters more than any sim number here.
- **Recovery.** 0 of 10 retries succeeded across v1 and v2. A part left tilted on the rim needs its own skill (push it
  down, or wiggle it in), not a re-grasp.
- **The real arm.**
  - The contract's only camera is `images.top`, an Orbbec Gemini 336 (research_orgrepo). It may be a fixed overhead
    camera, not a wrist camera. If so, no close-up views exist and the 1 mm precision here does not carry over.
    Ask at Q&A where it is mounted.
  - Sim-to-real for a net trained only on sim images is untested. It probably needs real labelled images, or
    fiducials on the fixture.
  - The control logic transfers directly: joint deltas, latched holds, gripper 0..1.
- **Rules** [inference, ask the organisers]. The FAQ allows tools built before the event, but no policy trained
  before it. The hand-written controller is code. The perception net is trained, so it must be trained during the
  event; this whole pipeline fits in about 15 min once their scene exists.

Open and untested: pocket refinement while holding (`--pocket_refine 1`), a rim-recovery skill, wider camera jitter in
training, the cylinder (needs the physics fix first), real nut/bolt/washer meshes, and the event's own cameras.
