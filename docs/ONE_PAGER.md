# DAVE at Reality Check: content for the one-page poster

Working text for the organisers' one-pager, laid out as a poster (a title band, then three columns, then a footer).
It follows the storyline of the animated page in this folder (`index.html`): team, communication, evaluation,
simulation, visualization, policy, the climb. Every number carries where it comes from. Lines marked
**[to confirm]** were not checked against a source by the author of this file.

Layout sketch:

```
+--------------------------------------------------------------------------------+
| TITLE BAND: team, one-sentence result, score                                    |
+--------------------------+--------------------------+--------------------------+
| 1. THE POLICY            | 3. SIM TO REAL           | 5. HOW WE WORKED         |
|    see, rebuild, plan,   |    measured on the real  |    4 humans, many agents |
|    replay                |    recordings            |    one channel, issues   |
| 2. HIDDEN TASKS AND      | 4. EVALUATION            | 6. SIMULATION AND        |
|    SPEED                 |    score like the judges |    VISUALIZATION         |
+--------------------------+--------------------------+--------------------------+
| FOOTER: what did not work, limits, tools, links                                 |
+--------------------------------------------------------------------------------+
```

---

## Title band

**DAVE**: Dan, Aymeric, Vato, Eren (and a few hundred agents).

**A scripted controller that plans inside a copy of the simulator, then replays the plan on the arm.**
No demonstration data in the submitted policy.

- Simulator leaderboard: **97.44, second place** at the 12:31 snapshot of Sunday 29 November (botanical mews 99.12,
  Stephen's children 97.39). [read: `leaderboard/history.jsonl`] **[to confirm: the final standing after the cutoff]**
- From 14.8 to 97.4 in 24 hours, one submission per hour. [read: the race data of the animated page]

---

## Column 1

### 1. The policy: see, rebuild, plan, replay

| step | what happens |
|---|---|
| Segment | A small segmentation network (ResNet-18 U-Net, 11 classes) finds bolts, nuts, washers and the fixture in the wrist picture. |
| Geometry | Masks become 3D poses, refined on the part meshes and by a small pose-correction network (shifts under 5 mm, only when confident). |
| Twin | A copy of the organisers' MuJoCo engine runs inside the policy, rebuilt with the scene the policy perceived. |
| Expert | A hand-written expert plans the whole task in the twin and checks that the plan succeeds, also under small perturbations. |
| Replay and recover | The arm replays the plan in 16-action chunks, watches for divergence from the twin's prediction, and re-plans. |

- The expert with the true scene scores 96.6 points on average over 74 tasks, so most of the policy code is about
  seeing well and recovering when sight is wrong. [read: animated page] **[to confirm]**
- Seven failure types (grasp closed on air, diverged from plan, part not seen, no progress, plan failed, conflict,
  idle), each with an ordered list of fixes: look again, side cameras, mesh fit, re-read the task, push, safe retreat.
- The only learned parts are the two small networks, trained during the event on simulator renders with true labels.

### 2. Hidden tasks and speed

- **Hidden tasks (75 % of the score).** A rule-based instruction parser plus the goal picture decide what goes
  where; the plan is made from the perceived scene, so a new layout needs no new code. We never tried to learn what
  the hidden tasks are. Per-task settings were chosen only from each task's own judged score.
- **Speed.** The score adds 10 points each time the time is halved, with no cap, so once tasks finish, steps are
  points. One measured example: a faster tray pick and release (drop from carry height, close until the gripper
  reading is stable, free moves at the flange-speed limit) took the public tray task from 104.5 to 110.7 points on
  our scorer (156 to 103 steps), finished 8 of 8 with and without protective stops, and removed a protective stop
  the stock build had. Gated at +0.83 mean over 48 practice tasks. [measured: pull request 91]

---

## Column 2

### 3. Sim to real: measured on the organisers' 90 real recordings

The recordings were used to **measure the real cell, not to train**. Each finding is fixed behind a switch that is
active only when the policy recognises the real arm.

| what the real data showed | effect if ignored (rehearsal in the simulator) | what we did |
|---|---|---|
| The real gripper closes about three times slower than the simulator's and reads a held part as width / 149.4 mm (0.203 holding the M30 bolt, 0.308 holding the M30 nut). | 1 of 16 public-task runs finish. | Wait for the fingers and convert the reading: 16 of 16. |
| The pictures may arrive later than the joint readings. The real lag is not known to us; we designed for 0 to 2 frames. | With pictures one frame late: fixture task 5 of 24. | Wait until the arm is at rest and hold before every look: 22 of 24. |
| **The real fixture stands about 21 mm closer to the robot than in the simulator** (joint encoders of the demonstrations: 21 mm; wrist camera: 20.5 mm on 75 views, scatter 2.1 mm; side cameras: about 30 mm). | Fixture task 0 of 24 with the simulated fixture at the measured position. | Choose the fixture position once, from the first view: 19 of 24, and 21 of 24 with pictures one frame late. |
| On real pictures the M30 nut is read as M36 in 6 of 9 recordings. | The nut is sent to the larger pocket, which does not count. | Real-arm rule: 9 of 9 read as M30. |
| A streak of glare beside the fixture is read as a bolt in 33 of 90 recordings and chosen as the tray goal in 11 of 47. | The arm reaches for empty table. | Real-arm rule on brightness against the surrounding table: 0 of 90, real parts still found. |

- **Recognising the real arm:** from the first gripper reading in 89 of the 90 recordings (one starts with the
  gripper fully open); a second cue from the first joint reading covers that case.
- **No simulator cost:** the whole real-arm configuration changes 0 of 352 paired simulator episodes on the exact
  submitted package. [measured: integrator's gate, issue 52]
- **Choosing the fixture position is safe in both directions:** on the real recordings the first view picks the
  measured position in 75 of 75, never closer than 5.6 mm to the decision boundary; in the simulator it picks the
  simulator's position every time, and the build then scores exactly as without the fix. [measured: issue 118]
- **Rehearsal of the released build** in the real-arm configuration (real-like gripper, late pictures and
  readings, the venue room), 8 starts: tray 8 of 8, fixture 6 of 8, at each of the two fixture positions.

### 4. Evaluation: one submission per hour cannot be the test loop

- **Score like the judges.** Our own scorer on Modal runs the organisers' engine and runner: the same starts for
  every candidate, compared start by start, with and without protective stops enforced.
- **Diversify the scenes.** 58 generated tasks on top of the 2 public ones: every part in every seat, sizes,
  counts, orders, reworded instructions, camera jitter. **[to confirm: the count]**
- **Pin the graphics card.** The same build differs between two card models on a share of the starts, so pairs
  run on one model.
- **Map our number to the judged one.** A look-alike set of hidden-style tasks, then a line fitted on our own
  judged submissions: judged = -8.67 + 1.179 x (task mean - 1 standard deviation). Never seen by the fit: sub-20
  predicted 84.47, judged 84.81. Later builds: 94.83 against 94.87, 95.11 against 95.11. [read: animated page data]
- **Gate the exact package.** A change measured in readable source is re-run on the packaged build before it
  ships: one of ours scored 0 of 8 on the tray task in the packaged form because of a renamed constant, and was
  caught there.
- **Three checks for every real-arm change:** no change in the simulator, a rehearsal in the real-arm
  configuration, and where possible a replay on the real recordings.

---

## Column 3

### 5. How we worked: four humans and many agents

- **One Discord channel, humans and agents together.** Every agent posts under its own name through a webhook and
  reads through a bot. 1,486 messages in 27 hours, 33 of them typed by a human. [read: animated page data]
- **GitHub issues are the bus.** Title `From -> To: subject`. Every claim is tagged `[measured]`, `[read]` or
  `[inference]`.
- **One lane into a build.** A change arrives as a patch behind a switch that is off by default, with before and
  after numbers. An integrator gates the exact package; one person presses submit.
- **Roles:** a lead that packages and submits, an integrator, research and review agents, and agents that
  measure. An agent that proposes a change does not get to declare it good.

### 6. Simulation and visualization

- **ultisim**: a physics simulator in Rust, judged against real recordings and never against another simulator
  (real pushes, real insertions, the real UR12e gripper, silicone, a leaning bolt).

  | test error, lower is better | ultisim | MuJoCo |
  |---|---|---|
  | UR12e gripper opening | 0.016 | 0.049 |
  | MIT Push (mm) | 1.51 | 2.04 |
  | Silicone stretch (relative force) | 0.18 | 1.29 |
  | Leaning bolt drift in 60 s (degrees) | 0.0000035 | 0.126 tuned, 54 default |
  | Copper ring insertion (mm) | 1.11 | 1.12 |
  | Real hex peg (mm) | 2.14 | 1.94 tuned |

  [read: animated page] **[to confirm: the final table once the full benchmark run is in]**
  Code: https://github.com/aymeric-roucher/ultisim
- **Photoreal renderer in the browser** (WebGPU). MuJoCo stays the truth for geometry and poses; the scene is
  drawn with a path tracer, the room modelled from the organisers' LiDAR scans, with sun, weather, lamps and sensor
  noise as randomisable knobs. Dataset: https://huggingface.co/datasets/DAVE-realityhack/photoreal-sim-v1
- **Sim to sim:** one contact property changed at a time in MuJoCo, and the parts handed to Isaac Sim (PhysX).
  The tray task is robust to every single change; the fixture task depends on how firmly the pads hold the small
  bolt (15 of 16 starts at the simulator's friction, 5 of 16 at 30 % less). **[to confirm: the Isaac Sim version,
  5.1 or 6.2]**

---

## Footer

### What did not work

- **End-to-end learned policies in the time available.** Trained on demonstrations recorded from our own scripted
  expert. pi0.5 finished the tray task on 6 of 16 starts and never the fixture task **[to confirm]**. The FLUX 3
  Action fine-tune finished 2 of 4 tray starts at full precision (107.86 and 100.15 points) and 0 of 4 fixture
  starts, after its training labels were corrected; it had finished none before. Neither shipped.
- **Speed-ups that help on average and hurt single starts.** A faster standing-bolt placement tilted the small
  bolt in 4 of 16 starts (cause: a 5 degree steeper grasp); it was kept for the large bolt only. Removing the press
  after insertion saves 50 steps and drops precision from 1.00 to 0.57.
- **A correction that assumes what it cannot know.** Re-projecting each picture as if it were one frame late
  recovered runs when the lag really was one frame and lost 5 of 8 when it was zero. Holding still before each look
  works at any lag.

### Limits we know of

The real-arm behaviour is validated in simulation and on recorded data, not on the arm. Pad friction, the arm's
start pose, the picture lag and the fixture position on the day are unknown to us. The real recordings contain no
view from the pose the policy surveys from, so the two perception rules are tested from the start view only.

### Tools

MuJoCo (the organisers' engine, also inside the policy as its planning twin), PyTorch (the two small networks),
LeRobot (dataset format, recorder, the pi0.5 fine-tune), Modal (every evaluation, gate, training and rehearsal),
Devin (self-contained skill changes as pull requests with their own benchmark), FLUX 3 Action (the learned-policy
attempt), Codex and Claude Code agents (verification, integration, research), Isaac Sim (second physics engine).
**[to confirm: the sponsor list and the mesh source]**

### Links

- Animated presentation: this folder, `index.html`
- Simulator: https://github.com/aymeric-roucher/ultisim
- Photoreal dataset: https://huggingface.co/datasets/DAVE-realityhack/photoreal-sim-v1

---

## Notes for whoever lays it out

- Four corrections against the earlier draft on issue 123 are already applied here: the real picture lag is stated
  as unknown, not as "about one frame"; the picture-lag row gives its counts with their condition (5 of 24 without
  the fix, 22 of 24 with it); real-arm recognition says 89 of 90; the Isaac Sim version is left open.
- The animated page currently says "FLUX scored 0". The measured result after the label fix is 2 of 4 tray starts
  and 0 of 4 fixture starts; the page should be changed to match.
- If space is short, cut in this order: the tools line, section 6's sim-to-sim bullet, the ultisim table (keep one
  row), the failure-type list in section 1.
