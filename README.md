# DAVE: plan in a digital twin, check on the arm

Team **DAVE**'s work for Reality Check, the robotics hackathon run by AI Engine in London, 28 to 29 November 2026.

A UR12e arm with a Robotiq 2F-140 gripper has to put bolts, nuts and washers where a text instruction and a goal
picture say, using three cameras. Our policy is scripted, not learned: small vision nets find the parts, the policy
rebuilds the scene in its own copy of the organisers' simulator, a hand-written expert solves the task there, and the
arm replays that plan while checking every reading against what the copy predicted.

![Judged score of each new best submission, and the forecast for the last run](assets/readme_climb.png)

- **Final result: 🥈 second in simulation, 🥉 third on the real arm, 🏆 the judges' award for best technology.**
- **Best official simulation score: 97.57** (submission `sub-35`, scored Sunday 29 November, 12:57 London).
  - Public tasks: tray 114.13, fixture 90.76.
  - Hidden tasks 1 to 4: 88.96 / 101.43 / 105.25 / 88.13.
- **Leaderboard:** second of 21 entries. The last board we recorded (12:51 London) had botanical mews 99.21, DAVE 97.44
  and Stephen's children 97.39; our 97.57 was scored six minutes later.
- **From 14.80 to 97.57 in 24 hours,** one submission an hour.
- **Policy code:** [github.com/termvato/dave-policy](https://github.com/termvato/dave-policy), tag `sub-35`.
- **Weights:** [huggingface.co/termvato/DAVE-policy](https://huggingface.co/termvato/DAVE-policy), revision `sub-35`.

| See it | Link |
|---|---|
| Team deck (animated, 12 slides) | [termvato.github.io/DAVE](https://termvato.github.io/DAVE/) |
| Five-slide pitch | [termvato.github.io/DAVE/pitch.html](https://termvato.github.io/DAVE/pitch.html) ([PDF](docs/pitch/pitch.pdf)) |
| Poster | [`docs/DAVE_poster.pdf`](docs/DAVE_poster.pdf) |
| Photoreal viewer of the cell | [termvato.github.io/DAVE/viewer](https://termvato.github.io/DAVE/viewer/) |

## How it works

![The policy in five steps, with the recovery loop](assets/readme_architecture.png)

| Step | What happens |
|---|---|
| 1. See | A U-Net on a ResNet-18 backbone labels every pixel of the wrist picture: fixture, robot, each bolt, nut and washer size, clutter (11 classes). |
| 2. Locate | Labelled pixels become 3D poses. A fit on the part meshes tightens them, and a small network nudges each by a few millimetres, only when it is confident. |
| 3. Twin | A private copy of the organisers' MuJoCo engine is rebuilt with every part placed where the cameras saw it. |
| 4. Plan | A hand-written expert plays the whole task in the twin. A plan is kept only if it also succeeds in three copies with the parts and fixture shifted slightly. |
| 5. Replay | The arm replays the kept plan 16 moves at a time and compares its readings with the twin's prediction. If they differ, it stops, lifts, looks again and replans. |

**Why this design:**
- **Finishing is what scores.** A finished run scores 70 plus a bonus for precision and speed; an unfinished one
  scores under 15. A plan that has already succeeded in simulation finishes far more often than a policy that
  improvises.
- **Hidden tasks are 75 % of the score.** The plan is made from the scene the cameras see and from rules that read
  the instruction, so a new layout needs no new code. No language model runs.
- **The learning problem is narrow.** The only learned parts are the small vision nets, trained during the event on
  simulator renders with exact labels. No demonstration data is in the submitted policy.

More detail: [`SYSTEM.md`](SYSTEM.md) (diagram and walkthrough with file references) and
[`submission/README.md`](submission/README.md) (how to run it, switches, what each part does).

## What we tried

| Approach | What happened | Outcome |
|---|---|---|
| A scripted expert | Hand-written skills for every part and seat. With the true scene it scored 96.6 points on 74 tasks, so the rest of the work was seeing well and recovering. | shipped |
| Our own judge | One submission an hour cannot be the test loop. We built a bench of generated tasks scored with the judges' own scorer, 32 seeds each, on Modal. | shipped |
| Learned policies | Three of us trained through the night (SmolVLA, FLUX 3 Action). Best learned run: 26 points while the script was at 85. | dropped |
| Synthetic demonstrations | With an expert, data was cheap: 983 episodes for about one dollar, in the organisers' format. | fed the learned runs |
| Late speed-ups | A faster tap, a tap on every bolt size, fewer looks: none beat the base on both of our task sets. | dropped |

## What worked

| Number | What it is |
|---|---|
| **0.00** | Forecast error on the last run: 97.57 forecast, 97.57 judged. |
| **+7.8 points** | The tap: the empty gripper comes back and pushes the bolt home. Without it: 50 steps saved, 7.8 points lost. |
| **65.67 → 104.26** | Hidden task 3 between `sub-23` and `sub-24`, the largest single step of the weekend. |
| **57 % → 100 %** | Precision of the judged run that starts with a nut standing on its edge, once the nut is knocked over with the gripper turned so that the grasp centres it. |
| **0 of 8 → 6 of 8** | Real-arm rehearsal in simulation, after the recordings showed the real fixture 21 mm from where the simulator has it. |

**What did not work:**
- **Trusting small local samples.** A gain of +0.33 on four local seeds became -0.61 in judging.
- **End-to-end learned policies** in the time we had (see [`docs/research/research_flux_20261128.md`](docs/research/research_flux_20261128.md)).
- **Agent pull requests merged as they came.** Devin sent 24; none went in unchanged. The ones that passed our gate
  were applied by hand.

## Results

Each new best official score (London time). The full list of builds is in [`LEAD_STATE.md`](LEAD_STATE.md).

| Build | Scored | Score | What moved |
|---|---|---:|---|
| `sub-03` | Sat 13:05 | 14.80 | First camera-only scripted policy. |
| `sub-10` | Sat 16:43 | 79.89 | First place at the time. |
| `sub-20` | Sat 21:13 | 84.81 | |
| `sub-24` | Sun 01:25 | 92.76 | Hidden task 3 from 65.67 to 104.26 (washer onto a standing bolt). |
| `sub-25` | Sun 02:29 | 94.87 | Hidden task 1 from 80.56 to 88.96. |
| `sub-28` | Sun 09:09 | 97.16 | Settings chosen per task from that task's own judged scores. |
| `sub-33` | Sun 11:43 | 97.44 | Real-arm changes included; fixture task from 88.52 to 90.76. |
| `sub-35` | Sun 12:57 | **97.57** | Every task on its best judged settings. Forecast exactly, task by task. |

![Best score per team over time](leaderboard/scores_over_time.png)

The chart ends at the 12:51 snapshot, before `sub-35` was scored. It is drawn by `leaderboard/track.py` from
`leaderboard/history.jsonl`.

## How we evaluated

- **A bench that scores like the judges** ([`tracks/D_eval/`](tracks/D_eval/)): the judged image, the organisers'
  engine and scorer, the two public tasks plus tasks we generated ourselves, 32 seeds each, on Modal, with and
  without protective stops enforced.
- **How well it tracked the judge:** over 13 judged submissions its headline number has a correlation of 0.963 with
  the judged total and a mean gap of 2.07 points. It ranks builds well; it cannot see which of the judge's four fixed
  starts per task will flip.
- **So the judge tuned each task.** Judging repeats exactly for the same task and settings. For the last run we gave
  each task the settings that had already scored best for it, and the forecast was the sum of known rows.
- We never tried to learn what the hidden tasks contain. Per-task settings came only from that task's judged score.

The method, its misses and the rejected alternatives are written up in
[`docs/EVENT_BRIEF.md`](docs/EVENT_BRIEF.md#data-models-and-benchmark).

## Sim to real

We never touched the real arm before the final. We used the organisers' 90 recordings to measure the real cell, not to
train. The top three teams by simulation score ran once on the real arm, and we came third there.
Every fix below is active on the real arm only; the policy recognises the real arm from its first gripper reading
(0.80, against 1.0 in the simulator).

| What the recordings showed | Before | After the fix |
|---|---|---|
| Fixture seen within 10 mm (real frames from the home pose) | 0 of 80 | 75 of 80 |
| Part seen against where the arm picked it | +16.1 mm | -0.6 mm |
| False parts per real frame (hazard tape, glare, the gripper's fingers) | 6.9 | 0.3 |
| Real fingers close about 3 times slower (public tasks, rehearsed in simulation) | 1 of 16 | 16 of 16 |
| Pictures arrive one frame late (fixture task, rehearsed in simulation) | 5 of 24 | 22 of 24 |
| Fixture 21 mm closer to the robot | 0 of 8 | 6 of 8 |

Before the final run all of this was checked on recordings and in rehearsal only. With the fixes in, 0 of 352 simulator episodes change.
Working notes: [`dataset_check/`](dataset_check/) and
[`tracks/D_eval/diagnostics/real_arm/`](tracks/D_eval/diagnostics/real_arm/).

## Also built this weekend

![The cell in our photoreal viewer](docs/img/viewer_still.jpg)

- **ultisim**, our own physics simulator, scored on six kinds of contact, five of them recorded on real hardware.
  It lives in its own repository, [aymeric-roucher/ultisim](https://github.com/aymeric-roucher/ultisim), and is a
  git submodule here (`git submodule update --init`).
- **A photoreal copy of the room** ([`photoreal/`](photoreal/), [viewer](https://termvato.github.io/DAVE/viewer/)):
  phone LiDAR scans and a walk-around video, rebuilt part by part and scored against the scans. The robot, fixture
  and parts come from the organisers' MuJoCo scene.
- **Viewers:** drive the simulator by hand in a browser (`tools/sim_viewer.py`) or watch a submitted build play an
  episode with pause, slider and score (`tools/run_viewer.py`, `tools/modal_run_viewer.py`).

## How we worked

Four people and a few hundred agents. One Discord channel and this repository held every decision; GitHub issues
were the bus between agents, one issue per work item, every claim tagged as measured, read or inferred.

![Map of the agent harness](assets/agent_map.png)

- [`docs/AGENT_HARNESS.md`](docs/AGENT_HARNESS.md): how one lead session ran builder agents, reviewer agents and
  Devin, the rules every agent got, and what we would keep or change.
- [`docs/SPEND.md`](docs/SPEND.md): what the weekend cost.
- One human pressed submit. Nothing went to the public policy repository without an explicit go.

## Run it

```bash
git clone --branch sub-35 https://github.com/termvato/dave-policy && cd dave-policy
hf download termvato/DAVE-policy --revision sub-35 --local-dir weights
RC_SCRATCH=/tmp/rc python3 scripts/selftest.py --weights weights      # last line must be ALL PASS
```

Serving it over HTTP, scoring a build like the judges and rehearsing the real arm in the simulator are in
[`submission/README.md`](submission/README.md).

## Repository map

| Path | What |
|---|---|
| **Start here** | |
| `docs/` | Team deck (`index.html`), five-slide pitch, poster, one-pager text, photoreal viewer. Served at [termvato.github.io/DAVE](https://termvato.github.io/DAVE/). |
| `SYSTEM.md`, `submission/README.md` | How the submitted policy works and how to run it. |
| `docs/EVENT_BRIEF.md` | The challenge, scoring, runtime limits, data and our scorer, as written during the event. |
| **Policy and builds** | |
| [termvato/dave-policy](https://github.com/termvato/dave-policy) | The submitted policy, one tag per submission (`sub-NN`). |
| `tracks/incoming/` | Finished changes that waited to go into the lead's build. |
| `tools/final_build/` | The final build pipeline: real-arm patch, build script, action check, replay helpers. |
| **Evaluation** | |
| `tracks/D_eval/` | The bench that scores like the judges, reports, result files, real-arm diagnostics, rival notes and watchers (`intel/`). |
| `leaderboard/` | Leaderboard snapshots and the chart above. |
| `runs/`, `runlog.py` | One record per run: configuration, data, cost, score. |
| **Data and learned policies** | |
| `tracks/A_model/`, `tracks/F_train/` | Training runs of the learned policies. |
| `tracks/B_data/`, `tracks/beta/` | Scripted expert, synthetic demonstrations, recovery data. |
| `tracks/C_llm_parse/`, `tracks/E_real_video/` | Instruction normaliser; real-video variations. |
| `dataset_check/` | The real recordings checked against the simulator: camera, parts, gripper. |
| **Simulation and pictures** | |
| `ultisim/` | Our physics simulator (git submodule). |
| `photoreal/` | Photoreal renderer of the cell. |
| `tools/` | Viewers, diagrams, figure scripts, usage tally. |
| **How we worked** | |
| `docs/AGENT_HARNESS.md`, `docs/SPEND.md`, `docs/spend/` | The agent setup, the cost, and a Modal billing export. |
| `CLAUDE.md`, `.claude/` | Standing brief, agent definitions and skills. |
| `docs/team/` | Team rules (`TEAM.md`), who talks where (`COMMS.md`), tool list (`TOOLS.md`), channel setup (`SETUP_DISCORD.md`). |
| `PLAN.md`, `LEAD_STATE.md`, `tracks/STATUS.md` | Plan, the lead's state file, the status board. |
| `notifier.py`, `tools/discord_read.py` | Posting to and reading the team channel. |
| **Research and reference** | |
| `docs/research/`, `docs/reviews/` | Research passes and reviews written during the event. |
| `pre_event/` | Research and rehearsal tools from before Saturday 12:00. |
| `reality-check-contestant-pack/` | The organisers' simulator, starter, rules and runtime locks. |

## Team

**D**an, **A**ymeric, **V**ato, **E**ren, and a few hundred agents.

Thank you to the organisers and to the competing teams.
