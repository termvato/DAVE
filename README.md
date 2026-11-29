# DAVE: Reality Check hackathon (London, 28-29 Nov 2026)

| file | what |
|---|---|
| `submission/README.md` | **MOS (mixture of stuff)**: how to run the submitted policy and how it works; the README for our submission |
| `PLAN.md` | plan, decisions, and experiment order |
| `SYSTEM.md` | how the submitted policy works: diagram and walkthrough, drawn from `sub-31` (`tools/system_diagram.py` redraws it) |
| `TEAM.md` | roles, five team rules, run logging |
| `SETUP_DISCORD.md` | connect machine to `#agent-feed` (do first) |
| `SETUP_DISCORD.md` section 6, `tools/discord_read.py` | let your agent READ the Discord channel (bot token from Dan or Vato by direct message; channel id `1576179226363568169`) |
| `runlog.py`, `notifier.py` | log runs and post updates to Discord |
| `tracks/` | active tracks (`A_model`, `B_data`, `C_code_policy`, `D_eval`, `BRIEF_skills.md`) |
| `reality-check-contestant-pack/` | organisers' simulator, starter, rules, runtime locks |
| `dataset_check/` | real recordings: checks against the simulator, real-arm camera and part-detection findings, and `TODO.md` (open real-arm items) |
| `tools/sim_viewer.py` | drive the organisers' simulator by hand in a browser |
| `tools/modal_sim_viewer.py` | the same viewer hosted on Modal, so only a browser tab runs locally |
| `tools/modal_run_viewer.py`, `tools/run_viewer.py` | watch a submitted build (`sub-NN`) play an episode on Modal: replay with pause and slider, score |
| `research_flux_20261128.md` | FLUX 3 Action as a learned policy: what we built, results (0 on public tasks), lessons; code on branch `flux/track-f` |
| `pre_event/` | pre-event research and rehearsal tools |
| `ultisim/` | our physics simulator, a git submodule of the public repository https://github.com/aymeric-roucher/ultisim. Fetch it with `git submodule update --init`; move to its latest version with `git submodule update --remote ultisim` |

Start here: `SETUP_DISCORD.md`, then `PLAN.md`, then `pre_event/briefing_20261128.md`.

## Context

### Challenge, tasks, and scoring

- **Objective & schedule (London):** Control a UR12e + Robotiq 2F-140 to sort and seat grey Polylactic Acid (PLA) fasteners into a fixture (tray, 3 holes, 3 hex pockets) from instruction + goal views. Building ends **Sun 29 Nov 12:30**; sim eval 13:00-15:00; top 3 run unchanged on the real arm 15:00-16:00.
- **Simulator & parts:**
  - MuJoCo 4.0.1 calibrated to the real cell (pedestal 0.187 m, Gemini 336 side cameras, 61.1 deg wrist camera turned 157.5 deg). Pre-28 Nov sim data is invalid (`KSI-023`).
  - Package parts ([projectsim/simready-hardware](https://huggingface.co/datasets/projectsim/simready-hardware), CC-BY-4.0): bolts `M16x50`, `M24x70`, `M30x100`; nuts `M24`, `M30`, `M36`; washer `M33`; clutter `M12-M20`. Hidden tasks use only these parts and the same fixture.
- **Evaluation & score (`engine-v2`):**
  - 6 tasks x 4 reps = 24 episodes: 2 public (`bolt_to_tray`, `bolt_and_nut_to_fixture`) + 4 hidden (anonymous IDs `"1"`-`"4"`), varying poses, grey tint, lighting, rooms, camera poses (+/-1.5 cm, +/-1.5 deg), fixture pose (+/-4 cm, +/-15 deg), and up to 2 decoys (decoy in a goal seat = 0).
  - Finished: `70 + precision * (5 + 10 * log2(60 s / time))` (75 at 60 s, 85 at 30 s, 95 at 15 s, 105 at 7.5 s). Unfinished: `< 15`. Total: `(p1 + p2 + 1.5 * (h1 + h2 + h3 + h4)) / 8`.
  - Priority: **hidden tasks carry 75%** and finishing adds ~60 pts (+10 per time halving) -> completion across all pairings > precision > speed.

### Runtime, policy API, and packaging

- **Schema v3 (`POST /act` at 20 Hz):**
  - Input: `instruction`, current + finished `goal` 640x360 JPEGs (`wrist`, `left`, `right`), and `proprio` (6 joint positions/velocities, gripper `0..1`, palm pose).
  - Output: `joint_delta` (6 increments clamped to +/-0.05 rad/step + absolute gripper `0..1`) or `action_chunk` (1-16 actions). Deltas accumulate on a tracked target from `HOME_Q` (not `joint_pos`); tool/elbow speed > 1.5 m/s is scaled down.
- **Judged limits (`rc-policy-v13` on Modal NVIDIA RTX PRO 6000 96 GB):**
  - 60 s sim (1,200 steps) and **90 s cumulative `/act` budget** per rep (16-action chunks cut 1,200 HTTP calls to 75); 90 min total run cap; policy restarts before each task.
  - Image has Python 3.12.3, PyTorch 2.14.1, Transformers 5.22.2, LeRobot 0.7.0, MuJoCo 4.0.1, NATTEN 0.21.7 (`flex-fna`), OpenCV, Open3D, Mink, Ultralytics. No `flash-attn` (use `sdpa`), no compiled NATTEN, no TensorFlow.
- **Submission rules (1 accepted/hour):**
  - Public GitHub Python source only (no installs, binaries, archives, or symlinks; `manifest.json` with `"schema_version": 3`).
  - One public, ungated Hugging Face repo ([DAVE-realityhack/DAVE](https://huggingface.co/DAVE-realityhack/DAVE), <= 100 GiB) mounted read-only at `/weights`, fully offline (`HF_HUB_OFFLINE=1`). Bundle all backbones/tokenizers, strip `.cache/`, write only to `/scratch`.

### Data, models, and benchmark

- **Real-arm data & runner:**
  - [w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset) (`v3.0`, MIT): 93 real UR12e episodes at 20 Hz, 3 cameras.
  - Per [whistlerobotics/ai-engine-hackathon-2026](https://github.com/whistlerobotics/ai-engine-hackathon-2026), hand-guiding opens the real gripper to `0.8` (simulator open is `1.0`).
- **FLUX 3 Action ([collection](https://huggingface.co/collections/black-forest-labs/flux-3-action), [code](https://github.com/black-forest-labs/flux-action)):**
  - 7B World Action Model jointly denoising actions and future frames: [base](https://huggingface.co/black-forest-labs/flux-3-action-base) (shared frozen video Variational Autoencoder + `Qwen3-VL-4B-Instruct`, new embodiments need action heads), [DROID](https://huggingface.co/black-forest-labs/flux-3-action-droid) (3 cameras, 42.92% RoboLab-120 vs 28.0% π0.5, ~32 GB BF16, 4-step/1-step BF16 & FP8r variants), [SO-101](https://huggingface.co/black-forest-labs/flux-3-action-so101) (6-joint LeRobot + `lora.json`).
  - Caveats: needs NATTEN `flex-fna` (`KSI-030`), benchmark `/act` latency vs 90 s budget, and check FLUX Kommunity License v1.0 redistribution terms before public re-upload.
- **Active tracks & rival bar:**
  - Track A: SmolVLA (`lerobot/smolvla_base`, Apache-2.0, 16-action chunks, offline tokenizer); π0.5 full fine-tune planned (verify PaliGemma license).
  - Track B/C: scripted MuJoCo expert hits 98/100 on `bolt_to_tray` (109.4 pts). Organiser reference `w3joe/rc-qwen-visionik-policy` (Qwen3-VL-8B + vision/Inverse Kinematics) already finishes 16/24 judged episodes (`tracks/D_eval/intel/rivals.md`).
- **Internal scorer that predicts the judged score (Track D, issue [#46](https://github.com/termvato/DAVE/issues/46)):**
  - What it is: `dave_eval.py --set like --reps 32` runs the two public tasks plus nine of our own tasks whose score history follows each of the four hidden judged rows (`tracks/D_eval/like_set.json`), 32 seeds each. `report.py judged --base A.json --cand B.json --anchor sub-NN` then predicts the judged total of build B as the judged total of A plus the contest-weighted change on scenes both builds finish.
  - Why it is good: it compares two builds on the same scenes, so scene luck cancels, and it starts from a real judged score instead of an absolute local level. The older 8-seed proxy had no skill on build-to-build changes (correlation about zero over sub-10 to sub-25, because one lost finish in 8 seeds moves a task by 11 points).
  - Measured (Modal, 32 seeds, normal mode): sub-22 to sub-24 predicted +3.75 [+3.26, +4.25], judged +7.95; sub-22 to sub-23 predicted +0.21 [-0.23, +0.61], judged +0.20 (the total agrees, the two hidden rows that moved do not: predicted H1 +1.70 and H4 -0.66 points, judged -1.07 and +2.13); sub-24 to sub-25 predicted +0.87 [+0.42, +1.31], judged +2.11. sub-25 to sub-26 predicted +0.19 [-0.09, +0.48], judged +0.01. sub-26 to sub-27 predicted +1.68 [+1.33, +2.04] on scenes both finish, judged +0.23: the one clear miss, and the report showed why (one look-alike of hidden task 4 lost 2 of 32 finishes, and 11 M30 bolt-and-nut episodes dropped in precision at the same step count). The plain proxy on this set reads 88.32 / 92.80 / 93.80 against judged 84.81 / 92.76 / 94.87.
  - Headline number (`python tracks/D_eval/report.py headline FILE`): the contest-weighted mean of episode scores on the look-alike set, 32 seeds per task, with no correction. Over the 13 judged submissions scored this way (sub-10 to sub-29) its correlation with the judged total is 0.963 and the mean gap 2.07 points; no other single number we tried does better (median 0.945, 25th percentile 0.956, finish rate 0.710). Two known errors remain, both read off the judged rows: the look-alikes of hidden task 3 score about 24 points above the judged row on sub-12 to sub-23 (the judge has a start our tasks do not reproduce, fixed in sub-24), and the look-alike of hidden task 1 scores about 8 below. That is why sub-12 to sub-23 read about 3.5 high and sub-28 and sub-29 read 2.0 low (95.13 and 95.15 against 97.16 and 97.15). Rejected: mean minus one standard deviation with a fitted line. It matched the six submissions it was fitted on to 0.07 and then missed the seven others by 5.48 on average (sub-10: 62.73 against 79.89), kept in `tracks/D_eval/headline.json` under `rejected` and drawn hollow on the chart (`tracks/D_eval/headline_plot.py`). sub-31, not judged when this was written, reads 95.11.

    ![Our scorer against the judged total](assets/scorer_vs_judged.png)
  - Runs that survive the launching computer: `modal run --detach tracks/D_eval/dave_eval.py ... --nowait` starts the batches and leaves; the same command with `--collect NAME` in place of `--nowait` builds the result file later.
  - Limit: right direction and right ranking on both steps, about half the judged size. The judged run uses 4 fixed starts per task, so one start that flips between failed and finished is worth 4.1 on the total, and no local average can see which fixed start that is. Read a predicted gain as a floor on a real gain and the listed finish flips as the upside, and read any lost finish or a reshuffle of episodes on one task as a warning that outweighs the mean: with 4 fixed starts, a change that is neutral over 32 seeds can still cost a point.
- **Portal (Discord login):** [Policy runs](https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/policy) · [Perks & Credits](https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/perks)

### Training time and cost (Figure T2)

![Figure T2: A full fine-tune takes under an hour for SmolVLA and a night for FLUX.](assets/figure_t2_training_cost.svg)
