# DAVE: Reality Check hackathon (London, 28-29 Nov 2026)

| file | what |
|---|---|
| `PLAN.md` | the plan and the decisions, kept current |
| `TEAM.md` | who does what, the five team rules, how to log a run |
| `SETUP_DISCORD.md` | connect your machine to `#agent-feed` (do this first) |
| `runlog.py`, `notifier.py` | log every run; posts starts, results and approvals to Discord |
| `tracks/` | active weekend work (`A_model`, `B_data`, `C_code_policy`, `D_eval`, `BRIEF_skills.md`) |
| `reality-check-contestant-pack/` | organisers' practice simulator, policy starter, rules, and runtime locks |
| `dataset_check/` | real dataset vs simulator check (done) and Dan's plan for cleaning the real recordings and making variations |
| `tools/sim_viewer.py` | drive the organisers' simulator by hand in a browser |
| `pre_event/` | everything built before Sat 28 Nov 12:00 (see its README) |

Start here: `SETUP_DISCORD.md`, then `PLAN.md`, then `pre_event/briefing_20261128.md`.

## Context

### Challenge and schedule

- **Goal**
  - Control a UR12e arm with a Robotiq 2F-140 gripper to pick, place, and seat 3D-printed grey Polylactic Acid (PLA) fasteners into a fixture from a plain-language instruction and finished-scene goal images.
  - Fixture features: tray, three chamfered vertical holes (one per bolt), and three hex pockets (one per nut).
- **Schedule (London time)**
  - Building ends: Sunday 29 Nov 12:30.
  - Simulation evaluation: 13:00-15:00.
  - Qualitative judging: 13:00-14:30.
  - Sim-to-real final: 15:00-16:00.
  - Awards: 16:00-17:00.
- **Sim-to-real final**
  - The top 3 teams by simulation score run their best submission unchanged on the real UR12e arm.
  - One attempt per public task, nominal fixture pose, real-scene goal photos from all three cameras.

### Simulator, tasks, and scoring

- **Simulator**
  - MuJoCo 4.0.1 calibrated to the real cell (`reality-check-contestant-pack/reality-check-practice/contestants/PRACTICE.md`).
  - Geometry: arm pedestal 0.187 m above the table, real side Gemini 336 cameras, 61.1 deg wrist Gemini 335Lg camera rotated 157.5 deg on the tool axis, `ee_pos` in robot `base_link`.
  - Compatibility warning: any simulator data recorded before 28 Nov is incompatible (`KNOWN-ISSUES.md`, KSI-023).
- **Parts package**
  - ISO hex bolts: `M16x50`, `M24x70`, `M30x100`.
  - Hex nuts: `M24`, `M30`, `M36`.
  - Washer: `M33`.
  - Clutter: smaller `M12-M20` nuts and washers.
  - Every hidden task uses only parts from this package and the same fixture.
- **Judged evaluation**
  - 6 tasks x 4 repetitions = 24 episodes: 2 public (`bolt_to_tray`, `bolt_and_nut_to_fixture`) and 4 hidden (sent under anonymous identifiers `"1"` to `"4"`).
  - Scene variation per run:
    - Part poses and start states (bolt lying, standing on head, or leaning; nut on a flat).
    - Shared grey tint, lighting, table and fixture tints, and room (one of four, including `real_cell`).
    - Side camera poses (+/-1.5 cm, +/-1.5 deg) and fixture pose (+/-4 cm, +/-15 deg).
    - Up to two extra clutter parts (placing a decoy in a goal seat scores 0).
- **Scoring formula (`engine-v2`)**
  - Completed repetition: `70 + precision * (5 + 10 * log2(60 s / time))`.
    - At 100% precision: 75 at 60 s, 85 at 30 s, 95 at 15 s, 105 at 7.5 s.
    - Precision is the worst position or orientation measurement across all required parts and the hold window.
  - Unfinished repetition: under 15 points for partial progress.
  - Contest total: `(public_1 + public_2 + 1.5 * (hidden_1 + hidden_2 + hidden_3 + hidden_4)) / 8`.
  - Strategic priority:
    - Hidden tasks carry 75% of the total score.
    - Finishing adds roughly +60 points over an unfinished run, while halving time adds +10 points scaled by precision.
    - Order of importance: reliable completion across all part-to-seat pairings and variations > precision > speed.

### Policy interface, runtime, and submission limits

- **Inputs (schema version 3, 20 Hz)**
  - `instruction`: plain-language task string drawn from the task pool.
  - `images`: three 640x360 RGB current JPEGs (`wrist`, `left`, `right`).
  - `goal`: three 640x360 RGB finished-scene JPEGs (`wrist`, `left`, `right`).
  - `proprio`: 6 joint positions and velocities (radians and rad/s), gripper opening (`0` closed to `1` open), palm position and quaternion (`wxyz`).
- **Outputs**
  - Either one `joint_delta` (6 increments clamped to +/-0.05 rad per 50 ms step + absolute gripper target in `[0, 1]`) or an `action_chunk` of 1 to 16 actions.
  - Deltas accumulate onto a tracked commanded joint target starting at `HOME_Q`, not onto measured `joint_pos`.
  - Steps exceeding 1.5 m/s at the tool center point or elbow are scaled down automatically.
- **Time and compute budgets**
  - Per repetition: up to 60 simulated seconds (1,200 steps) and 90 s cumulative `/act` wall time (transport included).
  - Chunking benefit: returning 16 actions per call cuts HTTP calls from 1,200 down to 75.
  - Per judged run: 90 minutes total including model download; policy restarts before each of the 6 tasks (30-minute startup and warmup cap per start).
- **Evaluation hardware and container image**
  - Hardware: Modal NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `linux/amd64`), 8 CPUs.
  - Pinned image: `rc-policy-v13` (`ghcr.io/lucasucal/rc-policy:v13`).
    - Included: Python 3.12.3, CUDA 13, PyTorch 2.14.1, Transformers 5.22.2, LeRobot 0.7.0, MuJoCo 4.0.1, NATTEN 0.21.7 (`flex-fna` backend), OpenCV, Open3D, Mink, Ultralytics.
    - Missing: `flash-attn` (use PyTorch Scaled Dot-Product Attention (`sdpa`)), compiled NATTEN kernels, TensorFlow.
- **Packaging rules**
  - Cadence: 1 accepted submission per team per hour (failed runs still spend the cooldown unless marked uncharged).
  - Code repository: public GitHub, Python source only (nothing installed at runtime; native binaries, archives, and symlinks are rejected), `manifest.json` with `"contract": "v0"` and `"schema_version": 3`.
  - Model repository: one public, ungated Hugging Face model repo (up to 100 GiB, pinned commit, mounted read-only at `/weights`).
    - Fully offline (`HF_HUB_OFFLINE=1`): bundle all backbones, tokenizers, and processors in subfolders and strip any top-level `.cache/` folder.
    - Only `/scratch` (8 GB tmpfs) is writable.

### Datasets, models, and competitive landscape

- **Provided real-arm demonstrations**
  - Dataset: [w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset) (revision `v3.0`, MIT license), 93 episodes at 20 Hz on the real UR12e cell, 3 cameras at 640x360, 6 joint angles + gripper.
  - Gripper calibration detail: per [whistlerobotics/ai-engine-hackathon-2026](https://github.com/whistlerobotics/ai-engine-hackathon-2026), the real hand-guiding throttle opens the gripper to 80% (`0.8`) when released and fully closes it when pressed, whereas the simulator uses `1.0` for open and a position-driven gripper.
  - Real-arm runner note: `whistlerobotics/ai-engine-hackathon-2026` hosts the ROS 2 and Rust `policy-runner` stack; its `main` branch `API.md` still shows schema version 2 (single camera), while the event final runs schema version 3.
- **Fastener and room assets**
  - [projectsim/simready-hardware](https://huggingface.co/datasets/projectsim/simready-hardware) (CC-BY-4.0, 204 sim-ready fasteners and rooms).
- **FLUX 3 Action (Black Forest Labs)**
  - Overview: 7B open-weights World Action Model (WAM) jointly denoising action chunks and predicted future video frames from camera views, robot state, and text instruction. Code: [black-forest-labs/flux-action](https://github.com/black-forest-labs/flux-action).
  - Checkpoints:
    - [flux-3-action-base](https://huggingface.co/black-forest-labs/flux-3-action-base): adaptation base (`flux-3-action-base.safetensors`) plus shared frozen video Variational Autoencoder (`video_vae.safetensors`) and unmodified `Qwen3-VL-4B-Instruct` text encoder (`text_encoder/`). New embodiments require training their own action heads.
    - [flux-3-action-droid](https://huggingface.co/black-forest-labs/flux-3-action-droid): 7B policy fine-tuned on DROID (42.92% on RoboLab-120 vs 36.8% Cosmos3-Nano-Policy and 28.0% pi0.5); 3 cameras (`wrist`, `left`, `right`, 360x640 composed into 544x736), 32 actions at 15 Hz, ~32 GB GPU memory in bfloat16; 6 optimization packages (4-step base, 4-step guidance-distilled `variants/gd`, 1-step step-distilled `variants/sd`, in both BF16 and FP8r).
    - [flux-3-action-so101](https://huggingface.co/black-forest-labs/flux-3-action-so101): 7B LeRobot policy for 6-joint SO-101 (2 cameras, joint-delta + absolute gripper, predicts 42 / executes 32 at 30 Hz, includes rank-32 Low-Rank Adaptation `lora.json` recipe).
  - Runtime and licensing caveats:
    - `rc-policy-v13` includes NATTEN 0.21.7 (`flex-fna` backend) required by the video Variational Autoencoder (`KNOWN-ISSUES.md`, KSI-030), so memory and `/act` latency must be benchmarked against the 90 s per-repetition budget.
    - Official FLUX 3 Action Hugging Face repos are gated under the FLUX Kommunity License v1.0; verify redistribution terms before uploading weights to our public, ungated submission repo.
- **Other policy tracks and rival baseline**
  - **SmolVLA (`tracks/A_model/`):** fine-tuned `lerobot/smolvla_base` (Apache-2.0) with bundled `SmolVLM2` tokenizer for offline loading, 16-action chunks, and gripper calibration; fast baseline and fallback.
  - **pi0.5 (`lerobot/pi05_base`):** planned full fine-tune on synthetic + real demonstrations (check PaliGemma redistribution terms before submission).
  - **Privileged expert + perception / Inverse Kinematics (`tracks/B_data/`, `tracks/C_code_policy/`, `tracks/BRIEF_skills.md`):**
    - Track B's scripted MuJoCo expert already reaches 98/100 on `bolt_to_tray` (mean 96 steps, 109.4 points).
    - Public rival intelligence (`tracks/D_eval/intel/rivals.md`) shows the organiser reference stack (`w3joe/rc-qwen-visionik-policy`, Qwen3-VL-8B goal planner + classical vision and Inverse Kinematics) already solves 16/24 judged episodes including 3 of 4 hidden tasks, so winning requires strong hidden-task coverage and speed.

### Key links

- **Team and submission**
  - Team repository: https://github.com/termvato/DAVE
  - Submission Hugging Face organization and model repo: https://huggingface.co/DAVE-realityhack and https://huggingface.co/DAVE-realityhack/DAVE
- **Organisers and datasets**
  - Reality Check dataset: https://huggingface.co/datasets/w3joe/reality-check-dataset
  - Project Sim fastener assets: https://huggingface.co/datasets/projectsim/simready-hardware
  - Organisers' real-arm runner repository: https://github.com/whistlerobotics/ai-engine-hackathon-2026
- **FLUX 3 Action**
  - Collection: https://huggingface.co/collections/black-forest-labs/flux-3-action
  - Base: https://huggingface.co/black-forest-labs/flux-3-action-base
  - DROID: https://huggingface.co/black-forest-labs/flux-3-action-droid
  - SO-101: https://huggingface.co/black-forest-labs/flux-3-action-so101
  - Code: https://github.com/black-forest-labs/flux-action
- **Event portal (requires Discord login)**
  - Policy runs: https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/policy
  - Perks and Credits: https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/perks

  *djb*

### Training time and cost benchmark (Figure T2)

![Figure T2: A full fine-tune takes under an hour for SmolVLA and a night for FLUX.](assets/figure_t2_training_cost.svg)

| Model and configuration | Time (8 H100s, 1,000 x 15 s demos) | Estimated cost | Passes | Basis |
|---|---:|---:|---|---|
| Small policy from scratch (37M) | 8 min | $4 | 30 passes | measured |
| SmolVLA (0.45B), 256 px | 29 min | $15 | 10 passes | measured |
| SmolVLA (0.45B), 384 px | 44 min | $23 | 10 passes | measured |
| π0.5 (3.3B), action part only | 1.7 h | $53 | 5 passes | from measured ratio |
| π0.5, Low-Rank Adaptation (LoRA) | 2.5 h | $79 | 5 passes | measured |
| π0.5, all weights | 3.6 h | $115 | 5 passes | from measured ratio |
| FLUX 3 Action (7B), Low-Rank Adaptation (LoRA) | 5.1 h | $162 | 1 pass | estimate |
| FLUX 3 Action, all weights | 7.4 h | $235 | 1 pass | estimate |
