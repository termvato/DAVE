# Event dataset: what to check the moment we get it (written 27 Nov 2026, rehearsed on public UR datasets)

Goal: in 10-15 minutes know whether the provided data can go straight into training, and which flags to set.
All commands run from `~/VatoLabs/reality-check-hack` with `env -u PYTHONPATH .venv/bin/python` (written `py` below).
CPU only; run on Modal (`modal_train.py::check`) if the data is big.

## 0. Get it (2 min)
```bash
py -c "from huggingface_hub import snapshot_download as s; s('<org>/<repo>', repo_type='dataset', local_dir='data/event')"
# or on Modal, straight into the volume (2.3 GB took 21 s there):
env -u PYTHONPATH .venv/bin/modal run modal_train.py::download --repo <org>/<repo> --name event
```
Always pass a LOCAL root to LeRobot (`--dataset.root=data/event`, `LeRobotDataset(id, root=...)`): a hub id with no
`v3.0` tag fails with "Your dataset must be tagged with a codebase version" (seen on 2 of 3 public UR12e sets).

## 1. One command for everything below
```bash
py data_check.py data/event --repo-id <org>/<repo> --json outputs/event_check.json
py preflight.py --dataset <org>/<repo> --dataset-root data/event --pretrained lerobot/smolvla_base --norm MEAN_STD --n-action-steps 10
# (cloud) env -u PYTHONPATH .venv/bin/modal run modal_train.py::check --name event
```
Every line is PASS / WARN / FAIL / INFO. The table says what each check means and what to do.

| # | check | what data_check.py prints | what to do |
|---|---|---|---|
| 1 | Format version | `codebase_version v3.0`; FAIL if v2.x | v2.1: `py -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=<id>` (needs the hub copy). v2.0: convert to v2.1 first |
| 2 | Files intact | corrupt parquet list; `images/` leftovers | A truncated `meta/episodes/*.parquet` (seen on `frazier-z/ur12e_gaze_3cam`) makes LeRobot unloadable: re-download; if the hub copy is broken, ask organisers. `images/` leftovers = an unfinalised episode, drop it |
| 3 | fps | `fps N`, max timestamp error | Event runs at 20 Hz. If data is not 20 Hz: either resample or make the /act server step the policy at the data rate. Chunk length in seconds changes with fps (50 actions = 2.5 s at 20 Hz, 3.3 s at 15 Hz) |
| 4 | Cameras | keys, shape, codec, pix_fmt; first and last frame of 3 episodes decoded; mean pixel; BLACK flag | Map dataset keys to the event's wrist/left/right (same ORDER in training and at the server: no camera-ID embedding). A black camera at an episode end (seen: `gripper` cam black in the last episode) means a dropped stream: drop the episode or the frames. AV1 decodes fine with torchcodec on Modal |
| 5 | Action type and units | names; range per dim; median error of action vs state[t+1] (absolute), vs state[t+1]-state[t] (delta), vs that x fps (velocity); best guess; weak-fit flag | ABSOLUTE joint targets: train as is, convert to clipped deltas at the server (plan). DELTA: decide whether to integrate to absolute before training (research says absolute wins near contact). VELOCITY / end-effector (weak fit): ask organisers; the real API wants joint deltas. Units: radians expected (UR joints within about +-6.3) |
| 6 | Step size | per-step joint change p50/p99/max; count of > 0.2 rad jumps | The real arm clips at 0.05 rad per 50 ms. p99 above that means teleop moved faster than the arm can replay: time-stretch or accept clipping. Single big jumps are glitches or episode joins: drop those frames |
| 7 | Gripper range | each `*grip*` dim: range, distinct values, binary flag | Event API: opening 0 closed .. 1 open (`gripper.rs`: opening = 1 - finger/0.695). If data uses 0 open / 1 closed or finger angle (0..0.695 rad), flip/rescale BEFORE training and record it in the run log. Binary gripper -> fine for SmolVLA; add hysteresis at the server |
| 8 | Episode lengths | min/p10/p50/p90/max frames and seconds; suspiciously short episodes | Drop episodes shorter than ~30 % of median (aborted). Long tails (2x median) are slow or failed demos: watch 2-3 before keeping. 60 s scoring window: demos far longer than 60 s teach a policy that will time out |
| 9 | Idle frames | leading/trailing idle frames mean and max, % of all frames, never-moving episodes | Always train with `--rc.trim_idle=true` (training_patches.py; rehearsal set: 22 % of frames idle, mostly at the end). Drop never-moving episodes |
| 10 | Success labels | any success/reward/done column, its values at episode end | If present: train only on successes (or weight them). If absent: watch 5 random episodes end-to-end (`lerobot-dataset-viz --repo-id <id> --root data/event --episode-index K`) and ask organisers whether failures are included |
| 11 | Task strings | count, frames per task, token count with the SmolVLM2 tokenizer | > 48 tokens is silently truncated by SmolVLA. Note which tasks are public; hold out 1-2 as our "hidden" check. Many near-duplicate strings: normalise them |
| 12 | Goal image | any key named *goal* | If missing: training_patches.py builds it from a camera (`--rc.goal_source=observation.images.<cam>`, final frame 50 %, later frame 30 %, dropped 20 %). Ask: which camera / viewpoint is the event's goal image, is it the final state, same resolution? |
| 13 | Stats | q99-q01 ~ 0, std ~ 0, quantiles collapsed vs min..max | Constant dims (seen: two always-zero angular velocity dims) are harmless for MEAN_STD while constant, dangerous if they ever move: drop them or accept. Collapsed quantiles (seen: q01 == q99 on a dim spanning 480 units) break QUANTILES normalisation (pi0.5 default): `lerobot-edit-dataset --operation.type recompute_stats` or MEAN_STD |
| 14 | Extra state dims | state names | Anything the scorer will not send (seen: eye-gaze x/y in state) must be dropped from state before training, or the policy will get zeros at test time |

## 2. Then, before any long run (15 min, cloud)
```bash
env -u PYTHONPATH .venv/bin/modal run modal_train.py::loader_bench --name event --workers 4,8,16   # samples/s, CPU only
env -u PYTHONPATH .venv/bin/modal run modal_train.py::train --name event --run smoke --policy smolvla --steps 100 --batch 64 --workers 12 --gpu H100
```
Pass if: loss falls (preflight rule: last 3 logged values >= 15 % below the first 3), `[rc] input features reset`
lists every camera with `observation.images.goal` LAST, `[rc] idle trim` cut a plausible share, `data_s` is well
below `updt_s` in the log (else more workers or a local copy of the data).

## 3. Watch, do not just compute
Open 3 episodes in the visualiser (one short, one median, one long) and look at: does the goal image (last frame)
show the finished task, is the wrist camera the one that sees the part at grasp time, does the gripper close when
the part is grasped (sign of the gripper value).
