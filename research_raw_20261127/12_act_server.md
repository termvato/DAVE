# 12. Policy server (`act_server.py`) and runner twin (`contract_tester.py`)

27 Nov 2026, evening. Rehearsal tooling only, no weights trained, nothing pushed. Modal cost: $0 (nothing ran
on Modal). Local CPU only (the GPU was left to the Isaac agent).

## What works now
- `act_server.py`: the `/act` contract v0 / schema 2 server, stdlib HTTP (no new installs), with a pluggable
  `predict_chunk(obs) -> absolute joint targets (H x 6) + gripper (H)` interface, background inference,
  receding horizon, absolute-to-delta conversion against our own copy of the runner's joint command, delta
  clip, tracking cap, idempotent replies per (episode_id, step), gripper hysteresis, a configurable input
  adapter for a 3-camera + goal image + instruction sim variant. Policies: `DummyPolicy`, `ReplayPolicy`,
  `SlowPolicy` (test wrapper), `LeRobotPolicy` (any LeRobot checkpoint with its own pre/post processors).
- `contract_tester.py`: a Python twin of the organisers' Rust runner (timing, 100 ms global timeout, retry
  rules, reply validation, deltas applied to the command, tracking check, 45 s budget, 600 steps) driving a
  simulated arm (reference follows the trajectory points, joints follow with a 30 ms lag and a speed limit).
- `test_act_server.py`: 11 unit tests (including all 32 reply-validation cases from the organisers' wire.rs
  tests), an 11-case HTTP matrix with full 600-step episodes, and a LeRobot CPU check. All pass [measured].

Files: `act_server.py`, `contract_tester.py`, `test_act_server.py` in the project folder; logs and JSON in
`test_results/` (`act_matrix.json` holds every case with the tester reports and the server's own stats).

## Test results (all [measured], localhost, laptop CPU, final code)
Reply latency is what the runner twin measured from send to full reply (the runner is late after about 50 ms
and times out at 100 ms). Every run below has 0 replies over 50 ms and 0 over 100 ms unless stated.

| case | server | episode | latency p50 / p99 / max ms | late | retries | max tracking error |
|---|---|---|---|---|---|---|
| dummy_single | sine on the wrists, single-step replies | 600 steps, Completed, 30.05 s | 0.74 / 1.13 / 2.04 | 0 | 0 | 0.010 |
| dummy_chunk8 | same, `action_chunk` of 8 | 600, Completed | 1.37 / 2.01 / 2.41 | 0 | 0 | 0.010 |
| replay_single | replay of a 28 s pick-like trajectory | 600, Completed | 0.70 / 0.98 / 2.22 | 0 | 0 | 0.012 |
| replay_chunk10 | same, chunks of 10 | 600, Completed | 1.81 / 2.74 / 3.10 | 0 | 0 | 0.012 |
| slow300_sleep_single | 300 ms per chunk (sleep), execute 10 | 600, Completed | 0.79 / 1.20 / 2.17 | 0 | 0 | 0.037 |
| slow300_busy_single | 300 ms per chunk, Python busy loop holding the GIL | 600, Completed | 1.99 / 8.41 / 13.24 | 0 | 0 | 0.037 |
| slow300_busy_chunk8 | replay + 300 ms GIL-holding, chunks of 8 | 600, Completed | 2.51 / 5.87 / 13.39 | 0 | 0 | 0.012 |
| retries_dup_drop | 150 ms per chunk; tester discards 5 % of replies as timeouts and re-sends 10 % of steps | 600, Completed | 0.74 / 1.06 / 1.89 | 0 | 46 | 0.019 |
| multi_episode | replay + 120 ms per chunk, 3 episodes, start pose jittered 0.05 rad | 3 x 200, all Completed | 0.74 / 1.5 / 21 | 0 | 0 | 0.012 |
| blocked_with_cap | target 0.6 rad away on joint 0, obstacle stops joint 0 after 0.1 rad | 200, Completed | 0.71 / 1.13 / 1.65 | 0 | 0 | 0.200 (the cap) |
| blocked_no_cap (expected to fail) | same, cap disabled | Failed at step 8: "joint 0 is 0.300 rad from its command" | | | | 0.300 |
| real UR12e replay | joint trajectory of a real UR12e episode (public dataset frazier-z/ur12e_combined, episode 2, 15 fps resampled to 20 Hz) with its real wrist-camera frames (59 KiB JPEG) and gripper hysteresis (run before the wait fix, which does not affect an instant policy) | 600, Completed | 0.67 / 1.03 / 1.88 | 0 | 0 | 0.017 |
| SmolVLA base on CPU | `LeRobotPolicy`, `lerobot/smolvla_base`, offline, 7-13 s per chunk | 400, Completed | 0.90 / 26 / 26 | 0 | 0 | 0.000 |

- Slow policy (the point of the background design): with 300 ms per chunk every reply was under 14 ms even with
  the inference holding the GIL; the first 6 steps of each episode hold while the first chunk computes, then
  the plan runs. Server-side handling time p50 0.14-0.4 ms.
- Retries: 68 steps were sent twice and the second reply was byte-identical every time (0 mismatches); 46
  injected timeouts were retried and the command stayed in sync (episode completed, tracking error 0.019).
- Replay fidelity: the runner twin's command equals the recording exactly (max error 0.0000 rad, single-step and
  chunked, and 0.0 rad for the real UR12e episode); with a 300 ms policy and chunks of 8 the max error is 0.0019 rad
  (from the 6 hold steps at the start, caught up within the clip).
- The cap works: the same push into an obstacle fails the episode in 8 steps without it and completes with it.
- SmolVLA base: loads offline in 6-7 s, chunk (50, 6) finite, no gripper output (NaN -> keeps the last gripper
  command). Its chunks are 7-13 s old when they arrive, past the 50-step horizon, so they are never executed:
  the server held for all 400 steps and stayed responsive. Shapes only; its actions belong to another robot.
- Unit tests (11): reply validation matches all 32 cases in wire.rs's tests; retry returns identical bytes;
  unknown request fields accepted; clip and cap (command never more than 0.2 from the measured joints, exact
  bound reached); cap pulls a far command back; absolute targets reproduced exactly by cumulative deltas;
  NaN chunks and policy exceptions give valid holds; new episode resets; chunk replies never exceed 16 or the
  chunk; hysteresis sequence 1,1,0,0,0,1,1,0 for openings 1,.5,.39,.5,.59,.61,.45,.2; adapter for a 3-camera +
  goal + instruction request and a custom field map.

## Rules in the organisers' code (all [read], repo whistlerobotics/ai-engine-hackathon-2026, main at commit
66dd8854, 26 Nov 16:25 UTC "Reduce episode length to 30s and make camera consumed by default")

Paths are relative to the repo root. Line numbers are from that commit.

### Timing and episode (crates/policy-runner/src/episode.rs, policy.rs)
| rule | where |
|---|---|
| 600 steps per episode (30 s at 50 ms). API.md still says 300 (15 s): the code is newer. | episode.rs:21, API.md:5 |
| 45 s wall-clock budget per episode, checked before every attempt and in every 5 ms sleep slice; over it the episode fails "not completed within 45 s". | episode.rs:22, 25, 287-306 |
| Tracking error: at EVERY observation (also on retries) max over joints of abs(q_cmd - measured) above 0.25 rad fails the episode. q_cmd at that moment already includes the whole previous reply. | episode.rs:23, 250-285 |
| q_cmd starts at the measured joints at episode start; afterwards it is only ever q_cmd + deltas (never reset to measured). | episode.rs:172, 188-201 |
| The first action starts one step (50 ms) after its observation. If the reply arrives after the planned start it is "late": counted, not fatal, the schedule slips to "now". | episode.rs:174, 178-184 |
| The next request is sent right after the last action of the previous reply is started, so every reply (single or chunk) has about 50 ms before it is late. | episode.rs:176-208 |
| A chunk is applied in order with no observation in between; it is cut to the steps left in the episode. The `step` of the next request = steps applied so far. | episode.rs:186-187, 222 |
| The whole chunk becomes ONE trajectory sent at the first action's time (points 50 ms apart, velocities = average per step), and q_cmd jumps to the chunk's final target at once. The gripper gets one command per step at that step's time. | episode.rs:188-204, ros.rs:240-253, 309-320 |
| The controller starts each trajectory from the previous reference and may end in motion (no 20 Hz judder). | robot/ur_overrides.yaml:13-14 |
| `/act` has a 100 ms GLOBAL timeout (connect + send + receive). | policy.rs:11, 174-181 |
| Timeouts and connection errors are retried (same episode_id and step, NEW observation and image), at most every 20 ms. | policy.rs:14-21, episode.rs:28, 215-240 |
| Any other failure fails the episode at once: non-200 status, malformed JSON, any contract violation. A 500 is NOT retried. | policy.rs:196-199, episode.rs:241-246 |
| `/healthz` and `/readyz` are polled with a 1 s timeout, once per second, only outside episodes. Healthz: any 200 = up. Readyz: `ready` bool; usable only if `contract == "v0"` and `schema_version == 2`. An episode cannot start unless readiness is Ready. | policy.rs:12, 96-133, 162-172; main.rs:33, 142-163; app.rs:217-233 |
| episode_id is milliseconds since the Unix epoch, as a string. | episode.rs:323-329 |
| Default policy URL http://127.0.0.1:8000; no HTTP proxy. | main.rs:42-43, policy.rs:144-145 |
| Arm and gripper states must be at most 100 ms old, the camera frame too, and the frame must be a 640x480 JPEG, else the episode fails (not something the policy controls). | ros.rs:41-43, 208-221, 281; policy-contract/src/image.rs:1, 17-29 |
| Episodes start from START_POSE [-3.1477, -1.6507, -2.4943, -0.6170, 1.4267, -4.5194] within 0.02 rad (moved there at pi/10 rad/s). | worker.rs:16-19, app.rs:18, 91 |
| After the episode the arm holds where it is. | episode.rs:209-210, 316-319 |

### Reply format (crates/policy-contract/src/wire.rs, `validate`, lines 115-159)
| rule | where |
|---|---|
| Body must parse as `{episode_id: string, step: unsigned int, action}`. `step` 7.0 or "7" is malformed. | wire.rs:40-47 |
| Unknown fields rejected at every level (top, action, chunk, each chunk action) unless the name starts with `_`. | wire.rs:123, 138, 162, 197-204 |
| `episode_id` and `step` echoed in the body, and in headers `X-RC-Episode-Id`, `X-RC-Step` (exact string match; a missing header fails). | wire.rs:124-129 |
| `action.type` is `joint_delta` or `action_chunk`; nothing else (no Cartesian). | wire.rs:49-59 |
| `values`: exactly 6 JSON numbers, finite, abs <= 0.05 (exactly 0.05 is allowed). null, strings, 1e400 are malformed. | wire.rs:5, 164-171, 186-195, 270-271, 297-309 |
| `gripper`: finite, in [0, 1], absolute commanded opening (0 closed, 1 open). | wire.rs:172-182, API.md:71 |
| `action_chunk`: 1 to 16 actions, each with `"type": "joint_delta"`; `chunk_len` optional, must equal len(actions) if present. No nesting. | wire.rs:6, 61-66, 133-157 |
| The whole reply is validated before any of it is applied. | wire.rs:109-110 |
| API.md:75 says "the trained policy does not send [action_chunk]": the organisers' own trained policy answers single steps. | API.md:73-75 |

### Units and geometry (policy-contract/src/gripper.rs, kinematics.rs)
| rule | where |
|---|---|
| Gripper opening = clamp(1 - finger_joint / 0.695); finger command = (1 - opening) x 0.695 rad. | gripper.rs:5-15 |
| Joint order: shoulder pan, shoulder lift, elbow, wrist 1, 2, 3. | lib.rs:14-25 |
| `ee_pos`/`ee_quat` = palm pose in base_link from the published UR12e DH, quaternion wxyz with its largest component positive. | kinematics.rs:11-46, 56-88 |
| The REAL arm has a 24.4 mm wrist bracket turned -22.5 deg (it also carries the camera); the training simulation has the gripper straight on the flange. The contract's example pose is the simulation's. | kinematics.rs:48-54, 248-268 |
| Stand-in server notes: HTTP/1.1 keep-alive, and Nagle off ("with Nagle's algorithm the body would wait ~40 ms for the client's delayed ACK"). | test-policy.py:376-381 |
| Recordings (hand-guided demos): JSON per episode, `steps[].proprio` (contract fields), `gripper_command`, `images.top` base64, `step_s` 0.05. | crates/record/src/file.rs:13-31, 35-92 |

### What these rules mean for us [inference]
1. Never return non-200 to `/act`: a 500 ends the episode; a hold (zero delta) costs one step. The server
   catches every internal error and answers a valid hold.
2. The real deadline is 50 ms, not 100 ms: after 50 ms the reply is late and the episode slips; after 100 ms it
   is a timeout and a retry. 600 steps must fit in 45 s, so on average no more than 25 ms of slip per step.
3. The tracking check uses the runner's COMMAND, which keeps adding our deltas even if the arm is blocked
   (contact, holding a part against the fixture). A policy that pushes into contact for about 5 steps at full
   speed fails the episode. The server's cap prevents this (demonstrated below).
4. With chunk replies, the observation that gets checked comes after the whole chunk's targets are commanded.
5. The 0.05 rad/step clip limits every joint to 1 rad/s.
6. Joint-space policies trained in the organisers' sim will see a different palm pose on the real arm (bracket:
   24.4 mm longer, 22.5 deg twist about the tool axis). Worth asking at Q&A whether the sim has the bracket.

## Design of act_server.py
- HTTP: stdlib `ThreadingHTTPServer`, HTTP/1.1 keep-alive, `TCP_NODELAY`, both chunked and Content-Length request
  bodies, `/healthz` (200 `{}` from the first second, before weights load), `/readyz` (`ready` false until the
  policy is loaded and warmed up, then `{ready: true, contract: "v0", schema_version: 2}`), `/act`, plus `/stats`
  (latency and counters, for us). Chosen over FastAPI/uvicorn: no install, no event loop to block, same stack
  the organisers' stand-in uses.
- Request parsing is tolerant: unknown fields anywhere are ignored, missing optional fields get defaults. Only
  a request without episode_id/step gets a 400 (it cannot be echoed; the runner always sends both).
- Input adapter: every observation field is looked up from a list of dotted paths (first match wins); images by
  camera name (`top`, `wrist`, `left`, `right`, `goal`) with guesses for a 3-camera + goal-image + instruction
  variant. Override with `--adapter '{"images": {"wrist": "obs.cams.hand"}, "instruction": "lang"}'` or a JSON file.
  Images decode lazily (base64 JPEG/PNG, data URIs, or raw arrays), only in the inference thread.
- Episode state: a new episode_id resets the command to the measured joints, clears the chunks, and the policy's
  `reset()` runs before its next chunk. A step that does not follow the previous reply resyncs the command to
  the measured joints (logged; should never happen with the real runner).
- Inference thread: one worker runs `predict_chunk` on the latest observation; results from an old episode are
  dropped. A new chunk is started when `execute_n` steps have passed since the last one was started, or early
  when the current chunk would run out before a new one can arrive (latency tracked as a moving average).
- `/act` never runs the model. It answers from the newest finished chunk at index (step - chunk's observation
  step), so a chunk that took d steps to compute starts at its d-th action (the naive asynchronous scheme;
  optional linear cross-fade `--blend-steps`). If no chunk covers the step it waits up to `--wait-ms` (25 ms)
  only when the in-flight chunk is expected within that time, otherwise it holds at once.
- Absolute target to delta: delta = clip(target - q_cmd, +-0.05); new command clipped into measured +- track_cap
  (0.2 by default); delta recomputed, re-clipped, rounded to 6 decimals; our q_cmd advances by exactly the sent
  (rounded) delta, so it stays bit-for-bit equal to the runner's sum. `--cap-lag-steps k` relaxes the cap for
  chunk replies by assuming the arm follows the command k steps behind (faster chunks, but unsafe when the arm
  is blocked; untested).
- Reply: `--reply-chunk 1` (default) sends one `joint_delta` per call, so every step uses the freshest
  observation; `--reply-chunk k` (<=16) sends an `action_chunk` of up to k planned actions (never more than the
  chunk covers; a hold is always a single step so the next observation comes 50 ms later).
- Idempotency: every reply's exact bytes and headers are cached per (episode_id, step) for the episode; a retry
  gets the same bytes, and the command is advanced only once.
- Gripper: model output mapped to opening (`--gripper-in opening|closedness|finger_rad`), clipped to [0, 1];
  NaN keeps the last command; optional hysteresis (`--gripper-hysteresis`: close when opening < 0.4, open when
  > 0.6, outputs 0/1).
- Safety: NaN rows in a chunk become holds; policy exceptions are logged and the server holds; numbers are
  serialised with `allow_nan=False`.
- `sys.setswitchinterval(0.001)` so Python-heavy inference cannot hold the GIL away from the HTTP thread for long.

## How to plug a model in
1. A LeRobot checkpoint (SmolVLA, pi0, pi0.5, ACT, ...), loaded offline:
   ```
   env -u PYTHONPATH .venv/bin/python act_server.py --policy lerobot --checkpoint /weights --device cuda --offline \
     --camera-map observation.images.wrist=top --state-keys joint_pos,gripper \
     --action-mode absolute --gripper-index 6 --gripper-in opening --execute-n 10 --reply-chunk 1
   ```
   - `--camera-map` maps each policy image key to a server camera; unmapped keys get zeros or
     `--missing-camera top` (a copy). For the 3-camera sim: `observation.images.wrist=wrist,observation.images.left=left,...`
     and the goal image as `observation.images.goal=goal`.
   - `--state-keys` builds observation.state from `joint_pos, joint_vel, gripper, ee_pos, ee_quat, q_cmd,
     state_extra` (default from the checkpoint's state size: 6 -> joint_pos, 7 -> joint_pos+gripper).
   - `--action-mode absolute` if the dataset's action is the joint target; `delta` if actions are relative to the
     observed joints; `step_delta` if each action is a per-step change. LeRobot relative-action processors inside
     the checkpoint are applied by its own postprocessor.
   - `--gripper-in finger_rad` if the dataset stores the 2F-140 finger joint (0 open .. 0.695 closed);
     `closedness` if 1 means closed; `--gripper-index -1` if the model has no gripper output.
   - `--instruction` is the fallback text when the request carries none (`task_id` is used otherwise).
   - The tokenizer and any backbone config the policy fetches by name (SmolVLA loads
     `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`) must be in the offline cache or the weights folder.
2. Any other model: subclass `Policy` with `load()`, `reset()` and `predict_chunk(obs) -> Chunk(targets, gripper)`.
   `obs` has `joint_pos`, `joint_vel`, `gripper`, `ee_pos`, `ee_quat`, `instruction`, `task_id`, `step`,
   `q_cmd` (our command), `q_start`, `image(name)` (HxWx3 uint8 RGB), `raw` (the request). Add it to `make_policy`.
3. Check it: `env -u PYTHONPATH .venv/bin/python contract_tester.py --url http://127.0.0.1:8000 --episodes 3`
   (add `--dup-prob 0.1 --drop-prob 0.05` for retries, `--video file.mp4` or `--frames-dir` for real frames,
   `--block-joint 1` for contact). It exits 0 only if every episode completes.
4. Pick settings from the measured inference time L (in steps of 50 ms): need horizon H >= execute_n + L + 1.
   SmolVLA at 161 ms on an H100 (measured earlier) is L = 4: `--execute-n 10` uses actions 4..13 of each 50-step
   chunk. If the runner is far from the server (network round trip above about 20 ms), use `--reply-chunk 8`
   so a late reply happens at most once per 8 steps.

## Commands to rerun
```
cd ~/VatoLabs/reality-check-hack
env -u PYTHONPATH .venv/bin/python test_act_server.py unit          # 11 tests, seconds
env -u PYTHONPATH .venv/bin/python test_act_server.py integration   # 11 HTTP cases, about 6 min; test_results/act_matrix.json
env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python test_act_server.py lerobot   # SmolVLA base on CPU, shapes
# one server + the runner twin by hand
env -u PYTHONPATH .venv/bin/python act_server.py --policy dummy --slow-ms 300 --port 8000 --debug-fields &
env -u PYTHONPATH .venv/bin/python contract_tester.py --url http://127.0.0.1:8000
```

## What broke and how it was fixed
- The public UR12e dataset video is AV1, which this OpenCV build cannot decode: the tester falls back to PyAV.
- First version waited the full 25 ms on every call when inference was slower than the chunk (SmolVLA on CPU:
  every reply 26 ms). Fixed: it waits only if the in-flight chunk is expected within the wait window
  (300 ms policy: worst reply went from 32 ms to 2-13 ms).
- The LeRobot test process hung at exit ("terminate called without an active exception") because the
  inference daemon thread was inside torch during interpreter shutdown. Stopped by PID; the test and the server
  now end with `os._exit` after flushing.
- The real-data run used a 79 MB download (data parquet + one AV1 wrist video of frazier-z/ur12e_combined) kept in
  the session scratchpad, not the project. To redo it, download those two files with `hf_hub_download` and run
  `act_server.py --policy replay --replay ep2_state.npy --replay-fps 15 --replay-gripper-col 6 --gripper-in
  closedness --gripper-hysteresis` and `contract_tester.py --video <file-004.mp4>` (ep2_state.npy = episode 2's
  `observation.state[:, :7]`).

## Still untested
- The organisers' Rust runner itself (needs ROS 2; no Rust toolchain on this machine). The Python twin's reply
  validation agrees with all 32 cases in wire.rs's own tests; timing and retry logic are a reading of
  episode.rs and policy.rs, not a side-by-side run.
- A real model on a GPU through the server (only SmolVLA base on CPU, whose 13 s chunks are always stale, so
  the run only shows the server stays responsive and never executes stale actions).
- Network distance: all runs were on localhost. Over a real network the upload of a ~60-95 KB base64 frame per
  call adds to every reply.
- Running under Modal (`@modal.web_server(8000)` should work as it is a plain process on a port).
- `--cap-lag-steps`, `--blend-steps`, the `lerobot:` replay source, and the sim-variant adapter against a real
  sim request (field names are guesses until the organisers publish them).
