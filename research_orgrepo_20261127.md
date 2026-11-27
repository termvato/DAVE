# Organisers' public repo, read 27 Nov 2026

Source: https://github.com/whistlerobotics/ai-engine-hackathon-2026 (public, created 23 Nov, last commit on main
26 Nov 16:25 UTC; branch boyu/policy-recording). README says it is the policy runner and ROS 2 stack for the
hackathon test stand: UR12e + Robotiq 2F-140 + Orbbec Gemini 336 camera. All items below [read] by me on the repo.

## Policy API (API.md, crates/)
- The policy is an HTTP server. `POST /act` once per observation; reply covers the next 50 ms (20 Hz), or up to 16
  steps as an `action_chunk`. `GET /healthz` before load, `GET /readyz` -> `{ready, contract: "v0", schema_version: 2}`.
- Request: `episode_id`, `step`, `task_id` ("hidden" for non-public tasks), `images.top` = ONE 640x480 JPEG (base64),
  "This is the only camera"; `proprio`: joint_pos (6, rad, order pan, lift, elbow, wrist1-3), joint_vel (6),
  gripper (measured opening, 0 closed, 1 open), ee_pos (3, m, base frame), ee_quat (4, wxyz).
- NO instruction text and NO goal image in this request.
- Response: `joint_delta` values (6 floats, each in [-0.05, 0.05] rad, added to the joint COMMAND over 50 ms) +
  `gripper` (commanded opening 0..1, absolute). Or `action_chunk` of 1-16 joint_delta objects. Unknown fields
  rejected (except names starting with `_`). Echo `episode_id` and `step`, also as headers X-RC-Episode-Id, X-RC-Step.
  The same (episode_id, step) may be sent twice: return a valid action both times.
- Episode length: API.md says 300 steps (15 s), but the newest code says `STEPS = 600` (30 s) and wall-clock
  `BUDGET = 45 s` (crates/policy-runner/src/episode.rs:21-22, commit "Reduce episode length to 30s", 26 Nov).
  Episode fails as soon as the camera frame is missing or stale.
- Gripper: finger_joint 0.0 open to 0.695 closed, opening = 1 - finger/0.695 (crates/policy-contract/src/gripper.rs).
  A 23 Nov commit "Set lower grip force and speed limits".
- Demonstrations on the real arm are recorded by hand-guiding (freedrive) to JSON per episode, max 60 s.

## What this changes (inference, not checked with organisers)
1. This is the REAL-ARM interface (the top 3 final). The sim brief (3 cameras + instruction + goal image) may differ
   from it, or the sim may use the same contract. Ask at Q&A: does the SIM /act use this same schema v2?
2. If the sim uses the same contract: no goal image and no instruction, only task_id. Hidden tasks then have to be
   inferred from the scene alone (or task_id "hidden" gives nothing). The goal-image plan would be moot.
3. Action space is fixed: joint deltas with a hard 0.05 rad/step clip = 1 rad/s max per joint. Train in delta-joint
   space (or absolute targets converted to deltas and clipped). Speed is capped by this clip.
4. Chunk at most 16 steps (0.8 s) per call: the policy can predict 50 but must send <= 16.
5. One top camera on the real arm: a policy trained on 3 sim cameras + goal image will need the top view to match one
   of them, or must be trained to work from the top camera alone for the final.
