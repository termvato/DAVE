---
license: cc-by-4.0
private: true
tags: [lerobot, robotics, synthetic, reality-check]
---
# eren-beta-sim-t1k: track beta sim demos (957 episodes)

Private, team DAVE only. Reply to Vato's issue asking for data for perception (side cameras).

## What is here
957 successful demos from a privileged-state scripted expert in the organisers' MuJoCo engine (`rc_engine`,
contestant pack), 101 tasks (the 2 public ones plus generated bolt / nut / washer / tray tasks). 20 fps,
LeRobot v3 (codebase v3.0), same feature names as the organisers' real dataset.

- `c0/` ... `c9/`: each folder is a complete LeRobot dataset (one per Modal container). Load each as its own root,
  or merge them. Load locally with `revision="v3.0"` and `HF_HUB_OFFLINE=1` after download.
- Per folder, `meta/rc_episodes_s<shard>.jsonl`: per episode seed, task, instruction, profile (public / wide),
  room, fixture pose, clutter plan (part sizes, materials, pile), execution noise, score.

## Against your list
| you asked for | here |
|---|---|
| images from all 3 cameras | yes: `observation.images.{wrist,left,right}`, 360x640 h264 (crf 18), every frame; plus `observation.images.goal_{wrist,left,right}` (the episode's goal views, constant per episode) |
| part labels, masks or poses | not per frame yet. Per episode only: which parts are in the scene (task parts + clutter sizes and materials) and the fixture pose, in the sidecar jsonl. Per-frame part poses and per-camera segmentation masks can be added to the recorder; ask Eren |
| real cell or photoreal sim | no, MuJoCo only (the engine's own renderer and rooms) |
| generator script | yes: `tracks/beta/` on `main` of termvato/DAVE; format and every variation in `tracks/beta/SIM_DEMOS.md` |

## Side-camera variation (why it may help a segmenter)
- 30 % of episodes use the judged `public` profile (side cameras jittered ±1.5 cm / ±1.5 deg); 70 % a wider one
  (±4 cm / ±4 deg, fixture ±6 cm / ±30 deg yaw, wider light range). Four rooms. The wrist camera is fixed.
- Clutter: 80 % of episodes 0-4 parts, 20 % 5-12; any of the 51 ProjectSim SimReady sizes (bolts too); looks in
  nylon, stainless steel, brass, aluminium or grey PLA; clustered near the task parts, sometimes piled.
- Fixture (jig) colour: half the episodes a random hue, half the real cyan.

## Other features
`observation.state` (6 joints + gripper opening), `observation.velocity`, `action` (= next state, as in the real
data), `action.target`, `action.delta` (what `/act` returns), `action.clean` (the expert's target before execution
noise), `observation.task_id`, `next.done`, `task` (instruction).

Parts: ProjectSim SimReady Hardware, CC-BY-4.0 (revision 827f45c).
