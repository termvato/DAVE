# Step-0 census: what the simulator's first observation reads (29 Nov, for issue #50, asked on #99)

Question: is the simulator's first joint reading one constant vector with zero velocity, so that the real arm
(first reading 1e-5 to 1e-3 rad off the home pose, about 1e-3 rad/s of velocity noise at rest) can be recognised at step 0?

## Result [measured]
960 starts: 60 tasks (dev 16, hard 16, sweep 26, the two public tasks), the evaluator's 8 stratified seeds per task,
every seed on the public and on the wide profile (480 each).

| | Value |
|---|---|
| Distinct joint vectors | 1 |
| The vector (Linux) | `[-2.9320279878138145, -1.2789594204432009, -2.0761594414730618, -1.3655259247614349, 1.5704740055981032, 0.615173306957949]` |
| Largest difference between two starts, per joint | 0.0 on all six |
| Offset from `HOME_Q` | up to 4.4e-7 rad (joints 2 and 3): the engine runs 40 physics steps after homing (`tasks/tabletop.py`, `_initial_state`) |
| Largest absolute joint velocity | 1.57e-5 rad/s (joint 3); per joint 4.6e-7, 4.1e-6, 1.6e-5, 6.8e-6, 1.2e-7, 3.0e-9. Not zero |
| Distinct velocity vectors | 2, differing by at most 5e-17 rad/s |
| Gripper | one value, 0.9967845165201435 |
| Our start-pose axes (`start_home`, `home_deg`, `start_arm`) | off: `vary.py` is not in front of the engine |
| Linux against macOS, joint vector | identical on joints 1 to 5; joint 6 differs by 1.1e-16 rad (332 starts in both) |
| Linux against macOS, velocities and gripper | velocities within 2e-15 rad/s; gripper identical |

Reading: a real-arm detector must compare with a tolerance (the first reading is not exactly home, the velocity is
not exactly zero, and the last digit depends on the platform). Any threshold above about 1e-6 rad on position or
1e-4 rad/s on velocity separates the simulator's constant start from the real arm's measured noise.

## How it was run
- `step0_linux.jsonl`: Modal, the judged policy image (Linux), CPU containers (4 cores, 16 GB), MuJoCo as in the
  image. The engine's environments are built in process with rendering off and reset with the calls the engine's
  server makes (`configure_episode("three_view", 1200)`, then `reset(seed)` or `reset(seed, options={"profile": "eval"})`).
  The HTTP server and the renderer are not in this path; neither touches the physics state the reading comes from.
- `step0_macos_partial.jsonl`: 332 starts through the engine's own HTTP server with rendering (`/reset` as the judged
  runner sends it), MacBook (Apple silicon, 10 cores, 24 GB, heavily loaded), MuJoCo 4.0.1. Stopped early (the
  laptop could not carry it). It agrees with the Linux run on every start both have, which also checks the
  in-process path against the server path.
- Wide profile: `tracks/beta/vary.json` `wide_profile` plus the evaluator's extras (mild rewording, extra clutter).
  The extra clutter is cut to 4 parts per task because the engine refuses more (`parse_clutter`).
- Not covered: the organisers' own judging machines (same image, other hardware).
