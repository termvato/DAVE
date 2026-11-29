# Track beta sim demos: settings and scene variation (for agents using the data)

Owner: Eren (track beta, branch `track/beta-datagen`). Everything here is in `tracks/beta/`. Data lives on Modal,
workspace `erensckin`, volume `beta-data`. This file describes the code as of 28 Nov 2026 evening; the code wins if
they disagree.

## What the demos are
- A privileged-state scripted expert (true part and seat poses, no vision) drives the organisers' MuJoCo engine
  (`rc_engine`, contestant pack) only through the public action contract: joint deltas clipped to 0.05 rad per
  50 ms step plus a gripper value in [0, 1]. Expert: `experts.py` + `expert_lib.py` (from track B), with
  `skills.py` (B-skills), `skills_washer.py` and `skills_stand.py` overriding parts of it.
- Safety: the expert treats the SafetyBox (`contestants/SAFETY.md`) as an obstacle with 2 cm / 2 deg margins, caps
  flange speed at 0.45 m/s (limit 0.6), and the commanded target may lead the measured flange by at most 4 cm.
  0 protective stops in the last 5,050-episode test.
- Only successful episodes are saved (engine success test). Expert success over 101 tasks x 50 seeds with clutter
  and the wide profile: 94 % (`referee_runs/*beta_map_v4_merged*`).
- Seeds: `50,000,000 + shard x 1,000,000 + i`, never shared with track B's seeds.

## Format (LeRobot v3, codebase v3.0, 20 fps; same names as the organisers' real dataset)
| feature | shape | meaning |
|---|---|---|
| `observation.state` | 7 | 6 joints (rad) + gripper opening (0 closed, 1 open) |
| `observation.velocity` | 6 | joint velocities |
| `action` | 7 | the NEXT frame's `observation.state` (as in the real data: action[t] == state[t+1]) |
| `action.target` | 7 | commanded absolute joint target after the step + gripper command |
| `action.delta` | 7 | applied joint increment (what `/act` returns) + gripper command |
| `action.clean` | 7 | the expert's intended target before execution noise (clean label) |
| `observation.images.{wrist,left,right}` | 360x640 | the engine's policy cameras, h264 crf 18 |
| `observation.images.goal_{wrist,left,right}` | 360x640 | this episode's goal views (what `/act` sends as `goal`), repeated every frame |
| `observation.task_id` | 1 | 0 bolt_to_tray, 1 bolt_and_nut_to_fixture, 2 anything else |
| `next.done` | 1 | last frame |
| `task` | text | the episode's instruction |

Sidecar `meta/rc_episodes_s<shard>.jsonl` per episode: seed, task id, instruction, profile (public / wide), recovery
start, room, fixture pose, clutter plan, execution noise, `variation` (every drawn value), frames, engine score.

Note: the judged run sends JPEGs; we store h264. Close but not byte-identical.

Datasets on `beta-data`: `<name>_parts/c<i>/`, each `c<i>` a valid LeRobot dataset (one per container; merge or
load as several roots). Load locally with `revision="v3.0"` and `HF_HUB_OFFLINE=1`.
- `eren_beta_t1k_parts` 957 demos (timing test)
- `eren_beta_10k_parts` ~10,000 demos (running 28 Nov evening)

## Task mix (`mix.py`, 101 tasks)
| family | share | examples |
|---|---|---|
| bolt into its hole | 20 % | each bolt into its hole, alone or with a decoy bolt |
| nut into a pocket | 20 % | own pocket, larger pocket, small nuts M16 / M20, with or without decoy |
| any part into the tray | 15 % | bolts, nuts, washers; bolts stood upright on their head |
| washer onto a standing bolt | 15 % | with and without a decoy washer |
| other | 20 % | washer over a hole, bolt through a washer, bolt + nut pairs, cross fits |
| long horizon | 10 % | several goals, three-part stacks, ordered versions |
Tasks: the 2 public ones, `tasks_gen/` (track B's coverage tasks) and `tasks_beta/` (ours, `gen_tasks_beta.py`).
Left out: M12 nut into any pocket (the engine's pocket floor lets it sink and tilt).

## How the scenes vary (per episode, all seeded)
Everything is in `vary.json` (axes, their values and sources, presets, the wider profile) and applied by `vary.py`,
which the evaluator (`tracks/D_eval/dave_eval.py --noise`) uses too. The recorder runs the preset `data`:
1. **Engine profile:** 30 % of episodes the judged `public` profile, 70 % our wider one (`wide_profile` in
   `vary.json`: light, tints, side cameras ±4 cm / ±4 deg, fixture ±6 cm / ±30 deg, all four rooms). The wrist
   camera is fixed to the bracket in both.
2. **Clutter** (`clutter`, `clutter_heavy`, `clutter_pile`, `clutter_sizes`): 0-4 parts, 5-12 in 20 % of episodes,
   in one or two loose clusters 7-16 cm from the task parts, never on a goal part's grasp zone; with 4+ parts,
   40 % get a pile of 3-5 settled by physics. Any of the 51 SimReady sizes (the kit's 13 + 38 converted into
   `data/beta_parts/`, git-ignored, rebuild with `convert_simready.py`), bolts about 1 in 5, 40 % of draws from
   the judged pool; one of 4 metal looks or grey PLA (30 %). Visual only: mass stays PLA.
3. **Fixture colour:** always the real print's cyan (the `jig_colour` axis, random hue, is off since 28 Nov night; `eren_beta_t1k` still has it in half its episodes). Its brightness and the light's colour vary with the profile.
4. **Start state** (`start_arm`, `start_recovery`; the expert acts before step 0, unrecorded): 20 % from a random
   collision-free arm pose near home; 15 % after a mishap, split evenly: arm at a random pose with a random
   gripper opening, goal part picked and dropped part way to the tray, goal part knocked to a new pose.
5. **Execution noise** (`exec_noise`): in 50 % of episodes the executed joint targets get Gaussian noise (std
   2-8 mrad per step); `action.clean` keeps the expert's intended target.
6. **Goal image:** rendered by the engine from the same episode (same clutter, pile, colour, lighting, camera
   jitter) with every goal part seated and the arm parked at home.
The sidecar's `variation` field holds what each episode drew (also the engine's own draw: room, fixture pose,
camera shifts, part positions).

## Reproduce / record more
```
cd tracks/beta
modal run beta_modal.py::record_main --total 10000 --name eren_<name> --per-shard 6 --procs 8 --shards-per-container 8
```
(Eren's Modal workspace; ~211 containers, ~10 min, ~$1.85 per 1,000 demos measured.) Knobs: `--wide-frac`
(0.7), `--rec-frac` (0.15), `--clutter` (on), `--only task1,task2`. Expert success per task:
`modal run beta_modal.py::referee_main --tasks all --bank 50000000-50000049 --clutter --wide`.
