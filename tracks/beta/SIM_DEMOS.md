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

**Train on `action.clean`.** `action` is the next MEASURED state (real-data convention): its gripper is the measured
opening (about 0.2-0.5 on a held part, never 0), so a policy trained on `action` never squeezes. The expert's
command, with gripper 0 = squeeze, is `action.clean` (and `action.target` / `action.delta` in expert demos).

DAgger parts (`dagger.py`, `*_dagger_*_parts`): `action.clean` is the expert's label at every frame, whoever
acted; `action`, `action.target` and `action.delta` are what was EXECUTED (the policy's action on policy steps),
so only `action.clean` is a training target there. Extra columns: `observation.dagger_actor` (0 policy,
1 expert) and `observation.expert_age` (steps since the expert's plan restarted).
| `next.done` | 1 | last frame |
| `task` | text | the episode's instruction |

Sidecar `meta/rc_episodes_s<shard>.jsonl` per episode: seed, task id, instruction, profile (public / wide), recovery
start, room, fixture pose, clutter plan, execution noise, frames, engine score; from `eren_beta_v2` also `retries`
(expert retry phases: 0 = smooth first attempt; filter on it) and, for pairs, `pair_id` / `pair_role`.

Note: the judged run sends JPEGs; we store h264. Close but not byte-identical.

Datasets on `beta-data`: `<name>_parts/c<i>/`, each `c<i>` a valid LeRobot dataset (one per container; merge or
load as several roots). Load locally with `revision="v3.0"` and `HF_HUB_OFFLINE=1`.
- `eren_beta_t1k_parts` 957 demos (timing test)
- `eren_beta_10k_parts` 9,903 demos; `eren_beta_10k` the same merged into one dataset
- `eren_beta_v2_parts` ~10,000 demos with the fixed expert (`skills_fix.py`), 15 % paired, retries logged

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

**Paired episodes** (`gen_pairs.py`, `tasks_pairs/`, from `eren_beta_v2` on; `--pair-frac`, 15 % there): 11 scenes,
each recorded twice on the SAME seed (same layout, clutter, lighting, start, noise) with a different target, so the
instruction decides what to pick: smaller vs larger bolt into its hole (3 size pairs), smaller vs larger nut into its
pocket (3), bolt vs nut into the fixture (3), bolt vs nut into the tray (2). Saved only when both succeed. Sidecar:
`pair_id` (`<scene>:<seed>`, shared by both) and `pair_role` (`a` / `b`). Pairs get no drop / knock start (those
move the target). Expert on the 22 tasks: 1,078 / 1,100 (clutter + wide, 0 stops).

## How the scenes vary (per episode, all seeded)
1. **Engine variation profile.** 30 % of episodes use the judged `public` profile, 70 % a WIDER one
   (`wide_profile.py`, installed in-process as the engine's "eval" profile):

   | | public (judged) | wide (ours) |
   |---|---|---|
   | light azimuth | ±35 deg | ±70 deg |
   | light elevation | 55-78 deg | 45-85 deg |
   | light intensity | 0.85-1.15 | 0.65-1.35 |
   | colour temperature | 4800-6800 K | 3800-7800 K |
   | ambient | 0.9-1.1 | 0.75-1.25 |
   | table / fixture / part shade | ±6 / 6 / 4 % | ±12 / 12 / 10 % |
   | side camera jitter | ±1.5 cm, ±1.5 deg | ±4 cm, ±4 deg |
   | fixture pose | ±4 cm, ±15 deg yaw | ±6 cm, ±30 deg yaw |
   | rooms | workshop, office, industrial bay, real cell (both) | |
   | sky rotation | yes (both) | |
   The wrist camera is fixed to the bracket in both.
2. **Clutter** (`beta_clutter.py`, replaces the engine's clutter draw):
   - count: 80 % of episodes 0-4 parts (the judged amount), 20 % heavy with 5-12 parts.
   - parts: any of the 51 ProjectSim SimReady sizes (the kit's 13 + 38 converted by `convert_simready.py` into
     `data/beta_parts/`, git-ignored, rebuild with that script), bolts included (about 1 in 5 draws); 40 % of
     draws come from the judged clutter pool (M12-M20 nuts and washers).
   - look: one of the 4 dataset materials (nylon, stainless steel, brass, aluminium) or the engine's grey PLA
     (30 %). Visual only: mass stays PLA.
   - placement: one or two loose clusters 7-16 cm from the task parts, never on a goal part's grasp zone or
     touching task parts. With 4+ parts, 40 % of episodes stack 3-5 of them into a pile settled by physics.
     Clutter never covers the target part (the expert has no clear-the-pile skill).
3. **Jig colour:** half the episodes give the fixture body a random hue (saturation 0.35-0.9, value 0.45-0.95),
   half keep the real print's cyan.
4. **Start state** (prefix motions are NOT recorded; the demo starts after them):
   - 20 %: arm starts at a random collision-free joint pose near home (`arm_jitter`).
   - 15 % (when no jitter): recovery starts, split evenly: arm moved to a random pose with a random gripper
     opening (`arm_moved`), the goal part picked and dropped part way to the tray (`dropped`), the goal part
     knocked to a new pose nearby, sometimes on its side (`knocked`).
   - otherwise: the engine's home start.
5. **Execution noise:** in 50 % of episodes the executed joint targets get Gaussian noise (std 2-8 mrad per
   step); `action.clean` keeps the expert's intended target, so a policy can train on clean labels.
6. **Goal image:** rendered by the engine from the same episode (same clutter, pile, jig colour, lighting, camera
   jitter) with every goal part seated and the arm parked at home.

## Reproduce / record more
```
cd tracks/beta
modal run beta_modal.py::record_main --total 10000 --name eren_<name> --per-shard 6 --procs 8 --shards-per-container 8
```
(Eren's Modal workspace; ~211 containers, ~10 min, ~$1.85 per 1,000 demos measured.) Knobs: `--wide-frac`
(0.7), `--rec-frac` (0.15), `--clutter` (on), `--only task1,task2`. Expert success per task:
`modal run beta_modal.py::referee_main --tasks all --bank 50000000-50000049 --clutter --wide`.
