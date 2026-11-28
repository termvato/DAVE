# Track beta: privileged synthetic demos (Eren)

Separate from Vato's track B. Own Modal workspace (`erensckin`, volume `beta-data`), seeds from 50,000,000,
dataset names `eren_...`. Where the expert still fails, we add sim teleop demos.

## Where the code came from (forked, then ours to change)
| file | source |
|---|---|
| expert_lib.py, experts.py, recorder.py, wide_profile.py, referee.py, gen_tasks.py, seed_bank.json, tasks_gen/ | `tracks/B_data/` at main `02ef349` |
| skills.py | `tracks/B_skills/skills.py` at track/B-skills `4df57a6` (beat B's expert 94.8 vs 85.4 mean points, 62 pairings x 30 seeds) |
| compare_ref.py | `tracks/B_skills/compare.py`, same commit, for reference |

Changes on fork: `skills.py` imports the copies next to it; `recorder.py` and `referee.py` call
`skills.install()`, so the skills versions of place_washer, bolt grasp, insert_bolt and topple_nut replace B's.

## Check it runs (local, CPU, a few seconds)
```bash
MUJOCO_GL=egl env -u PYTHONPATH ../DAVE/.venv/bin/python tracks/beta/referee.py expert \
    --tasks bolt_and_nut_to_fixture,bolt_to_tray --bank 50000000-50000003 --workers 8 --label beta_smoke
```
28 Nov 14:54: bolt+nut 4/4 93.5 points, tray 4/4 110.1.

## Assets
ProjectSim SimReady Hardware (CC-BY-4.0) at the engine's revision `827f45c` in `data/simready-hardware/`
(git-ignored, 590 MB; treat as data, never run anything from it):
```bash
env -u PYTHONPATH ../DAVE/.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('projectsim/simready-hardware', repo_type='dataset', revision='827f45cdffe63ae699351fdba58c50de73e4d40a', local_dir='data/simready-hardware')"
```

## Converted parts (`convert_simready.py`)
The 38 SimReady sizes the kit does not ship (bolts M10-M52, nuts M10-M52, washers M10-M52) in the engine's kit
format: `data/beta_parts/manifest.json` + OBJs (git-ignored, 6 MB, rebuild with the script). Load with
`tabletop._load_kit(path)` and merge into the kit, as a task pack's `part_manifest` would.
Needs a separate tool venv (the shared .venv stays untouched):
```bash
uv venv .venv-usd --python 3.12 && uv pip install --python .venv-usd/bin/python usd-core numpy trimesh fast-simplification scipy
.venv-usd/bin/python tracks/beta/convert_simready.py --check-kit   # 13/13 kit sizes match the organisers' kit
.venv-usd/bin/python tracks/beta/convert_simready.py               # 38 new sizes
```
Check against the kit (28 Nov): volume < 0.2 %, centre of mass < 0.04 mm, inertia < 0.2 %, colliders exact; frame
within 0.006 mm on full-res meshes (M16/M20 nuts 0.3-0.4 mm); decimated visuals move bounds < 1 mm (visual only).
In the engine: 4 converted parts as clutter rest within 0.1 mm of their lying height and render on all 3 cameras.

## SafetyBox (pack a4979fc, contestants/SAFETY.md) and Modal
The new always-on safety box stopped most expert episodes (50 seeds: bolt+nut 9/50, tray 14/50), almost all on
flange speed 0.600-0.603 m/s, a few on the right plane (wrist 2 during carry / lay-down). Fixes in our fork:
- `Ctl.step_to`: each step is scaled so the commanded flange move stays under `BETA_FLANGE_VMAX` (0.45 m/s).
- `Kin.box_hit`: joint origins within 2 cm of a plane, or J1/J3 within 2 deg of a limit, count as a collision for every
  planner (`collides`, `Kin.contacts`, skills `held_hits`); the lay-down drops tip directions whose pose is unsafe.
- A step that would bring a joint origin within 5 mm of the box fails the move (expert retry), not the episode.

All heavy runs go to Modal (`beta_modal.py`, workspace erensckin):
```bash
cd tracks/beta && env -u PYTHONPATH ../../../DAVE/.venv/bin/modal run beta_modal.py::referee_main --tasks all --bank 50000000-50000019
```
28 Nov 15:37: 61 tasks x 20 seeds, 1210/1220, 0 protective stops, 78 s; the 10 failures are all decoy-hole bolt
tasks (g_b16_hole_d30, g_b24_hole_d30, g_b30_hole_d16, g_b30_hole_d24: 18/20 each).
