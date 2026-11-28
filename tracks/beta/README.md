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
