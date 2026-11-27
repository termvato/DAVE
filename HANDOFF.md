# Handoff for a new chat: Reality Check hackathon prep (written 27 Nov 2026)

Open the new chat in `~/VatoLabs/reality-check-hack`. `CLAUDE.md` there loads by itself and holds the instructions; the prompt at the bottom starts the work.

## Where things stand
- Event: Reality Check, London, Sat 28 Nov 12:00 to Sun 29 Nov 12:30. UR12e + Robotiq 2F-140, fastener sorting and
  seating, instruction + goal image + three cameras + joint state in, joint moves + gripper out at 20 Hz. Full brief,
  scoring arithmetic, Q&A questions and timeline: `PLAN.md`.
- Decisions (Vato, 27 Nov): follow the public FAQ rules (tools may be pre-built; no private data, no policy trained
  before the event; synthetic data made during the event is welcome). Assume Isaac Sim / Isaac Lab. Sim score first;
  a twin fitted from the provided data is a later pivot for the real-arm gap only.
- Vato's steer for the next step: the pilots were too far ahead. First do the research on HOW to train: recipes,
  data formulas (how much, what mix, what variation), and what decides success on tasks like these.

## What exists in this folder
| file | what | state |
|---|---|---|
| `PLAN.md` | one-pager for the weekend | current |
| `research_prep_20261127.md` | findings of four research agents + pilots (event rules, policy options, synthetic data, UR12e models) | current; many items marked unverified |
| `research_methods_20261123.md` | earlier methods shortlist (fine-tune recipes, checkpoint picking, chunk execution) | written before the task was known |
| `preflight.py` | checks stats, camera names, checkpoint settings, then a short training run | tested on SmolVLA, 60 steps PASS (loss 0.90 -> 0.55) |
| `score_checkpoints.py` | scores every checkpoint with lerobot-eval, Wilson intervals | written, NOT run (no sim checkpoint yet) |
| `augment.py` | lighting shared across views and goal image, per-camera shift/zoom/rotation | self-test passes (6 checks) |
| `modal_hello.py` | Modal GPU smoke test | ran on a T4, profile termvato |
| `.venv` | LeRobot 0.6.2 (local source ~/VatoLabs/lerobot) with dataset, training, evaluation, smolvla, pi, peft extras + modal | works; run with `env -u PYTHONPATH` |

Local facts: RTX 4070 8 GB; Isaac Sim 5.1 at `~/isaacsim`, Isaac Lab v2.3.2 at `~/IsaacLab` (has
`Isaac-Deploy-GearAssembly-UR10e-2F140-v0`; a headless zero-agent launch on 27 Nov loaded the scene with no
traceback and ran until its 9 min timeout; whether it stepped physics was not confirmed, and no grasp was tried); MuJoCo Menagerie has UR10e and Robotiq 2F-85 only. Modal budget: 25 dollars unless Vato says more.

## Not done
- No measurement of SmolVLA or pi0.5 inference time with 4 images; no offline-load test of pi0.5 with its gated
  tokenizer (Vato must accept the PaliGemma licence and run `hf auth login`).
- No Isaac demo generation, no goal-image-as-fourth-camera pilot.
- Open questions for Saturday's Q&A are listed in `PLAN.md`.

## Prompt to paste into the new chat
Follow CLAUDE.md in this folder. Start with its "First job": the wide, double-checked research on how to train the
policy (official and unofficial sources, Reddit included, benchmarks, recent breakthroughs), ending in a ranked plan.
