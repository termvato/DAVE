# 11 LIBERO pre-tests: execution horizon, wrist-only, instruction swap (27 Nov 2026, evening)

Rehearsal only. Public checkpoint, no training, nothing pushed, no Modal volume created, no weights kept.
Tags: [measured] = run by me tonight, [read] = read in code/model card, [inference] = my reading of the numbers.

## Bottom line

1. **Execution horizon: confirmed, and big.** SmolVLA executing 10 actions per chunk instead of the shipped 50
   raises LIBERO-10 success from 50 % to 71 % (100 paired episodes each, exact McNemar p = 0.0005). 5 actions gives
   73 %, not different from 10 (p = 0.75) and costs about 1.5x the policy time. [measured]
2. **Wrist-only: the model collapses.** Blanking the third-person camera drops LIBERO-10 from 71 % to 0 % (at 10
   actions) or 50 % to 8 % (at 50 actions; all 8 successes on one task). Blanking the wrist camera instead also gives
   0 %. Holding the third-person view frozen at the episode's first frame (an in-distribution image, just not live)
   gives 1 %. So this model needs the LIVE side view, not only a black-image-free input. [measured] It says nothing
   about a model trained wrist-only. [inference]
3. **Instruction swap: the policy follows language** (among instructions it was trained on). LIBERO-Goal (one scene,
   10 goals): with another task's instruction, the original task succeeds 0/100 and the swapped task succeeds
   82/100 (87/100 at 10 actions), about as often as when that task is asked normally (76 / 83 %). LIBERO-10 within
   one scene (tasks 0 and 1 share LIVING_ROOM_SCENE2): original 0/40, swapped 25/40 vs 24/40 native. [measured]
4. **Our loop matches stock `lerobot-eval`**: 50/100 (ours) vs 52/100 (stock) on the same LIBERO-10 episodes. [measured]
5. **pi0.5 not run**: `google/paligemma-3b-pt-224` (the tokenizer `lerobot/pi05_libero_finetuned` loads) is gated and
   the `termvato` account is not on its authorised list ("you are not in the authorized list"). SmolVLA only.
   [measured] **[ACTION]** Vato: open https://huggingface.co/google/paligemma-3b-pt-224 logged in as `termvato`,
   accept the licence; then the same script runs pi0.5 with `--policy lerobot/pi05_libero_finetuned` after one small
   change (pass the HF token as a Modal secret; see "Still untested").
6. Cost: about **$6 to $6.5** of the $10 cap (estimate from measured container time; billing report still empty).

## Setup

- Checkpoint: `lerobot/smolvla_libero` (revision `a24f1f38`, 12 Oct 2026; trained 25k steps, batch 32 on
  `lerobot/libero`, all 40 tasks; shipped `n_action_steps=50`, `chunk_size=50`; cameras named camera1/camera2, so
  the eval passes `rename_map` image->camera1 (third-person, agentview), image2->camera2 (wrist)). [read]
  Not used: `HuggingFaceVLA/smolvla_libero` (Sept 2025, ships `n_action_steps=1`, older tokenizer); it is the one
  behind the lerobot #5185 "SmolVLA 38/100" comment. [read]
- Sim: LeRobot 0.6.2 LIBERO env (hf-libero 0.1.5, MuJoCo 3.8.1, EGL on the Modal GPU), env defaults as `lerobot-eval`
  uses them (360x360 render, relative control, hard reset, fixed init states). One Modal A10G container per task.
- Pairing: every condition of a task runs the same 10 episodes = LIBERO init states 0..9, env seeds 1000+i, torch
  seed 1000+1000*task. Re-running base on LIBERO-10 task 0 gave the same 2/10 twice. [measured]
- Success = LIBERO's own `check_success` (BDDL goal predicates). For the swap, the swapped task's BDDL goal is parsed
  and evaluated in the same scene each step; the episode ends when either goal is met. LIBERO-Goal: all 10 tasks have
  identical objects and fixtures (checked with `--probe`), so every swap is well defined. No swapped-goal success
  happened before step 69 (i.e. none was already true at start). [measured]
- Intervals: Wilson 95 %. Paired comparisons: exact McNemar on discordant episodes.

## Results

### LIBERO-10 (Long), 100 episodes per condition (10 tasks x 10 init states)

| condition | what changes | success | 95 % Wilson | per task (0..9, of 10) |
|---|---|---|---|---|
| base | shipped: execute 50 actions per chunk, both cameras | 50/100 = 50 % | 40.4 to 59.6 | 2 3 4 8 4 7 6 3 5 8 |
| stock `lerobot-eval` (cross-check of base) | same, stock script | 52/100 = 52 % | 42.3 to 61.5 | 2 6 8 9 2 8 1 3 5 8 |
| h10 | execute 10 per chunk | **71/100 = 71 %** | 61.5 to 79.0 | 2 10 9 10 3 9 7 8 4 9 |
| h5 | execute 5 per chunk | 73/100 = 73 % | 63.6 to 80.7 | 3 9 9 10 5 10 6 7 4 10 |
| wrist | third-person camera black, 50 per chunk | 8/100 = 8 % | 4.1 to 15.0 | 0 0 0 8 0 0 0 0 0 0 |
| wrist_h10 | third-person camera black, 10 per chunk | 0/100 = 0 % | 0.0 to 3.7 | all 0 |
| side_h10 | wrist camera black, 10 per chunk | 0/100 = 0 % | 0.0 to 3.7 | all 0 |
| freeze_h10 | third-person view frozen at frame 0, 10 per chunk | 1/100 = 1 % | 0.2 to 5.4 | 0 0 1 0 0 0 0 0 0 0 |

Paired tests (same 100 episodes) [measured]:

| comparison | only first succeeds | only second succeeds | exact McNemar p |
|---|---|---|---|
| base vs h10 | 7 | 28 | 0.0005 |
| base vs h5 | 8 | 31 | 0.0003 |
| h10 vs h5 | 4 | 6 | 0.75 |
| base vs wrist | 44 | 2 | 3e-11 |
| h10 vs wrist_h10 | 71 | 0 | 8e-22 |
| h10 vs freeze_h10 | 71 | 1 | 3e-20 |

### LIBERO-Goal, 100 episodes per condition: instruction swap (task i gets the instruction of task i+1 mod 10)

| condition | success on ORIGINAL task | success on SWAPPED task |
|---|---|---|
| base (50 per chunk, own instruction) | 76/100 = 76 % (66.8 to 83.3) | n/a |
| h10 (own instruction) | 83/100 = 83 % (74.5 to 89.1) | n/a |
| swap (50 per chunk) | 0/100 = 0 % (0.0 to 3.7) | **82/100 = 82 % (73.3 to 88.3)** |
| swap_h10 | 0/100 = 0 % (0.0 to 3.7) | **87/100 = 87 % (79.0 to 92.2)** |

base vs h10 on LIBERO-Goal: 7 vs 14 discordant, p = 0.19 (a +7 point trend, not shown at 100 episodes).

### LIBERO-10 within-scene swap (tasks 0 and 1, same scene and objects), 20 init states each, 10 per chunk

| condition | original task | swapped task |
|---|---|---|
| h10, own instruction | 24/40 = 60 % (44.6 to 73.7); task 0: 6/20, task 1: 18/20 | n/a |
| swap_h10 | 0/40 = 0 % (0.0 to 8.8) | 25/40 = 62.5 % (47.0 to 75.8); 0->1: 16/20, 1->0: 9/20 |

## What the numbers say about the three claims

1. **"SmolVLA's 50-step open-loop default costs a lot; execute ~10"** (research_training_20261127.md, claim 4;
   paper ablation 51.8 -> 82.8, community +15 to +23). Our own number: **+21 points on LIBERO-10** (50 -> 71 %),
   inside the community range, smaller than the paper's +31. On LIBERO-Goal +7 (not significant). Going from 10 to
   5 bought nothing measurable. [measured] For the event: set `n_action_steps` to ~10 for any SmolVLA run, and test
   5 vs 10 vs 16 on our own task; the real runner caps a reply at 16 steps anyway. [inference]
2. **Wrist-only.** A two-camera model cannot drop its side view at test time: 0 to 8 %. A frozen (realistic) side
   image also fails (1 %), so it is not just the black image being out of distribution; the policy uses the live
   third-person view to act. Losing the wrist view is equally fatal (0 %). [measured] For the event: whatever
   cameras the scorer gives (sim: wrist + left + right; real arm: reportedly one wrist camera), the policy must be
   TRAINED on exactly that set; a camera cannot be dropped or blanked at deployment. Whether a wrist-only-trained
   policy is good enough needs its own training test. [inference]
3. **Language following.** On LIBERO the fine-tuned SmolVLA does read the instruction: with another trained task's
   instruction it does the other task about as well as normally (82-87 % vs 76-83 %), and the original task never
   (0/140 across both suites). [measured] This is language among TRAINED instructions in a trained scene. It does not
   contradict LangGap (pi0.5 0 % on NEW destination phrases): that is about unseen instructions, which we did not
   test. [inference] For the event: instruction (or task_id) conditioning does select the behaviour, so hidden tasks
   built from trained parts and phrasings are plausible; truly new phrasings are not supported by this test.

Side note: the only wrist-only successes (8/10) were on LIBERO-10 task 3 (bowl into bottom drawer) at 50 actions per
chunk, and none at 10. Ten episodes; I would not read anything into it. [measured]

## Speed and cost [measured]

- Per container (A10G, 2 CPUs), one condition of 10 episodes, median: LIBERO-10 110 to 165 s (hard reset of 10 envs
  25 to 55 s, sim 50 to 85 s, policy 14 s at 50 per chunk, 28 s at 10, 40 s at 5); LIBERO-Goal about 60 s.
  Model load about 20 s. Sim stepping, not the GPU, dominates; failures run to the 520-step limit and cost the most.
- With 10 containers in parallel, a 100-episode LIBERO-10 condition takes 3 to 5 min of wall time and about
  25 container-minutes (~$0.5 GPU + ~$0.1 CPU/memory).
- Total tonight: 247 measured container-minutes over 44 containers, plus ~1 min boot/scale-down each, ~4.9 h of
  A10G = ~$5.3 GPU + ~$1.1 CPU/memory = **~$6.4** (upper estimate; `modal billing report` still showed nothing).
  Under the $10 cap.

## Commands (run from /home/termvato/VatoLabs/reality-check-hack)

```bash
M="env -u PYTHONPATH .venv/bin/modal run modal_libero_eval.py"
$M --probe --suite libero_goal                                             # list tasks, goals, objects (CPU)
$M --suite libero_10 --conditions base --n-episodes 10 --task-ids 0         # smoke test, 1 container
$M --official --suite libero_10 --n-episodes 10                             # stock lerobot-eval cross-check
$M --suite libero_10 --conditions base,h10 --n-episodes 10
$M --suite libero_10 --conditions h5,wrist,wrist_h10,side_h10 --n-episodes 10
$M --suite libero_10 --conditions freeze_h10 --n-episodes 10
$M --suite libero_goal --conditions base,swap,h10,swap_h10 --n-episodes 10
$M --suite libero_10 --conditions h10,swap_h10 --n-episodes 20 --task-ids 0 --swap-shift 1
$M --suite libero_10 --conditions h10,swap_h10 --n-episodes 20 --task-ids 1 --swap-shift 9
env -u PYTHONPATH .venv/bin/python libero_analyze.py research_raw_20261127/libero_results libero_10:base libero_10:h10
env -u PYTHONPATH .venv/bin/python libero_analyze.py research_raw_20261127/libero_results/l10_swap
```

Options: `--policy <hub id>`, `--seed`, `--gpu` (default A10G), `--task-ids 0,3`, `--swap-shift k`. Condition names
are built from tokens joined by `_`: `hN` (execute N actions per chunk), `wrist` (third-person camera black),
`side` (wrist camera black), `freeze` (third-person held at frame 0), `swap` (instruction of task i+shift).
Keep different `--n-episodes` or task subsets in separate result folders: `libero_analyze.py` pools every JSON in a
folder by (suite, condition, task, episode).

## Files

- `modal_libero_eval.py`: the reusable script (custom paired loop `run_task`, stock `official_eval`, `probe_suite`).
- `libero_analyze.py`: pooled table, Wilson intervals, paired McNemar.
- `research_raw_20261127/libero_results/*.json`: per-episode rows (task, init state, condition, success,
  swapped-goal success, steps, timings). `l10_swap/` holds the 20-episode LIBERO-10 swap runs, `smoke/` the first test.

## What broke and how I fixed it

- hf-libero asks "custom path for the dataset folder? (Y/N)" on first import and crashed the image build
  (EOFError). Fix: `echo N | python -c 'from libero.libero import benchmark'` at build time.
- The first L4 run sat with 0 containers for ~8 min (no GPU scheduled, $0 spent). Switched to A10G, which started in
  under a minute. `--gpu L4` still works if L4 capacity returns.
- `lerobot/smolvla_libero` expects camera1/camera2; the env emits image/image2. Passing the checkpoint's own
  `rename_map` fixes it. Stock `lerobot-eval` needs `--rename_map` too: its default `{}` is passed as a preprocessor
  override and replaces the checkpoint's own map (`configs/eval.py:41`, `lerobot_eval.py` eval_main) [read, not run
  without it]. The cross-check above passed it.
- No edits to ~/VatoLabs/lerobot; perturbations live in the project script (own rollout loop calling LeRobot's
  `preprocess_observation`, env and policy processors).

## Still untested

- pi0.5 (`lerobot/pi05_libero_finetuned`, same revision as `_v044`): blocked by the gated PaliGemma tokenizer. After
  the licence is accepted, add `secrets=[modal.Secret.from_dict({"HF_TOKEN": ...})]` (or a named Modal secret) to
  `run_task`; `rename` must be "none" for pi0.5 (the script picks it from the policy name). pi0.5 is 7.5 GB, so
  expect A10G 24 GB to fit in bf16 but check; budget ~2x SmolVLA per condition.
- `n_action_steps=1` (the HuggingFaceVLA checkpoint's shipped value) and 16 (the real runner's maximum chunk).
- Other suites (Spatial, Object), more init states (LIBERO has 50 per task), more than one seed of policy noise.
- Unseen instructions (paraphrases, new object-target pairs): the swap here uses only trained instructions.
- A policy TRAINED wrist-only (the real question for the real arm).
- 256x256 env render (the training resolution) instead of lerobot-eval's 360x360 default.
