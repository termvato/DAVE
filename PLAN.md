# Reality Check hackathon: one-pager (rewritten 27 Nov 2026 from the event page Vato pasted)

## Facts from the event page
- Robot: UR12e + Robotiq 2F-140. Task family: pick, place and seat bolts, nuts and washers into a fixture (tray, holes,
  hex pockets). Public tasks to practise on, hidden tasks to prove generalisation.
- Policy input each step: instruction, goal image, three cameras (wrist, left, right), joint state.
  Output: joint moves + gripper, 20 times a second. Any model allowed; the starter has a SmolVLA example.
- Every run varies: part positions, materials, lighting, room, fixture position, camera poses.
- Scoring per repetition (60 s sim, 90 s for /act):
  finished = 70 + precision x (5 + 10 x log2(60 s / time)); not finished = under 15.
  Total = (public + 1.5 x hidden) / 8.
- Submissions: 1 per team per hour, scored on H100s on Modal. Weights: ONE public Hugging Face repo, loaded from
  /weights, offline. All 4 members approved and checked in.
- Building: Sat 12:00 to Sun 12:30 (24.5 h). Sim evaluation Sun 13:00-15:00. Top 3 by sim score run on the real arm
  (3D-printed parts) Sun 15:00-16:00, one attempt.
- Credits: Modal GPU, FLUX (Black Forest Labs), Kaedim sim assets, Prolific, Devin, Codex.

## Decisions (Vato, 27 Nov evening)
- Rules: follow the public FAQ. Tools may be pre-built; no private data, no policy trained before the event;
  synthetic data generated during the event is welcome. So tonight = tools, pilots and rehearsal only.
- Simulator: assume Isaac Sim / Isaac Lab until told otherwise (Vato's read; the only sim the event names).
- Order: sim score first, because only the top 3 reach the real arm. A twin fitted from part of the provided
  tele-op data (to make better synthetic data, with the rest kept for a hybrid real + sim mix) is a later pivot for
  the sim-to-real gap, and only if the provided data comes from a real arm and we are in reach of the top 3.

## What the scoring says (arithmetic on the formula above)
- Finishing is worth 70 of 75 to 105. An unfinished run is under 15. So one more finished task is worth about 60 points;
  halving the time on a finished task is worth 10 x precision. Order: finish reliably > precision > speed.
- Hidden tasks weigh 1.5x and we never see them: the policy must follow the instruction and the goal image, not
  memorise public tasks. Hold out one or two public tasks during training as our own "hidden" check.
- "90 s for /act" reads as a compute budget per repetition (inference, not checked: ask). 60 s at 20 Hz is 1200 steps;
  if /act is called every step that is 75 ms per call. Action chunks cut the number of calls.
- With at most ~24 scored submissions, do not learn from the leaderboard; evaluate locally and submit to confirm.

## Not known yet (ask at Q&A, Sat 11:00)
1. Is demonstration data provided? How much, per task, in what format (LeRobot)?
2. Can we run the simulator ourselves (locally or on Modal) to collect data and score checkpoints?
3. Action space exactly: absolute or delta joints, gripper units; is the goal image a camera view, and which?
4. What "90 s /act" means; inference hardware and memory limit at scoring; max repo size.
5. How many public and hidden tasks, repetitions per task, and what counts as "finished" and "precision".
6. Is pre-written tooling allowed? May scripted or motion-planned demos be generated in the sim?
7. Modal credit amount per team.

## Timeline
| when | what |
|---|---|
| Sat 11:00-12:00 | Q&A (questions above), team of 4, everyone approved and checked in. |
| 12:00-13:30 | Run the starter end to end untouched: load, one local eval, package to a public HF repo, SUBMIT. A scored baseline by 13:30 proves the whole pipe, including offline /weights loading. |
| 13:30-15:00 | preflight.py on the data + checkpoint; local eval loop (score_checkpoints.py) on public tasks with a held-out task. Decide data plan from answers 1, 2, 6. |
| 15:00 on | Run 1: stock fine-tune of the starter model on all public-task data. Save often. |
| Sat evening | Score checkpoints locally (50+ episodes), submit the best. Start run 2 with ONE change. |
| overnight | Long run (more data or bigger model), only on a config that passed pre-flight. |
| Sun 08:00-11:30 | Score, pick, submit. Keep the last two hourly slots (10:30, 11:30) for the final choice and one fallback. |
| Sun 12:30 | Building ends. |

## Order of experiments (one change per run)
1. More and wider data, if the sim can generate it: scripted or planned demos across randomised positions, fixture
   pose, cameras and lighting. Biggest lever for hidden tasks (inference).
2. Goal-image conditioning that is actually used: check by swapping the goal image at eval; if behaviour does not
   change, the model ignores it.
3. Image augmentation matched to what varies: camera pose, lighting, materials (FLUX credits could re-texture frames;
   only if cheap).
4. Bigger model (pi0.5 action-expert fine-tune, not LoRA) only if the H100 /act budget allows and SmolVLA plateaus.
5. Speed last: shorter chunks replanned less often, then trim pauses. 10 points per halving, only on finished tasks.

## Rules we keep
- Never spend a long run on a config that has not passed preflight.py and a 100-step loss check.
- Pick checkpoints by local success rate with intervals, not by loss.
- Every submission is logged: commit, checkpoint, local score, leaderboard score.
- Test the offline load from a clean folder (`HF_HUB_OFFLINE=1`) before every submission.

## Four tracks in parallel (Vato, 27 Nov)
Four people means four runs at once, not one after another. After the shared baseline is submitted (by 13:30), each
person owns one track that changes ONE thing against it; all four are scored with the same local script, episodes and
seeds, because the leaderboard only takes one submission per team per hour. Which four changes: to be set by the
research (see CLAUDE.md), from the "Order of experiments" list above. One shared run log and dataset store.

## Roles (team of four)
- Training lead: runs, budget, logs.
- Sim and data lead: data generation, randomisation, local scoring.
- Packaging lead: /act server, offline weights, HF repo, submissions.
- Analysis lead: watch failure videos, sort failures by cause, pick the next change.

## Real-arm final (only if top 3)
One attempt on a real UR12e with 3D-printed parts. Nothing to tune then; the only lever is training with wide
camera, lighting and material variation beforehand.

Tools in this folder: preflight.py, score_checkpoints.py (wraps lerobot-eval; adapt to the event's eval command),
research_methods_20261123.md (evidence behind the choices), .venv (LeRobot with SmolVLA and pi0.5 extras).
