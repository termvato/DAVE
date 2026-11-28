# Reality Check hackathon: one-pager (rewritten 27 Nov 2026 from the event page Vato pasted)

Files named below without a folder (research_*, briefing, RUN_LOG, preflight.py, score_checkpoints.py, ...) live in
`pre_event/`. Run them from that folder: `cd pre_event`.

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
- Simulator: MuJoCo (organisers, Sat 28 Nov). Earlier assumption of Isaac Sim / Isaac Lab is superseded.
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

## Answers so far (Vato, Sat 28 Nov morning)
- Submissions may run our own code (D3 = yes): receding horizon, retries, code-as-policy and hybrids are all allowed.
- The sim gives all 3 cameras (wrist, left, right) (D1). Instruction and goal image: not confirmed yet.
- Bolts are large 3D-printed parts: precision is less tight than our 3 mm stand-in (exact clearance unknown).
- Modal credit: 2,000 dollars per team. Sim: Isaac Sim; the project sim ships with its assets (so D2 is likely
  yes; to confirm once we have the repo).
- Event assets (Kaedim / Project Sim, public, CC-BY-4.0): https://huggingface.co/datasets/projectsim/simready-hardware
  (592 MB): 204 sim-ready USD fasteners = ISO 4017 hex bolts, ISO 4032 nuts (17 sizes each, M10-M52), ISO 7089 /
  DIN 125-A washers, each in nylon, stainless, brass, aluminium; PhysX and MuJoCo physics variants; sidecar JSON
  with dimensions, mass, friction; 3 Isaac scenes (workshop, office, industrial bay). Threads are cosmetic.
  [inference] These are the sim's parts and rooms: build our local scene from them now.
- Submission code repo (public): https://github.com/termvato/dave-policy (branch main = our submit branch; tags sub-NN). termvato/DAVE is PRIVATE since Sat 14:15.
- Hugging Face org for submissions: https://huggingface.co/DAVE-realityhack (made Sat 28 Nov); submission repo https://huggingface.co/DAVE-realityhack/DAVE (public, empty).
- Local eval hardware on site: Dell GB10 units. Organisers' repo: https://github.com/whistlerobotics/ai-engine-hackathon-2026
  (real-arm code only; its wrist bracket holds an Orbbec Gemini 336, so the real "top" camera is likely on the wrist).
- Submission form (Vato's screenshot, Sat 28 Nov): a run = GitHub repo + ref (branch/tag/commit, pinned at submit)
  + PUBLIC UNGATED Hugging Face model repo + revision (blank = latest). One pinned runtime image `rc-policy-v13`;
  a Dockerfile is ignored; `manifest.json` at the repo root declares the entry point (format: not seen yet).
  Run rules v7: team cooldown 60 min, starts when a run is accepted, a failed run still uses it unless marked not
  charged; submissions close Sun 29 Nov 12:30; 6 tasks (2 public, 4 hidden); 4 repetitions per task; 60 s per
  repetition; /act budget 60 s per repetition; largest model 107.4 GB.
  [inference] Hidden tasks are 4 x 1.5 = 6 of 8 weight: generalisation decides the score.
- Our event-like scene (pre_event/event_scene/, report pre_event/research_raw_20261128/20_event_scene.md, Sat
  morning): asset-pack nuts/bolts/washers on UR10e + 2F-140 in the 3 rooms, 3 cameras. Scripted expert: nut lift
  64/64, bolt lift 59/64, nut into hex pocket 64/64, nut onto peg 62/64; washers lying flat mostly fail (15/64).
  Key fix: 2F-140 inner fingers must mirror the finger angle (pads parallel). The organisers' ur12e.urdf has the
  same joint geometry as the UR10e (d1 0.1807, a2 0.6127, a3 0.57155, d4 0.17415, d5 0.11985, d6 0.11655).
  Missing: episode recording to LeRobot, bolt placing, nut onto bolt.
- SCORING SIM IS MUJOCO (Vato, Sat 28 Nov, ~12:35 CET), not Isaac. Our Isaac work transfers as logic (expert
  phases, parallel 2F-140 pads, latched holds, 3-camera bank, referee stats), not as code. MuJoCo 4.0.1 is now in
  the project .venv; mujoco_menagerie (local, ~/VatoLabs/mujoco_menagerie) has the UR10e (same geometry as UR12e)
  and a 2F-85 but no 2F-140. The asset pack ships MuJoCo physics variants. [inference] MuJoCo renders with EGL on
  any GPU (our LIBERO evals ran on Modal A10G), so referee and data generation can scale on Modal.
- FOCUS (Vato, Sat 28 Nov ~14:00 CET): data generation first; training exists to decide data choices. Arms D0 public
  only, D1 all part x seat pairings, D2 + wide variation, D3 + 15 % recovery, D4 noise with clean labels (+ D2 with
  5 % real); one SmolVLA per arm, same recipe, paired referee scores; pi0.5 trains once on the winning mix.
  Skipped (Vato): SmolVLA sim-only main run, ACT. Every candidate also scored with RC_SAFETY_STOP=enforce.
- Still open: Isaac version + render GPU, does the sim pause, Modal credit,
  episode length, precision definition, demo data.

## Not known yet (ask at Q&A, Sat 11:00)
1. Is demonstration data provided? How much, per task, in what format (LeRobot)?
2. Can we run the simulator ourselves (locally or on Modal) to collect data and score checkpoints?
3. Action space exactly: absolute or delta joints, gripper units; is the goal image a camera view, and which?
4. What "90 s /act" means; inference hardware and memory limit at scoring; max repo size.
5. How many public and hidden tasks, repetitions per task, and what counts as "finished" and "precision".
6. Is pre-written tooling allowed? May scripted or motion-planned demos be generated in the sim?
7. Modal credit amount per team.
8. Does the SIM /act use the repo's schema v2 (one wrist camera, task_id, joint deltas) or 3 cameras + goal image +
   instruction? Does the sim pause while the policy infers? Is the 100 ms timeout applied in sim scoring?
9. Physics dt, solver iterations, 2F-140 drive mode, renderer and rendering mode of the scorer.
10. Episode length: 15 s (API.md) or 30 s (code, 26 Nov)?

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

## Order of experiments (rewritten 27 Nov after the research pass; evidence in research_training_20261127.md)
1. Data: scripted privileged-state expert in the event sim, every part-to-slot pairing, 15-20 % recovery starts,
   randomisation at least as wide as the evaluator (camera pose first), ~1000 successes per task, tele-op 1-10 % of
   frames. Hidden tasks need coverage in data: pi0.5 drops to 0 % when only the target changes (LangGap).
2. Model: pi0.5 FULL fine-tune (not LoRA, not expert-only), fp32 weights (do not pass the documented bf16 flag),
   batch 32/H100, lr 2.5e-5 cosine over the real step count, 8-12k steps. SmolVLA with the fixed recipe is the fast
   baseline and fallback (execute 10 actions, not 50; reset input features so the goal camera is used).
3. Execution: receding horizon (no temporal ensembling), execute 10-16, re-plan 4-8 near contact, gripper
   hysteresis + dwell + empty-grasp retry. Action space: RELATIVE joint actions in the model (stand-in, 28 Nov:
   absolute targets 0/160, relative fixed grasping; pi0.5 `use_relative_actions=true` + relative stats), turned
   into clipped deltas at the server.
4. Goal image as the LAST image key, always present, future-frame relabelling + 20 % dropout; goal-swap self-test.
5. Speed last: trim idle frames, 1.3x time compression away from contact. Never uniform 3x.
Skip: LoRA, expert-only, temporal ensembling, Isaac Lab Mimic as main generator, Cosmos re-texturing, RL fine-tuning,
GR00T N1.7 and FLUX 3 Action unless pi0.5 is blocked, checkpoint choice by loss.

## Rules we keep
- Never spend a long run on a config that has not passed preflight.py and a 100-step loss check.
- Pick checkpoints by local success rate with intervals, not by loss.
- Every submission is logged: commit, checkpoint, local score, leaderboard score.
- Every run logs compute (device, GPU-hours, samples or episodes) in RUN_LOG.md, and scores 4-5 checkpoints along
  training on the same initial states, so we have success vs GPU-hours per model and data mix. A small model whose
  curve is flat (within its interval) has hit its ceiling: move that data to the bigger model, don't train it longer.
- Test the offline load from a clean folder (`HF_HUB_OFFLINE=1`) before every submission.

## Internal tournament (Vato, 27 Nov night)
Four track agents train in parallel, our local scorer is the referee, only the best goes through, then knowledge is
shared and the next round starts from the winner. Overnight 4 pi0.5 runs, scored as checkpoints land; the best is
submitted. Rules: one scorer and bank for all, plus a sealed bank for final picks; 100+ paired episodes with McNemar;
check the scorer against the leaderboard once on Saturday; each contestant differs in one big thing. Details:
briefing_20261128.md §4.

## Four tracks in parallel (Vato, 27 Nov; set by the research pass, full table in research_training_20261127.md §5)
Shared baseline B1 = SmolVLA, fixed recipe, cleaned provided data. Each track changes ONE thing against it, scored
with the same script, held-out episodes and seeds (50+ episodes, paired seeds, Wilson intervals).
| track | owner | Sat 14:00-21:00 | overnight | Sun morning |
|---|---|---|---|---|
| A model | P1 training lead | pi0.5 full FT, same data | pi0.5 on provided + scripted data | DAgger fine-tune at 10x lower lr if it helps |
| B data | P2 sim/data lead | scripted expert, first 1-3k demos, B1 recipe on them | keep generating; one DAgger relabel round | real-arm readiness re-check |
| C execution | P3 packaging lead (submits hourly) | inference knobs + retry rules on B1 | SmolVLA on merged data (fallback) | tune best checkpoint, 1.3x speed |
| D goal + eval | P4 analysis lead | goal relabel/dropout + goal-swap test | score every checkpoint, sort failures | final scoring |
High-upside bets: (1) scripted expert at scale + one DAgger round; (2) task-agnostic recovery layer (reopen, stall
-> lift and retry, adaptive re-plan near contact). Branches if the sim is not runnable, if the sim has no goal image,
or if scripted grasping fails: research_training_20261127.md §5.

## Real-arm contract (organisers' public repo, read 27 Nov; research_orgrepo_20261127.md)
One WRIST camera (640x480 JPEG, key "top"), joint state, gripper opening, EE pose, task_id ("hidden"); no instruction,
no goal image. Reply joint deltas clipped to +-0.05 rad per 50 ms + gripper 0..1, or up to 16 steps. 100 ms /act
timeout, 0.25 rad max command-vs-measured error, 600 steps (30 s) in a 45 s wall budget.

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
