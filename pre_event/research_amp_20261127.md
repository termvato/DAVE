# AMP1 (Apple, "On Agentic Manipulation Policies"), read 27 Nov 2026

Sources (read by a web-fetch agent, not re-read by me): https://apple-aiml-research.github.io/ml-amp/,
https://arxiv.org/abs/2611.09892 (v1 6 Nov 2026, v4 24 Nov 2026), https://github.com/apple-aiml-research/ml-amp
(README, LICENSE). Full paper tables and limitations section not read.

## What it is
No trained policy. A hosted frontier model (Gemini or Claude via API) writes and runs Python in a persistent
interpreter against a harness SDK: sensing (RGB-D, point cloud), a scene graph of segmented objects the agent can
correct, and timed end-effector waypoints + gripper with preview/collision checks. No built-in grasp or place skills.
Optional memory store across episodes.

## Numbers (authors' own)
- RoboLab-120 (Isaac Sim): 85.6 % zero-shot vs 49.2 % (best VLA) and 42.9 % (best world-action model).
- Real: 104/108 trials, 12 tasks, 3 Franka + Robotiq 2F-85 robots.
- LIBERO-PRO 95.2 %, BEHAVIOR-1K 96.0 %, RoboDojo 84.1 % after practice (memory cuts failures 4.6x).
- The page says the sim PAUSES while the agent reasons; only executed motion counts against the time limit.
- Baseline names, error bars, insertion-type tasks and per-episode API cost: not read.

## Fit with Reality Check (inference, not checked)
1. Not usable as the submission: scoring loads weights offline from /weights (no API), and the real-arm runner needs
   a reply every 50 ms. Only if the event sim pauses for inference AND allows network (both unlikely) would it fit.
2. Usable as a DATA GENERATOR during the event: an agent with privileged sim state writing the pick/place/seat
   motion could produce demos for task variants we did not hand-script, and recovery attempts. It competes with the
   scripted expert (96/96 on our stand-in, ~7,000 episodes/h, zero API cost); the agent is slower and costs per call.
   Best use: write or repair the scripted expert per new task layout, not generate every demo.
3. Evidence for our plan: on an Isaac Sim benchmark, the best trained VLA sits near 49 %. Strong demo data and
   execution tricks matter more than model choice alone.
4. Q&A question 8 (does the sim pause while the policy infers) matters even more: AMP1's headline relies on it.
