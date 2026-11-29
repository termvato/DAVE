# How the submitted policy works

Private repo only. Do not copy this page or the diagrams into `termvato/dave-policy` or anywhere public.

A scripted, camera-driven controller, not a learned policy. A small vision net finds the parts. Everything after
that is geometry, a copy of the organisers' simulator, and hand-written skills.

Drawn from the `sub-31` tree on 29 Nov (`git archive sub-31`). File and line references below are to that tree,
where local names are stripped, so read them by line number. Redraw with `python3 tools/system_diagram.py`.

![One run inside the policy](assets/system_policy_loop.svg)

One run. The evaluator sends an observation and gets up to 16 moves back. Inside, the policy reads the task, sees
the scene, plans the whole job in its own copy of the simulator, then replays that plan and compares what the arm
reports with what the copy predicted. The orange arrow is the recovery path.

## The four stages, in the order the code runs them

1. **Read the task** (`task_parse.py`, `normalise.py`). Rules turn the instruction into wanted moves: part kind,
   size word, destination, order words. No language model runs. The moves become goals only once the scene is
   known: each is matched to a part seen on the table, and the vision net is run on the goal image to see which
   seats are filled at the end. If the words give no goal, the goal image decides. `[read]` perception.py:600-606,
   774-777, 1063.
2. **See the scene** (`segnet.py`, `perception.py`, `sidecam.py`, `r2c.py`). The wrist image goes through a U-Net
   on a ResNet-18 backbone with 11 classes (background, fixture, robot, 3 bolts, 3 nuts, washer, clutter). Masks
   become 3D poses because the camera position follows from the joint angles and the parts sit on a known table.
   The fixture is found by drawing its outline at a guessed pose and adjusting until it overlaps the mask. Side
   cameras catch parts the wrist view missed and tell standing from lying. Then close looks at the fixture and at
   each goal part, where a mesh fit tightens the pose. The survey trip is skipped when the home view already fits
   the fixture (overlap 0.975 or more) and shows each named part exactly once. `[read]` segnet.py:6,
   perception.py:608-629, 883-893.
3. **Plan in the twin** (`twin.py`, `bexpert/`, `vendor_engine/`). `Twin.build` loads the organisers' engine and
   puts the fixture, up to four parts and the arm where they were seen. The scripted expert does the job in that
   copy while every move and the reading after it are recorded. Risky moves (toppling a nut, laying a bolt down)
   end the plan early as a checkpoint so the arm looks again before going on. A finished plan is replayed in three
   twins with parts shifted by about 1 mm and 2 degrees and the fixture by 0.7 mm. Faster versions (speed search,
   retime) are kept only if they still succeed in all three. `[read]` twin.py:67-180, 182-235, 258-269, 403;
   agent.py:910-968.
4. **Replay and compare** (`agent.py`, `motion.py`). The arm replays the recorded moves in chunks of 16, cut to 4
   near contact. After each chunk it compares joint angles and gripper opening with the twin's prediction.
   `[read]` agent.py:1471-1570.

![How a plan is replayed and checked](assets/system_replay_checks.svg)

A chunk passes when every joint is within 0.08 rad of the twin (0.025 rad in the tinted phases) and the gripper
within 0.10 (0.06 at the grasp check, 8 steps after the gripper closes). Tinted phases are descend, insert, seat,
place, release, lay-down, topple and the last 20 steps of a transit. `[read]` agent.py:1478-1485, 1554-1563.

## Recovery

- A mismatch stops the plan. The arm lifts 10 cm, surveys again and plans from the new world.
- The same mismatch twice: skip that goal for a round and measure the bolt in the other pose (standing or lying).
- Two grasps that closed on air at the same spot (within 3 cm) mark it as a ghost for the rest of the run
  (`epmem.py`). `[read]` agent.py:1226-1245.
- A plan that ends cleanly, with the side cameras showing the scene the twin predicted, skips the wrist survey.
- `fixer.py` counts stalls (goal conflicts, two idle rounds, two failed plans, repeated mismatches when the goal
  image disagrees with a measured part). Each stall type has an ordered list of remedies. 11 are defined, 4 are on
  by default: look again from a second pose, side cameras, trust the goal image, re-read the task.
  `[read]` fixer.py:7-10, 138-185.
- Compute: the agent allows itself 50 s of `/act` time per run (`RCP_ACT_BUDGET`; the organisers' limit is 90 s),
  drops the plan checks as that runs low and holds still under 5 s. `[read]` agent.py:99, 913, 1306.

## Other facts worth knowing

- Switches: `policy.py` sets 40 defaults; 229 different `RCP_*`, `RC_*`, `SK_*` names are read in the code.
- Weights: `segnet.safetensors` is required. `segnet_robust`, `segnet_side` and `learncorr` load if present.
  Which of these the Hugging Face revision holds was not checked. `[read]` policy.py:27-41.
- Real arm: at step 0 the agent checks whether the gripper and joint readings are exactly the simulator's start
  values. If not, it switches off the side cameras, the mesh fit, retargeting and the speed features, and uses the
  nominal fixture pose. `[read]` agent.py:122, 149-176; perception.py:641-643.
- Size: 7,725 lines without `bexpert/`, 10,536 with it, vendored engine not counted.
