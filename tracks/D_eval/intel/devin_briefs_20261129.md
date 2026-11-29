# Devin briefs (expert speed), 29 Nov 00:10 CET. Vato starts one Devin session per task.

Common header (paste with each task):

Repo termvato/DAVE, branch main. Our scripted expert is tracks/B_data (experts.py, skills.py, expert_lib.py).
Engine: reality-check-contestant-pack/reality-check-practice/engine (PYTHONPATH=<engine>, MUJOCO_GL=egl).
Measure BEFORE and AFTER with the expert alone on the public tasks bolt_and_nut_to_fixture and bolt_to_tray,
seeds 0-31 each: success count, mean steps of successes, mean env.goal_measures precision. Use the pattern in
tracks/B_data/diag_task.py (experts.run_expert(Ctl(env))). A change ships only if successes do not drop and
mean steps fall. Put the change behind an env flag defaulting OFF, then open a PR adding tracks/incoming/NN-name.diff
(paths start at rcpolicy/bexpert/) with the numbers in the PR text. Touch only the files named in your task.

A. lay_down_leaning_bolt (experts.py): PLACE the held bolt lying flat (rotate in hand to axis horizontal, set it down
   7 cm away in a free direction) instead of tilting 50 deg and letting go, so push_over is never needed.
   Reference (public; organisers OK'd reuse): github.com/tng4480/kestrel-loop ghost/fastener_teacher.py lay_down and
   pick_side_bolt (side grip across the shank). Expected: 60-80 steps per standing/leaning bolt.
B. Gripper waits: lift as soon as the measured grasp opening stops changing instead of fixed close_steps holds;
   release: skip the servo settle on tray drops after the slow last 2 cm.
C. Transits: one continuous up-across-down joint path with rounded corners and a single speed profile, resampled at
   continuous cap time (joint step 0.045 rad, flange 0.445 m/s), stopping only at the end; keep fixture clearance.
   Reference: github.com/krishnanefx/reality-check-hack-2026 branch devin/1795900530-transit-speed,
   datagen/expert.py _stream_retime and _transit.
D. Nuts: skip the pre-release settle for nuts seated in hex pockets; topple: quick grasp of the toppled nut, no rest
   wait after the drop.
