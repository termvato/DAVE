# Team tools (pull main; run from the repo root with `env -u PYTHONPATH .venv/bin/...`)

| need | tool | command |
|---|---|---|
| Score a build like the judges (contest-total proxy, hidden-like tasks, safety stop) | Track D evaluator | `modal run tracks/D_eval/dave_eval.py --code-dir CODE --weights-dir W [--safety] [--set dev\|blind\|sealed] [--reps 8]` or `--tag sub-NN --hf termvato/DAVE-policy --revision sub-NN`. Sealed/blind sets: ask Track D (they stay hidden from tuning). Protocol: `/rc-gate` |
| Score an HTTP policy on our own engine | Track B referee | `python tracks/B_data/referee.py http --policy http://127.0.0.1:8080 --bank public` (banks: dev, full, public; `--task-pack tracks/B_data/tasks_gen`; `RC_SAFETY_STOP=enforce`) |
| Score the privileged expert / a skill with true state | Track B referee | `python tracks/B_data/referee.py expert --bank dev`; per-pairing survey: `tracks/B_data/survey_tasks.py`; forces per phase: `tracks/B_data/safety_audit.py` |
| Scripted expert (every part x seat, ordered or not) | Track B | `tracks/B_data/experts.py`: `expert_generic(ctl, ordered=..., goal_order=[...])`, `do_goal(ctl, sc, goal)` |
| Hidden-like tasks (59 part x seat pairings, decoys, both orders) | Track B task pack | `tracks/B_data/tasks_gen/` (engine `--task-packs`); generator `gen_tasks.py` |
| Generate sim demos at scale (LeRobot v3, 3 cams + 3 goal views) | Track B on Modal | `modal run tracks/B_data/modal_engine.py ...` (see file header); datasets on Modal volume `rc-sim-data`: rc_sim_tray_v1, rc_sim_fix_v1, rc_sim_d1_v1 (coverage), rc_sim_d2_v1 (coverage + wide variation) |
| Run any build inside the judged image on Modal (load time, latency, memory) | Track A/D | `modal run tracks/A_model/modal_a.py ...`; `tracks/B_data/modal_engine.py::referee_policy_main` |
| Drive the sim by hand in a browser | Daniel | live: https://danielbryars--rc-sim-viewer-viewer.us-east.modal.run/ ; code `tools/sim_viewer.py` (local), `tools/modal_sim_viewer.py` (Modal) |
| Watch an evaluation run: mosaic of every task, replay of any episode, failures filter; per-task noise sliders replay one episode on Modal | Track D viewer | `python tracks/D_eval/viewer.py`, open http://127.0.0.1:8791 ; pictures only for runs made with `dave_eval.py --frames` |
| Scene variation, one description for evaluation and demo recording: sensor / arm / physics noise at realistic amounts, wider part positions, clutter, fixture colour, mishap starts | Track D + beta | axes, presets and sources in `tracks/beta/vary.json`, code `tracks/beta/vary.py`; `dave_eval.py ... --noise 1` (level), `--noise data` (preset) or `--noise '{"pixel": 5}'`; never the headline |
| Compare two builds on the same seeds; success by scene factor; points lost to failures, precision, speed; regression bank of failed seeds | Track D reports | `python tracks/D_eval/report.py pair A.json B.json` / `factors` / `split` / `bank`; replay the bank with `dave_eval.py --set SET --bank` |
| Predict the judged total of a build from a build already judged | Track D | `modal run tracks/D_eval/dave_eval.py --build B --code-dir DIR --set like --reps 32 --per-container 1`, then `python tracks/D_eval/report.py judged --base A.json --cand B.json --anchor sub-NN` (judged rows in `tracks/D_eval/judged.json`); measured: direction right on 2 of 2 judged steps, about half the judged size (README) |
| Generalisation of a trained model to unseen part and seat combinations | Track D + F | `dave_eval.py --set holdout` (tasks of `tracks/F_train/holdout.json`, kept out of `tracks/F_train/modal_gen.py` data) |
| Test perception on REAL frames | Track D | `python tracks/D_eval/realframe_test.py` (organisers' real episodes) |
| Real cell measurements (fixture pose, colours, frames) | cell scan | `tracks/D_eval/cell_scan/REPORT.md`, `frames/` |
| Organisers' practice runner + engine | pack | `reality-check-contestant-pack/reality-check-practice/contestants/PRACTICE.md` |
| Starter self-test (must say ALL PASS) | pack | `RC_SCRATCH=/tmp/x python CODE/scripts/selftest.py --weights W` |
| Log a run / post to Discord | shared | `runlog.py start/update/finish`, `notifier.py "msg" --who NAME` (docs/team/SETUP_DISCORD.md) |
| Rivals | intel | `tracks/D_eval/intel/rivals.md`; watcher `tracks/D_eval/intel/watch_rivals.py --loop 900` |
| How to work, gate, package | Claude Code skills | `/rc-sync`, `/rc-gate`, `/rc-package` (`.claude/skills/`); plan `tracks/PLAN_EXEC.md`; board `tracks/STATUS.md` |
