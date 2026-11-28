---
name: rc-gate
description: Score a Reality Check policy build like the judges do and decide if it may be submitted. Use before any submission, or when asked "is this build better?".
---
# Gate protocol (Track D evaluator)
Input: a build = code dir (starter layout, manifest.json) + weights dir, or a tag in termvato/dave-policy + HF revision.
Run from the repo root, always with `env -u PYTHONPATH .venv/bin/`:
1. Self-test: `RC_SCRATCH=<tmp dir> python <code>/scripts/selftest.py --weights <weights>` must end `ALL PASS`.
2. Dev set, normal + safety: `modal run tracks/D_eval/dave_eval.py --code-dir C --weights-dir W --safety`
3. Blind wording: same with `--set blind`. 4. Sealed (only for a submit candidate): `--set sealed`.
Report a table: per task successes (Wilson 95 %), points, steps; PROXY total normal and with safety stop; /act p95; peak memory.
Calibration (Vato, Sat 28 Nov): the proxy must track the judged score (sub-03 judged 14.80, sub-04 judged 31.06); report
the PREDICTED JUDGED total with an interval. Submit only builds predicted above our best judged score.
A build PASSES when all hold, against the current best submitted build on the SAME sets:
- PROXY (dev) and PROXY (blind) are both higher, or equal with a higher safety-stop PROXY;
- no task that the best build solves 4/4 drops below 3/4;
- no decoy placed in a seat in any episode; /act per repetition < 60 s; self-test ALL PASS in the judged image.
If the gap is within noise (4 reps per task), rerun with `--reps 8` before deciding.
Post the result with `python notifier.py "..." --who D` and add a line to tracks/STATUS.md. Never tune a policy on sealed or blind episodes; report only totals from them to tracks B and C.
