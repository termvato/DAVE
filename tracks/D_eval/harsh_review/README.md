# Harsh review of sub-12: scripts, patches and reviewer reports (Daniel's session, Sat 28 Nov 2026)

The write-up is `review_20261128_1900_harsh.md` at the repo root; the ranked items H1 to H12 are in
`tracks/PLAN_EXEC.md`. Everything here reads result files of `tracks/D_eval/dave_eval.py`; nothing needs the
simulator or a GPU.

## Log analysis (plain Python, run from the repo root)
| script | what it prints |
|---|---|
| `python tracks/D_eval/harsh_review/modes.py RESULT.json [...]` | every failed episode sorted into: lost part, believes done, grasp on nothing, wrong size, no plan |
| `flicker.py RESULT.json [...]` | episodes where a part changes class between two looks without having moved, and how many of those fail |
| `lost.py RESULT.json [...]` | for lost parts: what was lost, after which event, and what the next survey reported instead |
| `grips.py RESULT.json [...]` | every plan divergence by real against predicted gripper opening |
| `gaps.py RESULT.json [...]` | steps before the first plan and between plans (re-looks) in finished episodes |
| `loss.py RESULT.json [...]` | per task: finishes, steps, precision, looks, plans, and what limits precision |
| `bypose.py RESULT.json [...]` | outcomes by the start pose the policy itself reported |
| `brief.py RESULT.json [seeds to skip]` | one compact event summary per failed episode |
| `divs.py RESULT.json [seeds]` | the decision lines of failed episodes (or of the given seeds) |

The team's own `tracks/D_eval/report.py` (`split`, `factors`, `pair`) gives the what-if proxies and scene factors.

## Experiment variants (`variants/*.diff`, against `submit` at sub-12, 8f1349a)
Apply in a copy of the submit tree with `patch -p1 < FILE`, then score it with
`modal run tracks/D_eval/dave_eval.py --build NAME --code-dir COPY --hf termvato/DAVE-policy --revision main --set hard --no-wide-extras --no-post`.
| file | change | result |
|---|---|---|
| `nofixref.diff` | no dedicated close look at the fixture | dev 88.62 against 89.58: not worth it |
| `norefine.diff` | no per-part close look | dev 84.16 against 89.58: not worth it |
| `homelook.diff` | first look from the start pose; the survey move only when that view is not enough | dev 88.88 against 89.58 (one unrelated episode); single-part tasks 13 to 20 steps shorter |
| `posid.diff` | object permanence for goal parts: identity by place, twin end pose after a plan | 263 of 288 against 261 (one episode recovered on each set, none lost): harmless, not enough on its own |
| `posid2.diff` | `posid` + seats the twin had already filled when a plan stops on purpose count as filled | hard 129/144 against 123, none lost; `hd_wbn_three` 2/8 -> 7/8 |
| `fastA.diff` | heavy bolts turn at 0.049 rad per step; `v_free` 0.50 (two lines) | dev: 9 % fewer steps, same finishes and precision, no protective stop |
| `fastB.diff` | `fastA` + joint moves retimed to the flange cap | no further gain |
| `combo.diff` | `posid2` + `fastA` | dev 89.92 / hard 81.40 against 87.84 / 77.49; +9 finishes of 288, none lost; enforced 89.41 / 80.87 |
| `sub14_met_goals_and_speed.diff` | MERGED into `submit` (PR #16, 3b6d6c6). The met-goals fix and the two speed lines, ported to the submit branch at sub-14 (234b8f2): 4 files, about 20 lines | against unchanged sub-14 on the same scenes: dev 89.33 / hard 81.10 against 89.01 / 78.28; 7 % fewer steps, precision unchanged, enforced 89.65 / 81.15; finishes 269 against 264 of 288 (level on tasks with one or two placements) |

## True-state test of the expert (`expert_ab.py`, Modal CPU, no GPU)
Plays the same scenes with two copies of `tracks/B_data` and optional speed settings, the way the policy runs the
expert: `expert_generic` with true poses under `rcpolicy/twin.py: install_safety`. The raw expert without that
layer trips the engine's protective stop within the first second on most scenes, so `referee.py expert` and
`survey_tasks.py` say nothing on the current engine.

    EXPERT_AB_BASE=<old copy of tracks/B_data> EXPERT_AB_POLICY=<checkout of submit> env -u PYTHONPATH \
      modal run tracks/D_eval/harsh_review/expert_ab.py --results "RESULT_dev.json,RESULT_hard.json" \
      --arms "A=A;B=B;C=A,0.5;D=A,,0.049;E=A,0.5,0.035" --out tracks/D_eval/harsh_review/expert_ab_speed.json
    python tracks/D_eval/harsh_review/expert_ab.py show tracks/D_eval/harsh_review/expert_ab_speed.json

`expert_ab_speed.json` is the run behind section 9 of the review: 420 scenes per arm, the same 338 finish in every
arm, steps 241 -> 221 with both speed lines, precision 0.946 -> 0.945.

## Reviewer reports (three read-only agents, key claims re-checked by the main session)
- `EXPERT_REVIEW.md`: Track B's expert as shipped: step budget per skill, why the M30 bolt ends off axis, the
  transit without the safety box, 12 ranked changes.
- `ENGINE_FACTS.md`: what the organisers' engine and runner do: arm servo, gripper speeds, the success test, judged
  variation (one repetition in four on the wider profile), cameras, goal pictures, timing.
- `parser_probe/REPORT.md`: 233 wordings through the real sub-12 parser, 116 wrong from text alone; the harness
  (`RC_SUBMIT=<checkout of submit> python run_cases.py`) and outputs are beside it.

## Frames of the leaning-M16 miss (`frames_leaning_m16/`)
Public bolt + nut, seed 1607750981, unchanged sub-12, right and wrist cameras at full resolution: `bolt_zoom.jpg`
(the bolt at steps 0 to 1000: it never moves), `right.jpg` and `wrist.jpg` (steps 100 to 142, the first missed grasp).
Recorded with `dave_eval.py --only bolt_and_nut_to_fixture:1607750981:public --frames`.
