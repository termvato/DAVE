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

## Reviewer reports (three read-only agents, key claims re-checked by the main session)
- `EXPERT_REVIEW.md`: Track B's expert as shipped: step budget per skill, why the M30 bolt ends off axis, the
  transit without the safety box, 12 ranked changes.
- `ENGINE_FACTS.md`: what the organisers' engine and runner do: arm servo, gripper speeds, the success test, judged
  variation (one repetition in four on the wider profile), cameras, goal pictures, timing.
- `parser_probe/REPORT.md`: 233 wordings through the real sub-12 parser, 116 wrong from text alone; the harness
  (`RC_SUBMIT=<checkout of submit> python run_cases.py`) and outputs are beside it.
