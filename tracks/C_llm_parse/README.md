# C_llm_parse: offline instruction normaliser

Rewrites any task instruction into a canonical goal list, so new wording in hidden tasks does not break goal
reading. State at Sat 28 Nov, about 17:00 CET. Owner: llm-parse agent.

## Short version
- Usable now, no weights needed: `normalise.rule_parse` scores 293/312 (93.9 %) on the held-out test split,
  against 233/312 (74.7 %) for Track C's current `task_parse.py` (ordered two-part tasks: 72/80 against 42/80).
- The LLM is NOT yet shown to beat the rules. Qwen3-4B reached 158/168 on dev with the first prompt; its test
  score is not measured (Modal run paused for the evaluator). Qwen3-0.6B and 1.7B are clearly worse than the rules.
- Recommendation today: Track C calls `parse()` with no model folder (or `RC_LLM_MODE=rules`). Add the 4B weights
  only if its test score comes back clearly above 93.9 %.

## Call it
```python
from normalise import parse, warmup      # copy normalise.py + rule_vocab.json next to the policy code
warmup()                                 # at start: loads the model if /weights/llm_parse exists
out = parse(instruction)                 # once per episode; cached by instruction
# {"goals": [{"part_kind": "bolt", "size": "smallest", "selector": None, "seat": "hole", "seat_size": None}, ...],
#  "ordered": True, "source": "rules" | "llm" | "rules_fallback"}
```
- `part_kind` bolt | nut | washer. `size` M16 | M24 | M30 | M33 | M36 | smallest | largest | middle | None.
- `selector` nearest/farthest tray | fixture | robot, leftmost, rightmost, all (both / each / every), or None.
- `seat` tray | hole | pocket | on_bolt. A bolt's fixture seat is always `hole`, a nut's always `pocket`.
- `seat_size` (added field): only for a washer, which hole or which bolt (M16 | M24 | M30 | smallest | largest | middle).
- `ordered` True only when the wording fixes the order; goals are listed in the order to do them.
- `parse(instruction, scene_parts=["bolt_m16x50", "bolt_m30x100", "nut_m24"])` also turns smallest / largest /
  middle into an M-size (the relative word is kept in `size_rel`).
- Env: `RC_LLM_DIR` (default `/weights/llm_parse`), `RC_LLM_MODE` hybrid (default) | llm | rules,
  `RC_LLM_TIMEOUT` seconds (default 20), `RC_LLM_DISABLE=1`.
- Modes. hybrid: wording made only of words in `rule_vocab.json` (dev set, public pools, prompt examples) goes to
  the rules with no LLM call; anything with a new word goes to the LLM. Invalid JSON, schema failure, an M-size not
  in the instruction, a missing folder, a load error or a timeout all fall back to the rules. Never raises on bad
  LLM output. No network: `local_files_only=True`.
- Mapping to Track C's mentions: size smallest/largest/middle/M24 -> `mod` small/large/mid/24; selector
  "nearest tray" -> `near_tray`; "all" -> `count` 9; seat on_bolt -> `dest` "on"; `seat_size` -> `hole_mod`.
  leftmost / rightmost have no Track C equivalent yet.

## Weights (nothing uploaded; local only)
| model | licence | local folder | size | GPU peak (bf16) | load | per call (L40S) |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | Apache-2.0 | `data/llm_parse/qwen3-0.6b` | 1.5 GB | 1.4 GB | 8.4 s | 0.73 s mean, 1.1 s max |
| Qwen/Qwen3-1.7B | Apache-2.0 | `data/llm_parse/qwen3-1.7b` | 4.1 GB | 3.7 GB | 8.8 s | 0.79 s mean, 1.3 s max |
| Qwen/Qwen3-4B | Apache-2.0 | `data/llm_parse/qwen3-4b` | 8.1 GB | 8.5 GB | 9.4 s | 1.09 s mean, 1.4 s max |

Licence read from the Hugging Face model card metadata (`license: apache-2.0`, not gated) on 28 Nov; each folder
holds the repo's `LICENSE` file, which must go up with the weights. Timings: judged image (torch 2.14.1,
transformers 5.22.2) on a Modal L40S, dev split, before the prompt prefix cache was added. The judged GPU is an
RTX PRO 6000, so its timings are not measured. Subfolder under `/weights`: `llm_parse/` (copy one model folder's
contents there). CPU: 0.6B took about 21 s per call on the local machine while it was heavily loaded (load
average 80), so plan on GPU.

## Accuracy (exact match)
Same goals (same order when the gold is ordered) and the same `ordered` flag (ignored for one-goal instructions).

Test split, 312 instructions, never used for tuning:
| parser | all | public | hand | single | two unordered | two ordered |
|---|---|---|---|---|---|---|
| Track C `task_parse.py` (mapped to the schema) | 233/312 = 74.7 % | 12/12 | 13/28 | 97/112 | 69/80 | 42/80 |
| `normalise.rule_parse` | 293/312 = 93.9 % | 12/12 | 18/28 | 112/112 | 79/80 | 72/80 |
| Qwen3-0.6B, LLM only (first prompt, local GPU) | 36/312 = 11.5 % | 5/12 | 2/28 | 28/112 | 0/80 | 1/80 |
| Qwen3-0.6B + rule fallback (first prompt) | 251/312 = 80.4 % | 11/12 | 16/28 | 98/112 | 66/80 | 60/80 |
| Qwen3-1.7B, Qwen3-4B | not measured | | | | | |

Dev split, 168 instructions, first prompt, judged image on Modal L40S:
| parser | LLM only | LLM + rule fallback | invalid outputs |
|---|---|---|---|
| Track C `task_parse.py` | 150/168 = 89.3 % | | |
| `normalise.rule_parse` (developed on dev) | 168/168 | | |
| Qwen3-0.6B | 42/168 = 25.0 % | 134/168 | 92 |
| Qwen3-1.7B | 105/168 = 62.5 % | 131/168 | 26 |
| Qwen3-4B | 158/168 = 94.0 % | 159/168 | 1 |

## Limits, read before relying on the numbers
- I wrote the test wording and the rule tables myself, so the rules score on the generated test items is
  optimistic. The 28 hand-written odd cases are the fairer sample: rules 18/28, Track C 13/28.
- The dev split cannot compare LLM and rules (the rules were developed on it). Only the test split can, and the
  4B test run has not happened.
- After the dev run I changed the prompt (three examples) and the validator (order-word guard, selector synonyms,
  washer on_bolt guard), all from 4B's dev errors. That version, and hybrid mode, have no measured score at all.
  The second dev run was stopped at the lead's request before it returned.
- Only 17 of the 312 test instructions are "known wording", so hybrid sends almost everything to the LLM. With a
  weak model hybrid is worse than rules alone.
- Known rule bug, left unfixed because it was found on test: "A. Once that is done, B" is read in reverse order
  (6 of the 19 test misses). Fixing it would make the test number meaningless; fix it and re-score on new wording.
- The prefix cache changed 1 of 25 outputs for 0.6B on the local GPU (bf16 rounding). Set
  `RC_LLM_PREFIX_CACHE=0` for outputs identical to the plain call.

## Reproduce
```
cd tracks/C_llm_parse
env -u PYTHONPATH ../../.venv/bin/python gen_dataset.py                      # dataset_dev.jsonl, dataset_test.jsonl
env -u PYTHONPATH ../../.venv/bin/python eval.py --split test --trackc --rules
env -u PYTHONPATH ../../.venv/bin/python eval.py --split dev --llm ../../data/llm_parse/qwen3-0.6b
# when the evaluator is done (one GPU container, about 1 dollar):
cd ../.. && env -u PYTHONPATH .venv/bin/modal run tracks/C_llm_parse/modal_eval.py::main --split dev --models Qwen3-4B
env -u PYTHONPATH .venv/bin/modal run tracks/C_llm_parse/modal_eval.py::main --split test --models Qwen3-4B,Qwen3-1.7B
```
Dataset: 480 instructions (dev 168, test 312): the 25 public pool lines split between dev and test, 40 hand-written
odd cases, the rest generated from wording tables. Every generated test item uses at least one verb, part phrase,
seat phrase or sentence frame that never appears in dev or in the prompt.
