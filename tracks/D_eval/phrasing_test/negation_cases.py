"""Regression cases for negated instructions (Track C parser): python3 tracks/D_eval/phrasing_test/negation_cases.py
Each case: instruction, detected parts {name: part_id}, expected goals [(name, seat)] in any order."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "C_code_policy"))
from rcpolicy import geometry as G, task_parse as T  # noqa: E402

CASES = [
    ("Put everything except the washer in the tray.", {"b": "bolt_m24x70", "n": "nut_m30", "w": "washer_m33"},
     [("b", "tray"), ("n", "tray")]),
    ("Put all the parts except the nut in the tray.", {"b": "bolt_m24x70", "n": "nut_m30", "w": "washer_m33"},
     [("b", "tray"), ("w", "tray")]),
    ("Don't move the bolt; put the nut in its pocket.", {"b": "bolt_m24x70", "n": "nut_m30"}, [("n", "hex_m30")]),
    ("Do not touch the nut. Put the bolt in its hole.", {"b": "bolt_m24x70", "n": "nut_m30"}, [("b", "bore_m24")]),
    ("Leave the small bolt, put the large bolt in its hole.", {"s": "bolt_m16x50", "l": "bolt_m30x100"},
     [("l", "bore_m30")]),
    ("Put the bolt that is not the largest into its hole.", {"s": "bolt_m16x50", "l": "bolt_m30x100"},
     [("s", "bore_m16")]),
    ("Put the nut in the tray, but not the bolt.", {"b": "bolt_m24x70", "n": "nut_m30"}, [("n", "tray")]),
    ("Insert the smaller bolt into its hole, then seat the nut in its hex pocket.",
     {"s": "bolt_m16x50", "l": "bolt_m24x70", "n": "nut_m30"}, [("s", "bore_m16"), ("n", "hex_m30")]),
]


class _P:
    def __init__(self, pid, x):
        self.part_id, self.pos, self.conf, self.extra = pid, np.array([x, -0.3, -0.17]), 1.0, {}


def main() -> int:
    bad = 0
    for txt, parts, want in CASES:
        ps = {k: _P(v, 0.6 + 0.05 * i) for i, (k, v) in enumerate(parts.items())}
        got = T.resolve(T.parse(txt), ps, G.NOMINAL)
        ok = sorted(got) == sorted(want)
        bad += not ok
        print("PASS" if ok else "FAIL", txt, got)
    print("negation cases:", len(CASES) - bad, "/", len(CASES))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
