"""Order wordings: does the parser give the goals in the intended sequence and mark the task ordered?
usage: order_test.py RCPOLICY_PARENT [ENV=VAL ...]"""
import sys, os
from unittest import mock
sys.modules["mujoco"] = mock.MagicMock()
sys.path.insert(0, sys.argv[1])
for kv in sys.argv[2:]:
    k, v = kv.split("="); os.environ[k] = v
from rcpolicy import task_parse as tp
NB = ["nut", "bolt"]  # intended: nut first (the expert's default would do the bolt first)
CASES = [
 ("Put the nut in its pocket, then the bolt in its hole.", NB, True),
 ("Put the bolt in its hole after the nut is in its pocket.", NB, True),
 ("Before placing the bolt in its hole, seat the nut in its pocket.", NB, True),
 ("Once the nut is seated in its pocket, put the bolt in its hole.", NB, True),
 ("Place the bolt in its hole once the nut is in its pocket.", NB, True),
 ("Seat the nut in its pocket; afterward, insert the bolt into its hole.", NB, True),
 ("Seat the nut in its pocket and lastly put the bolt in its hole.", NB, True),
 ("Start with the nut in its pocket and finish with the bolt in its hole.", NB, True),
 ("Begin with the nut in its pocket; the bolt goes in its hole afterwards.", NB, True),
 ("Put the nut in its pocket and the bolt in its hole, in that order.", NB, True),
 ("As soon as the nut is in its pocket, place the bolt in its hole.", NB, True),
 ("Place the bolt in its hole as soon as the nut is in its pocket.", NB, True),
 ("The bolt goes into its hole only when the nut is already in its pocket.", NB, True),
 ("First the nut into its pocket, second the bolt into its hole.", NB, True),
 ("Seat the nut in its pocket, and subsequently the bolt in its hole.", NB, True),
 ("Seat the nut in its pocket; later put the bolt in its hole.", NB, True),
 ("Do the nut first: seat it in its pocket. Then insert the bolt into its hole.", NB, True),
 ("Insert the bolt into its hole, but not until the nut is in its pocket.", NB, True),
 ("With the nut already seated in its pocket, insert the bolt into its hole.", NB, True),
 ("Put the nut in its pocket and the bolt in its hole.", None, False),
 ("Seat the bolt in its hole and the nut in its pocket.", None, False),
 ("Put both the nut and the bolt where they belong on the fixture.", None, False),
]
ok = 0
for s, order, want_ordered in CASES:
    try:
        ms = tp.parse(s)
    except Exception as e:
        print("ERROR", repr(s), repr(e)[:80]); continue
    kinds = [m.get("kind") for m in ms]
    ordered = any(m.get("ordered") for m in ms)
    good = (ordered == want_ordered) and (order is None or kinds == order)
    ok += good
    print(("ok  " if good else "MISS"), repr(s), "->", kinds, "ordered" if ordered else "unordered")
print(f"{ok}/{len(CASES)}")
