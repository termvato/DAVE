"""Per-task best-of on the public sub-32 tree: each task id plays as the released sub-28, sub-29 or sub-32 did.

  python bestof32.py SRC DST 3=32 1=28 4=29 2=32 bolt_to_tray=32 bolt_and_nut_to_fixture=32

SRC is a copy of public sub-32 (0026ec0). Only TASK_FLAGS_DEFAULT changes; the real-arm list, the stack and the fixture
fix stay as released. Measured basis: the sub-32 code with RCP_CARRY_BLEND=0 (+ RC_THREADGRASP=0 and sub-28's map)
reproduces the released sub-28 episode for episode, and with sub-29's map the released sub-29.
"""
import ast
import pathlib
import re
import shutil
import sys

FIVE = "RCP_TRAYFAST=0+RC_B30_AFTER_TOPPLE=0+RCP_LOOKYAW=0+RC_B1_FAST=0+RC_PHASE_SEARCH=0"
OWN = {  # what each released build's own map said for the id
    "32": {"3": "RCP_MEMORY=1+RCP_FIXER_PRE=1+RCP_FULLRATE=1+RCP_VIEW_MOD=1+RCP_LC_SKIPBOLT=1", "1": FIVE + "+RCP_FULLRATE=1",
           "4": "RCP_FULLRATE=1+RCP_VIEW_MOD=1+RCP_LC_SKIPBOLT=1", "2": "RCP_FULLRATE=1",
           "bolt_and_nut_to_fixture": "RCP_VIEW_MOD=1+RCP_LC_SKIPBOLT=1"},
    "29": {"3": "RCP_MEMORY=1+RCP_FIXER_PRE=1+RCP_FULLRATE=1", "1": FIVE, "4": "RCP_FULLRATE=1"},
    "28": {"3": "RCP_MEMORY=1+RCP_FIXER_PRE=1", "1": FIVE + "+RCP_RETIME=0", "4": "RCP_FULLRATE=1"},
}
EXTRA = {"32": "", "29": "RCP_CARRY_BLEND=0", "28": "RCP_CARRY_BLEND=0+RC_THREADGRASP=0"}  # undo sub-32's defaults
IDS = ("3", "1", "4", "2", "bolt_and_nut_to_fixture", "bolt_to_tray")  # sub-32's own order first


def entry(tid: str, build: str) -> str:
    return "+".join(p for p in (OWN[build].get(tid, ""), EXTRA[build]) if p)


def main() -> None:
    src, dst, picks = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
    assert set(picks) == set(IDS), f"name every id: {IDS}"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    p = pathlib.Path(dst) / "rcpolicy/agent.py"
    a = p.read_text()
    m = re.search(r"^    TASK_FLAGS_DEFAULT = '([^']*)'$", a, flags=re.M)
    own = ";".join(f"{t}:{OWN['32'][t]}" for t in IDS if t in OWN["32"])
    assert m and m.group(1) == own, "SRC is not public sub-32:\n" + (m.group(1) if m else "no map") + "\n" + own
    tmap = ";".join(f"{t}:{entry(t, picks[t])}" for t in IDS if entry(t, picks[t]))
    a = a.replace(m.group(0), f"    TASK_FLAGS_DEFAULT = '{tmap}'")
    ast.parse(a)
    p.write_text(a)
    print(dst, "picks", picks)
    print("   task map:", tmap)


if __name__ == "__main__":
    main()
