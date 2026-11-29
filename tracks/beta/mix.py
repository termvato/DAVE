"""Track beta weighted task mix (agreed with Eren, 28 Nov): which tasks, how many demos each.

  bolt_hole       20 %   each bolt into its hole, alone or with a decoy bolt
  nut_pocket      20 %   each nut into a pocket (its own, a larger one, small nuts), alone or with a decoy nut
  tray            15 %   any part into the tray, bolts standing on their head too
  washer_on_bolt  15 %   a washer onto a standing bolt (with and without a decoy washer)
  other           20 %   washer over a hole, bolt through a washer, bolt + nut pairs, cross fits
  long            10 %   several goals, three-part stacks, ordered versions

A family's demos are split evenly over its tasks. Only successful episodes are saved, so a task the expert fails
often costs more attempts (the recorder caps them) and ends up with fewer demos.

  env -u PYTHONPATH ../DAVE/.venv/bin/python tracks/beta/mix.py 20000     # print the split of 20,000 demos
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKS = ("tasks_gen", "tasks_beta")
PUBLIC = ("bolt_and_nut_to_fixture", "bolt_to_tray")
# Left out of the mix: the engine's pocket floor colliders leave a gap at the centre, so an M12 nut (18 mm) sinks
# 7-11 mm and tilts in any pocket (fails the height check); the same physics is judged, so a hidden task is unlikely.
EXCLUDE = {"t_n12_in_m24", "t_n12_in_m30", "t_n12_in_m36"}
WEIGHTS = {"bolt_hole": 0.20, "nut_pocket": 0.20, "tray": 0.15, "washer_on_bolt": 0.15, "other": 0.20, "long": 0.10}


def family(task: str) -> str:
    if task == "bolt_to_tray" or re.fullmatch(r"[gt]_\w+_tray(_stand)?", task):
        return "tray"
    if re.fullmatch(r"g_b\d+_hole(_d\d+)?", task):
        return "bolt_hole"
    if re.fullmatch(r"g_n\d+_pocket(_d\d+)?", task) or re.fullmatch(r"t_n\d+_in_m\d+", task) \
            or re.fullmatch(r"g_n\d+_in_m\d+", task):
        return "nut_pocket"
    if re.fullmatch(r"[gt]_w\d+_on_b\d+(_d)?", task):
        return "washer_on_bolt"
    if task.startswith(("t_all_", "t_tray_", "t_stack_", "t_b16n24_b24n30")):
        return "long"
    return "other"


def all_tasks() -> list[tuple[str, str | None]]:
    """(task id, task file or None for a public task)."""
    out: list[tuple[str, str | None]] = [(t, None) for t in PUBLIC]
    for pack in PACKS:
        out += [(p.stem, str(p)) for p in sorted((HERE / pack).glob("*.json"))]
    return out


def allocation(total: int) -> dict[str, tuple[int, str | None, str]]:
    """task -> (demos wanted, task file, family)."""
    by_fam: dict[str, list[tuple[str, str | None]]] = {}
    for t, f in all_tasks():
        if t in EXCLUDE:
            continue
        by_fam.setdefault(family(t), []).append((t, f))
    out = {}
    for fam, w in WEIGHTS.items():
        tasks = by_fam.get(fam, [])
        for t, f in tasks:
            out[t] = (max(1, round(total * w / len(tasks))), f, fam)
    return out


def main() -> None:
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    alloc = allocation(total)
    fams: dict[str, list] = {}
    for t, (n, _f, fam) in alloc.items():
        fams.setdefault(fam, []).append((t, n))
    for fam, items in fams.items():
        print(f"{fam:15s} {sum(n for _, n in items):6d} demos over {len(items):2d} tasks  "
              f"(e.g. {', '.join(t for t, _ in items[:4])})")
    print(f"total {sum(n for n, _f, _ in alloc.values())} demos, {len(alloc)} tasks")


if __name__ == "__main__":
    main()
