"""Track beta: the task families B's tasks_gen does not cover, in the engine's own task format.

Every task is checked with the engine's loader (TableTask.from_json: fit checks, spawn layout), so the engine's own
success test scores it and renders its goal views. Each task carries "family" in its description line and in
FAMILY (used by the weighted mix in mix.py). Engine limits that shape this list: at most 4 parts per task (hidden
tasks too), clutter at most 4 kit nuts / washers (our clutter generator adds more at run time), a hex pocket takes
only a nut.

  env -u PYTHONPATH ../DAVE/.venv/bin/python tracks/beta/gen_tasks_beta.py     # writes tracks/beta/tasks_beta/*.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tasks_beta"
sys.path.insert(0, str(HERE))

BOLTS = {"bolt_m16x50": ("bore_m16", 16), "bolt_m24x70": ("bore_m24", 24), "bolt_m30x100": ("bore_m30", 30)}
NUTS = {"nut_m24": ("hex_m24", 24), "nut_m30": ("hex_m30", 30), "nut_m36": ("hex_m36", 36)}
SMALL_NUTS = ("nut_m12", "nut_m16", "nut_m20")
WASHERS = ("washer_m12", "washer_m16", "washer_m20", "washer_m33")
POCKET_WORD = {"hex_m24": "smallest", "hex_m30": "middle", "hex_m36": "largest"}
HOLE_WORD = {"bore_m16": "smallest", "bore_m24": "middle", "bore_m30": "largest"}
WASHER_CLUTTER = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
NUT_CLUTTER = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
# Candidate spawn centres on the parts' side of the fixture (B's regions first); the engine's layout check picks.
# Kept off the SafetyBox edges (front plane x 0.95, right plane y -0.60): a spot at (0.94, -0.30) left the M30 bolt
# with no grasp inside the box margins (t_all_bolts 19/50).
SPOTS = [(0.70, -0.15), (0.70, -0.34), (0.87, -0.07), (0.80, -0.24), (0.60, -0.24), (0.58, -0.08), (0.62, -0.36),
         (0.78, -0.08), (0.52, -0.32), (0.82, -0.36)]
FAMILY: dict[str, str] = {}


def kind(p: str) -> str:
    return p.split("_")[0]


def short(p: str) -> str:
    """bolt_m16x50 -> b16, nut_m24 -> n24, washer_m33 -> w33."""
    return p[0] + p.split("_m")[1].split("x")[0]


def spawn(xy, part: str, jitter=(0.03, 0.03), pose: dict | None = None) -> dict:
    s = {"xy": list(xy), "jitter": list(jitter), "yaw_deg": 0, "yaw_jitter_deg": 30}
    if pose is not None:
        s["pose"] = pose
    elif kind(part) == "bolt":
        s["pose"] = {"lying": 2, "leaning": 1, "standing": 1}
    elif kind(part) == "nut":
        s["pose"] = {"lying": 7, "on_edge": 3}
    return s


def task(tid: str, family: str, parts: list, goals: list, instr: list[str], decoys=None, ordered=False,
         clutter=None) -> dict:
    t = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": instr,
         "clutter": clutter if clutter is not None else WASHER_CLUTTER, "parts": parts, "goals": goals,
         "ordered": ordered, "description": f"track beta, family {family}"}
    if decoys:
        t["decoys"] = decoys
    FAMILY[tid] = family
    return t


def placed(t: dict, specs: list[tuple[str, str, dict | None]]) -> dict | None:
    """Fill t["parts"] from (id, part, pose) with the first spawn spots the engine's layout check accepts."""
    from rc_engine.tasks.tabletop import TableTask
    for spots in itertools.permutations(SPOTS, len(specs)):
        t["parts"] = [{"id": i, "part": p, "spawn": spawn(xy, p, pose=pose)} for (i, p, pose), xy in zip(specs, spots)]
        try:
            TableTask.from_json(json.loads(json.dumps(t)), default_visibility="public")
            return t
        except ValueError as exc:
            last = exc
    print(f"  no layout for {t['task_id']}: {last}")
    return None


STAND = {"standing": 1}


def generate() -> list[dict]:
    import expert_lib  # noqa: F401  (puts the engine on sys.path)
    T: list[dict | None] = []
    # --- focus: washer onto a standing bolt (every washer that fits a kit bolt's shank, under its head)
    for w, b in (("washer_m33", "bolt_m24x70"), ("washer_m20", "bolt_m16x50"), ("washer_m16", "bolt_m16x50"),
                 ("washer_m33", "bolt_m30x100")):
        t = task(f"t_{short(w)}_on_{short(b)}", "washer_on_bolt", [], [{"part": "washer", "on": "bolt"}],
                 ["Put the washer on the bolt.", "Slide the washer over the standing bolt.",
                  "Place the washer onto the bolt's shank."], clutter=NUT_CLUTTER)
        T.append(placed(t, [("bolt", b, STAND), ("washer", w, None)]))
    # same, with the other washers on the table as decoys (pick the one that fits)
    for w, b, other in (("washer_m33", "bolt_m24x70", "washer_m20"), ("washer_m20", "bolt_m16x50", "washer_m33")):
        rel = "larger" if w == "washer_m33" else "smaller"
        t = task(f"t_{short(w)}_on_{short(b)}_d", "washer_on_bolt", [], [{"part": "washer", "on": "bolt"}],
                 [f"Put the {rel} washer on the bolt.", f"Slide the {rel} washer over the standing bolt."],
                 clutter=NUT_CLUTTER)
        T.append(placed(t, [("bolt", b, STAND), ("washer", w, None), ("other", other, None)]))
    # --- focus: nut into its pocket (small nuts too: they fit every pocket)
    for n, pocket in itertools.product(SMALL_NUTS, NUTS.values()):
        p = pocket[0]
        t = task(f"t_{short(n)}_in_{p.split('_')[1]}", "nut_pocket", [], [{"part": "nut", "seat": p}],
                 [f"Seat the nut in the {POCKET_WORD[p]} hex pocket.", f"Put the nut in the {POCKET_WORD[p]} hex pocket."])
        T.append(placed(t, [("nut", n, None)]))
    # --- focus: bolt into its hole, the washer variants (M20 over the M16 hole, bolts through washers)
    t = task("t_w20_m16", "bolt_hole", [], [{"part": "washer", "seat": "bore_m16"}],
             ["Lay the washer flat over the smallest hole.", "Place the washer over the smallest hole."],
             clutter=NUT_CLUTTER)
    T.append(placed(t, [("washer", "washer_m20", None)]))
    for b, w, bore in (("bolt_m24x70", "washer_m33", "bore_m24"), ("bolt_m24x70", "washer_m33", "bore_m30"),
                       ("bolt_m16x50", "washer_m20", "bore_m16")):
        t = task(f"t_{short(b)}_thru_{short(w)}_{bore.split('_')[1]}", "bolt_hole", [],
                 [{"part": "washer", "seat": bore}, {"part": "bolt", "seat": bore, "on": "washer"}],
                 [f"Put the washer over the {HOLE_WORD[bore]} hole, then insert the bolt through it.",
                  f"Lay the washer on the {HOLE_WORD[bore]} hole and insert the bolt through the washer."],
                 ordered=True, clutter=NUT_CLUTTER)
        T.append(placed(t, [("bolt", b, None), ("washer", w, None)]))
    # --- focus: any part into the tray (small parts, the M33 washer, bolts standing on their head)
    for p in (*SMALL_NUTS, *WASHERS):
        t = task(f"t_{short(p)}_tray", "tray", [], [{"part": kind(p), "seat": "tray"}],
                 [f"Pick up the {kind(p)} and place it in the tray.", f"Put the {kind(p)} in the tray.",
                  f"Move the {kind(p)} to the tray."],
                 clutter=NUT_CLUTTER if kind(p) == "washer" else WASHER_CLUTTER)
        T.append(placed(t, [(kind(p), p, None)]))
    for b in BOLTS:
        t = task(f"t_{short(b)}_tray_stand", "tray", [], [{"part": "bolt", "seat": "tray", "pose": "standing"}],
                 ["Stand the bolt on its head in the tray.", "Put the bolt in the tray, standing on its head."])
        T.append(placed(t, [("bolt", b, None)]))
    # --- long: several goals in one task (at most 4 parts)
    bolts = list(BOLTS)
    t = task("t_all_bolts", "long", [], [{"part": short(b), "seat": BOLTS[b][0]} for b in bolts],
             ["Insert each bolt into the hole that matches its size.", "Put all three bolts in their matching holes."])
    T.append(placed(t, [(short(b), b, None) for b in bolts]))
    nuts = list(NUTS)
    t = task("t_all_nuts", "long", [], [{"part": short(n), "seat": NUTS[n][0]} for n in nuts],
             ["Seat each nut in the hex pocket that matches its size.", "Put all three nuts in their hex pockets."])
    T.append(placed(t, [(short(n), n, None) for n in nuts]))
    for combo in (("bolt_m16x50", "nut_m24", "washer_m33"), ("bolt_m24x70", "nut_m30", "nut_m12"),
                  ("bolt_m30x100", "nut_m36", "washer_m20", "nut_m16")):
        t = task(f"t_tray_{''.join(short(p) for p in combo)}", "long", [],
                 [{"part": short(p), "seat": "tray"} for p in combo],
                 ["Put every part in the tray.", "Clear the table: move all the parts into the tray."])
        T.append(placed(t, [(short(p), p, None) for p in combo]))
    t = task("t_b16n24_b24n30", "long", [],
             [{"part": "b16", "seat": "bore_m16"}, {"part": "n24", "seat": "hex_m24"},
              {"part": "b24", "seat": "bore_m24"}, {"part": "n30", "seat": "hex_m30"}],
             ["Insert both bolts into their matching holes and seat both nuts in their hex pockets."])
    T.append(placed(t, [("b16", "bolt_m16x50", None), ("n24", "nut_m24", None), ("b24", "bolt_m24x70", None),
                        ("n30", "nut_m30", None)]))
    # three-part stacks: washer over a hole, bolt through it, and a nut in its pocket
    for b, bore, n in (("bolt_m30x100", "bore_m30", "nut_m24"), ("bolt_m30x100", "bore_m30", "nut_m36"),
                       ("bolt_m24x70", "bore_m24", "nut_m30")):
        t = task(f"t_stack_{short(b)}_{short(n)}", "long", [],
                 [{"part": "washer", "seat": bore}, {"part": "bolt", "seat": bore, "on": "washer"},
                  {"part": "nut", "seat": NUTS[n][0]}],
                 ["Put the washer over the bolt's hole, insert the bolt through it, and seat the nut in its hex pocket."],
                 ordered=False, clutter=WASHER_CLUTTER)
        T.append(placed(t, [("bolt", b, None), ("washer", "washer_m33", None), ("nut", n, None)]))
    # ordered versions
    t = task("t_all_bolts_ordered", "long", [], [{"part": short(b), "seat": BOLTS[b][0]} for b in bolts],
             ["Insert the bolts into their matching holes from smallest to largest."], ordered=True)
    T.append(placed(t, [(short(b), b, None) for b in bolts]))
    t = task("t_all_nuts_ordered", "long", [], [{"part": short(n), "seat": NUTS[n][0]} for n in reversed(nuts)],
             ["Seat the nuts in their hex pockets from largest to smallest."], ordered=True)
    T.append(placed(t, [(short(n), n, None) for n in nuts]))
    for b, bore, n in (("bolt_m30x100", "bore_m30", "nut_m24"), ("bolt_m24x70", "bore_m24", "nut_m36")):
        t = task(f"t_stack_{short(b)}_{short(n)}_nf", "long", [],
                 [{"part": "nut", "seat": NUTS[n][0]}, {"part": "washer", "seat": bore},
                  {"part": "bolt", "seat": bore, "on": "washer"}],
                 ["First seat the nut in its hex pocket, then lay the washer over the bolt's hole and insert the bolt "
                  "through it."], ordered=True, clutter=WASHER_CLUTTER)
        T.append(placed(t, [("bolt", b, None), ("washer", "washer_m33", None), ("nut", n, None)]))
    t = task("t_tray_then_hole", "long", [], [{"part": "nut", "seat": "tray"}, {"part": "bolt", "seat": "bore_m24"}],
             ["First put the nut in the tray, then insert the bolt into the middle hole."], ordered=True)
    T.append(placed(t, [("nut", "nut_m30", None), ("bolt", "bolt_m24x70", None)]))
    return [t for t in T if t is not None]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()
    tasks = generate()
    for t in tasks:
        (OUT / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1))
    fams = {t["task_id"]: FAMILY[t["task_id"]] for t in tasks}
    (HERE / "families_beta.json").write_text(json.dumps(fams, indent=1))  # not in the pack dir: the engine loads *.json there
    counts: dict[str, int] = {}
    for f in fams.values():
        counts[f] = counts.get(f, 0) + 1
    print(f"{len(tasks)} tasks -> {OUT}  {counts}")


if __name__ == "__main__":
    main()
