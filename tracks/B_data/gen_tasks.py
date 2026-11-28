"""Generate engine task files for part x seat coverage (track B synthetic data).

Every valid pairing of the kit's goal parts with their seats, in the engine's own task format
(assets/tasks/*.json), so the engine's own success test scores them and renders their goal views:
  - each bolt (M16x50, M24x70, M30x100) into its hole, alone and with another bolt as a decoy
  - each nut (M24, M30, M36) into its hex pocket, alone and with another nut as a decoy
  - any part (3 bolts, 3 nuts, M33 washer) into the tray
  - bolt + nut pairs (every bolt x every nut) into their seats, unordered and ordered both ways
Clutter: small M12-M20 washers (and nuts where no nut is named) as in the public tasks.
Phrasings name parts by kind and relative size only (RULES.md). The public tasks are not regenerated.

  python tracks/B_data/gen_tasks.py            # writes tracks/B_data/tasks_gen/*.json
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "tasks_gen"
BOLTS = {"bolt_m16x50": ("bore_m16", 16), "bolt_m24x70": ("bore_m24", 24), "bolt_m30x100": ("bore_m30", 30)}
NUTS = {"nut_m24": ("hex_m24", 24), "nut_m30": ("hex_m30", 30), "nut_m36": ("hex_m36", 36)}
WASHER = "washer_m33"
# spawn regions on the parts' side of the fixture (as the public tasks): A/B side by side, C past the far corner
A, B, C = [0.70, -0.15], [0.70, -0.34], [0.87, -0.07]
WASHER_CLUTTER = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
NUT_CLUTTER = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]


def bolt_poses(part: str) -> dict:
    return {"lying": 2, "leaning": 1, "standing": 1}  # every start mode for every bolt


def spawn(xy, part: str, jitter=(0.045, 0.028)) -> dict:
    s = {"xy": list(xy), "jitter": list(jitter), "yaw_deg": 0, "yaw_jitter_deg": 30}
    if part.startswith("bolt"):
        s["pose"] = bolt_poses(part)
    elif part.startswith("nut"):
        s["pose"] = {"lying": 7, "on_edge": 3}
    return s


def short(p: str) -> str:
    """bolt_m16x50 -> b16, nut_m24 -> n24, washer_m33 -> w33 (task ids are at most 32 chars)."""
    k = p.split("_")[0][0]
    return k + p.split("_m")[1].split("x")[0]


def rel(size: int, other: int) -> str:
    return "smaller" if size < other else "larger"


def task(tid: str, parts: list, goals: list, instr: list[str], decoys=None, ordered=False, clutter=None,
         spawn_swap=False) -> dict:
    t = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": instr,
         "clutter": clutter if clutter is not None else WASHER_CLUTTER, "parts": parts, "goals": goals,
         "ordered": ordered, "description": f"generated coverage task {tid} (track B)"}
    if decoys:
        t["decoys"] = decoys
    if spawn_swap:
        t["spawn_swap"] = True
    return t


def generate() -> list[dict]:
    T = []
    # bolt -> its hole, alone
    for b, (bore, _s) in BOLTS.items():
        T.append(task(f"g_{short(b)}_hole", [{"id": "bolt", "part": b, "spawn": spawn(A, b)}],
                      [{"part": "bolt", "seat": bore}],
                      ["Insert the bolt into the hole that matches its size.", "Put the bolt in its matching hole.",
                       "Seat the bolt in the hole that fits it.", "Stand the bolt head-up in its hole."]))
    # bolt -> its hole, with another bolt as decoy (no bolt in any hole but the target in its own)
    for (b, (bore, s)), (d, (_db, ds)) in itertools.permutations(BOLTS.items(), 2):
        w = rel(s, ds)
        T.append(task(f"g_{short(b)}_hole_d{short(d)[1:]}",
                      [{"id": "target", "part": b, "spawn": spawn(A, b) if "m30" not in b + d else spawn(A, b, (0.03, 0.012))},
                       {"id": "decoy", "part": d, "spawn": spawn(B, d) if "m30" not in b + d else spawn([0.66, -0.40], d, (0.02, 0.012))}],
                      [{"part": "target", "seat": bore}],
                      [f"Insert the {w} bolt into the hole that matches its size.",
                       f"Put the {w} of the two bolts in its matching hole.", f"Seat the {w} bolt in its hole."],
                      decoys=[{"part": "decoy", "not_in": list(v[0] for v in BOLTS.values())}], spawn_swap=True))
    # nut -> its pocket, alone and with a decoy nut
    for n, (pocket, _s) in NUTS.items():
        T.append(task(f"g_{short(n)}_pocket", [{"id": "nut", "part": n, "spawn": spawn(C, n, (0.03, 0.04))}],
                      [{"part": "nut", "seat": pocket}],
                      ["Seat the nut in the hex pocket that matches its size.", "Put the nut in its hex pocket.",
                       "Place the nut flat in its matching hex pocket."], clutter=WASHER_CLUTTER))
    for (n, (pocket, s)), (d, (_dp, ds)) in itertools.permutations(NUTS.items(), 2):
        w = rel(s, ds)
        T.append(task(f"g_{short(n)}_pocket_d{short(d)[1:]}",
                      [{"id": "target", "part": n, "spawn": spawn(C, n, (0.03, 0.04))},
                       {"id": "decoy", "part": d, "spawn": spawn(A, d)}],
                      [{"part": "target", "seat": pocket}],
                      [f"Seat the {w} nut in the hex pocket that matches its size.", f"Put the {w} nut in its hex pocket."],
                      decoys=[{"part": "decoy", "not_in": list(v[0] for v in NUTS.values())}]))
    # any part -> tray
    for p in [*BOLTS, *NUTS, WASHER]:
        kind = "bolt" if p.startswith("bolt") else ("nut" if p.startswith("nut") else "washer")
        if p in ("bolt_m30x100", WASHER):
            continue  # the public bolt_to_tray task
        T.append(task(f"g_{short(p)}_tray", [{"id": kind, "part": p, "spawn": spawn([0.72, -0.22], p, (0.06, 0.06))}],
                      [{"part": kind, "seat": "tray"}],
                      [f"Pick up the {kind} and place it in the tray.", f"Put the {kind} in the tray.",
                       f"Move the {kind} to the tray.", f"Drop the {kind} into the tray."],
                      clutter=WASHER_CLUTTER if kind == "nut" else NUT_CLUTTER))
    # bolt + nut into their seats (every combination; the public one is M16 + M30 with an M24 decoy)
    for (b, (bore, _bs)), (n, (pocket, _ns)) in itertools.product(BOLTS.items(), NUTS.items()):
        parts = [{"id": "bolt", "part": b, "spawn": spawn(B if b == "bolt_m30x100" else A, b)},
                 {"id": "nut", "part": n, "spawn": spawn(C, n, (0.03, 0.04))}]
        T.append(task(f"g_{short(b)}{short(n)}", parts, [{"part": "bolt", "seat": bore}, {"part": "nut", "seat": pocket}],
                      ["Insert the bolt into the hole that matches its size and seat the nut in its hex pocket.",
                       "Put the bolt in its matching hole and the nut in its matching hex pocket.",
                       "Seat the nut in its hex pocket and the bolt in its hole."]))
        T.append(task(f"g_{short(b)}{short(n)}_bf", parts, [{"part": "bolt", "seat": bore}, {"part": "nut", "seat": pocket}],
                      ["Insert the bolt into its hole first, then seat the nut in its hex pocket."], ordered=True))
        T.append(task(f"g_{short(b)}{short(n)}_nf", parts, [{"part": "nut", "seat": pocket}, {"part": "bolt", "seat": bore}],
                      ["Seat the nut in its hex pocket first, then insert the bolt into its hole."], ordered=True))
    # washer: flat over each hole (fits all three), on the standing M30 bolt, M30 bolt through it into its hole
    for bore in ("bore_m16", "bore_m24", "bore_m30"):
        T.append(task(f"g_w33_{bore.split('_')[1]}", [{"id": "washer", "part": WASHER, "spawn": spawn([0.72, -0.22], WASHER, (0.06, 0.06))}],
                      [{"part": "washer", "seat": bore}],
                      [f"Lay the washer flat over the {'smallest' if bore.endswith('16') else ('middle' if bore.endswith('24') else 'largest')} hole.",
                       "Place the washer over the hole."], clutter=NUT_CLUTTER))
    standing = {"xy": [0.70, -0.30], "jitter": [0.04, 0.03], "yaw_deg": 0, "yaw_jitter_deg": 30, "pose": {"standing": 1}}
    T.append(task("g_w33_on_b30", [{"id": "bolt", "part": "bolt_m30x100", "spawn": standing},
                                   {"id": "washer", "part": WASHER, "spawn": spawn([0.86, -0.10], WASHER, (0.03, 0.03))}],
                  [{"part": "washer", "on": "bolt"}],
                  ["Put the washer on the bolt.", "Slide the washer over the standing bolt."], clutter=NUT_CLUTTER))
    T.append(task("g_b30_thru_w33", [{"id": "bolt", "part": "bolt_m30x100", "spawn": spawn(B, "bolt_m30x100")},
                                     {"id": "washer", "part": WASHER, "spawn": spawn([0.86, -0.10], WASHER, (0.03, 0.03))}],
                  [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}],
                  ["Put the washer over the largest hole, then insert the bolt through it.",
                   "Lay the washer on the bolt's hole and insert the bolt through the washer."], ordered=True,
                  clutter=NUT_CLUTTER))
    # cross fits the engine accepts: M24 bolt in the M30 hole; smaller nuts in larger pockets
    T.append(task("g_b24_in_bore30", [{"id": "bolt", "part": "bolt_m24x70", "spawn": spawn(A, "bolt_m24x70")}],
                  [{"part": "bolt", "seat": "bore_m30"}], ["Insert the bolt into the largest hole."]))
    # (the M24 nut in the 60 mm M36 pocket is left out: it lies loose there, no flat alignment to speak of)
    for n, pocket in (("nut_m24", "hex_m30"), ("nut_m30", "hex_m36")):
        T.append(task(f"g_{short(n)}_in_{pocket.split('_')[1]}", [{"id": "nut", "part": n, "spawn": spawn(C, n, (0.03, 0.04))}],
                      [{"part": "nut", "seat": pocket}], [f"Seat the nut in the {'middle' if pocket.endswith('30') else 'largest'} hex pocket."]))
    return T


def main() -> None:
    OUT.mkdir(exist_ok=True)
    tasks = generate()
    for t in tasks:
        (OUT / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1))
    print(f"{len(tasks)} tasks -> {OUT}")


if __name__ == "__main__":
    main()
