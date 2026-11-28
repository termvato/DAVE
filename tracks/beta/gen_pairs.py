"""Paired tasks for track beta (Alpha's request, agreed with Eren 28 Nov): one scene, two tasks that differ only in
which part is the target, so a policy has to read the instruction ("the smaller bolt" vs "the larger bolt").

Both tasks of a pair list the same parts with the same spawns; only goals, decoys and instructions differ. With the
same seed the engine lays out the same scene, and beta_clutter keeps clutter off every part of a `p_` task (not
only the goal parts), so the clutter matches too (checked: identical part and clutter poses). The recorder records
both on the same seed and saves them only together (pair_id in the sidecar).

  python3 tracks/beta/gen_pairs.py      # writes tracks/beta/tasks_pairs/p_<scene>_<a|b>.json
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tasks_pairs"
BORES = ["bore_m16", "bore_m24", "bore_m30"]
HEXES = ["hex_m24", "hex_m30", "hex_m36"]


def _base(path: str) -> dict:
    return json.loads((HERE / path).read_text())


def _parts(base: dict, ids: list[str]) -> list[dict]:
    """The base task's parts, renamed (same kit parts and spawns, same order)."""
    out = []
    for p, new in zip(base["parts"], ids):
        out.append({**p, "id": new})
    return out


def _task(tid: str, base: dict, parts: list[dict], goals: list[dict], decoys: list[dict], instr: list[str]) -> dict:
    t = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": instr,
         "clutter": base.get("clutter", []), "parts": parts, "goals": goals, "ordered": False,
         "description": f"track beta paired task {tid} (gen_pairs.py)"}
    if decoys:
        t["decoys"] = decoys
    if base.get("spawn_swap"):
        t["spawn_swap"] = True
    return t


def scenes() -> dict[str, tuple[dict, dict]]:
    out = {}
    # two bolts: the smaller or the larger into its hole
    for small, large, src in ((16, 24, "tasks_gen/g_b16_hole_d24.json"), (16, 30, "tasks_gen/g_b16_hole_d30.json"),
                              (24, 30, "tasks_gen/g_b24_hole_d30.json")):
        b = _base(src)
        parts = _parts(b, ["small", "large"])
        a = _task(f"p_bb{small}_{large}_a", b, parts, [{"part": "small", "seat": f"bore_m{small}"}],
                  [{"part": "large", "not_in": BORES}],
                  ["Insert the smaller bolt into the hole that matches its size.",
                   "Put the smaller of the two bolts in its matching hole.", "Seat the smaller bolt in its hole."])
        z = _task(f"p_bb{small}_{large}_b", b, parts, [{"part": "large", "seat": f"bore_m{large}"}],
                  [{"part": "small", "not_in": BORES}],
                  ["Insert the larger bolt into the hole that matches its size.",
                   "Put the larger of the two bolts in its matching hole.", "Seat the larger bolt in its hole."])
        out[f"bb{small}_{large}"] = (a, z)
    # two nuts: the smaller or the larger into its pocket
    for small, large, src in ((24, 30, "tasks_gen/g_n24_pocket_d30.json"), (24, 36, "tasks_gen/g_n24_pocket_d36.json"),
                              (30, 36, "tasks_gen/g_n30_pocket_d36.json")):
        b = _base(src)
        parts = _parts(b, ["small", "large"])
        a = _task(f"p_nn{small}_{large}_a", b, parts, [{"part": "small", "seat": f"hex_m{small}"}],
                  [{"part": "large", "not_in": HEXES}],
                  ["Seat the smaller nut in the hex pocket that matches its size.",
                   "Put the smaller nut in its hex pocket.", "Place the smaller of the two nuts in its matching pocket."])
        z = _task(f"p_nn{small}_{large}_b", b, parts, [{"part": "large", "seat": f"hex_m{large}"}],
                  [{"part": "small", "not_in": HEXES}],
                  ["Seat the larger nut in the hex pocket that matches its size.",
                   "Put the larger nut in its hex pocket.", "Place the larger of the two nuts in its matching pocket."])
        out[f"nn{small}_{large}"] = (a, z)
    # a bolt and a nut: only the bolt into its hole, or only the nut into its pocket
    for bolt, nut in ((16, 24), (24, 30), (30, 36)):
        b = _base(f"tasks_gen/g_b{bolt}n{nut}.json")
        parts = _parts(b, ["bolt", "nut"])
        a = _task(f"p_bn{bolt}_{nut}_a", b, parts, [{"part": "bolt", "seat": f"bore_m{bolt}"}],
                  [{"part": "nut", "not_in": HEXES}],
                  ["Insert the bolt into the hole that matches its size.", "Put the bolt in its matching hole.",
                   "Seat the bolt in its hole and leave the nut where it is."])
        z = _task(f"p_bn{bolt}_{nut}_b", b, parts, [{"part": "nut", "seat": f"hex_m{nut}"}],
                  [{"part": "bolt", "not_in": BORES}],
                  ["Seat the nut in the hex pocket that matches its size.", "Put the nut in its hex pocket.",
                   "Seat the nut in its pocket and leave the bolt where it is."])
        out[f"bn{bolt}_{nut}"] = (a, z)
    # a bolt and a nut: only the bolt, or only the nut, into the tray
    for bolt, nut in ((24, 30), (16, 36)):
        b = _base(f"tasks_gen/g_b{bolt}n{nut}.json")
        parts = _parts(b, ["bolt", "nut"])
        a = _task(f"p_tray_b{bolt}n{nut}_a", b, parts, [{"part": "bolt", "seat": "tray"}],
                  [{"part": "nut", "not_in": ["tray"]}],
                  ["Put the bolt in the tray.", "Pick up the bolt and place it in the tray.",
                   "Move the bolt to the tray and leave the nut."])
        z = _task(f"p_tray_b{bolt}n{nut}_b", b, parts, [{"part": "nut", "seat": "tray"}],
                  [{"part": "bolt", "not_in": ["tray"]}],
                  ["Put the nut in the tray.", "Pick up the nut and place it in the tray.",
                   "Move the nut to the tray and leave the bolt."])
        out[f"tray_b{bolt}n{nut}"] = (a, z)
    # (no washer pair: of the kit washers only the M33 fits over a bolt shank (M24 / M30); the M33 slips over
    # the M16's head, so two washers that both fit one bolt do not exist)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for scene, pair in scenes().items():
        for t in pair:
            (OUT / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1) + "\n")
    print(f"{len(scenes())} scenes, {2 * len(scenes())} tasks -> {OUT}")


if __name__ == "__main__":
    main()
