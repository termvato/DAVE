"""Hard hidden-like set (track D, calibration to the JUDGED score): tasks that use the engine features the judged hidden
tasks can use and our first sets underused: per-seed variants, same-type decoys, standing / leaning / on-edge starts,
standing-bolt-in-tray goals, washer stacks (washer on a standing bolt, bolt through a washer), two- and three-part
tasks, ordered tasks, wider wording. Built only from the engine docs (tabletop.py docstring) and Track B's task
format; nothing from the sealed or blind sets. Writes tracks/D_eval/packs_hard/*.json and groups.json.

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/gen_hard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "packs_hard"
A, B, C, D = [0.70, -0.15], [0.70, -0.34], [0.87, -0.07], [0.86, -0.25]
B2, E = [0.66, -0.40], [0.70, -0.12]  # second bolt (B's two-bolt layout); washer spot clear of a bolt at B
JA, JB = (0.03, 0.012), (0.02, 0.012)
WCL = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
NCL = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
BORE = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}
HEX = {"nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
BORES, HEXES = list(BORE.values()), list(HEX.values())
SIZE = {"bolt_m16x50": "smallest", "bolt_m24x70": "medium", "bolt_m30x100": "largest",
        "nut_m24": "smallest", "nut_m30": "medium", "nut_m36": "largest"}


def part(pid, kit, xy, pose=None, jit=(0.045, 0.028)):
    s = {"xy": list(xy), "jitter": list(jit), "yaw_deg": 0, "yaw_jitter_deg": 30}
    if pose:
        s["pose"] = pose
    return {"id": pid, "part": kit, "spawn": s}


BOLT_HARD = {"lying": 1, "leaning": 1, "standing": 1}
NUT_HARD = {"lying": 1, "on_edge": 1}


def task(tid, instructions, parts, goals, decoys=None, ordered=False, clutter=None, variants=None):
    t = {"task_id": tid, "kind": "tabletop", "visibility": "public", "instructions": instructions,
         "clutter": clutter if clutter is not None else WCL, "ordered": ordered,
         "description": f"track D hard calibration task {tid}"}
    if variants:
        t["variants"] = variants
    else:
        t["parts"], t["goals"] = parts, goals
        if decoys:
            t["decoys"] = decoys
    return t


def bolt_var(target, decoy):
    return {"parts": [part("bolt", target, A, BOLT_HARD, JA), part("other", decoy, B2, BOLT_HARD, JB)],
            "goals": [{"part": "bolt", "seat": BORE[target]}],
            "decoys": [{"part": "other", "not_in": BORES}],
            "instructions": [f"Insert the {SIZE[target]} bolt into the hole that fits it.",
                             f"Only the {SIZE[target]} bolt goes in its hole; leave the other bolt on the table."]}


def nut_var(target, decoy):
    return {"parts": [part("nut", target, C, NUT_HARD, (0.03, 0.04)), part("other", decoy, D, NUT_HARD, (0.03, 0.03))],
            "goals": [{"part": "nut", "seat": HEX[target]}],
            "decoys": [{"part": "other", "not_in": HEXES}],
            "instructions": [f"Put the {SIZE[target]} nut flat in its hex pocket.",
                             f"Seat the {SIZE[target]} hex nut in the pocket that matches it and leave the other nut."]}


def build() -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = {"H1": [], "H2": [], "H3": [], "H4": []}
    # H1 bolt -> hole
    g["H1"].append(task("hd_bolt_var", [], None, None, variants=[
        bolt_var("bolt_m16x50", "bolt_m24x70"), bolt_var("bolt_m24x70", "bolt_m30x100"),
        bolt_var("bolt_m30x100", "bolt_m16x50")]))
    g["H1"].append(task("hd_b30_stand_d24", ["Put the biggest bolt upright in its hole.",
                                             "Stand the long bolt in the hole that matches it."],
                        [part("bolt", "bolt_m30x100", A, {"standing": 1, "leaning": 1}, JA),
                         part("other", "bolt_m24x70", B2, BOLT_HARD, JB)],
                        [{"part": "bolt", "seat": "bore_m30"}], [{"part": "other", "not_in": BORES}]))
    g["H1"].append(task("hd_two_bolts", ["Insert both bolts into their matching holes.",
                                         "Each bolt goes into the hole of its size."],
                        [part("b1", "bolt_m16x50", A, BOLT_HARD, JA), part("b2", "bolt_m24x70", B2, BOLT_HARD, JB)],
                        [{"part": "b1", "seat": "bore_m16"}, {"part": "b2", "seat": "bore_m24"}]))
    g["H1"].append(task("hd_b30_thru_w33", ["Lay the washer over the largest hole, then push the bolt through it.",
                                            "Put the washer on the big hole first and then the bolt through the washer."],
                        [part("bolt", "bolt_m30x100", B, BOLT_HARD), part("washer", "washer_m33", C, None, (0.03, 0.03))],
                        [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"}],
                        ordered=True, clutter=NCL))
    # H2 nut -> pocket
    g["H2"].append(task("hd_nut_var", [], None, None, clutter=NCL[:0] or WCL, variants=[
        nut_var("nut_m24", "nut_m30"), nut_var("nut_m30", "nut_m36"), nut_var("nut_m36", "nut_m24")]))
    g["H2"].append(task("hd_two_nuts", ["Seat both nuts in their hex pockets.", "Each nut goes flat into its own pocket."],
                        [part("n1", "nut_m30", C, NUT_HARD, (0.03, 0.04)), part("n2", "nut_m36", D, NUT_HARD, (0.03, 0.03))],
                        [{"part": "n1", "seat": "hex_m30"}, {"part": "n2", "seat": "hex_m36"}]))
    g["H2"].append(task("hd_n24_edge_2dec", ["Put the smallest nut in its pocket.",
                                             "Only the little nut goes into the fixture, flat in its hex pocket."],
                        [part("nut", "nut_m24", D, {"on_edge": 1}, (0.03, 0.03)),
                         part("o1", "nut_m30", C, NUT_HARD, (0.03, 0.04)), part("o2", "nut_m36", A, NUT_HARD)],
                        [{"part": "nut", "seat": "hex_m24"}],
                        [{"part": "o1", "not_in": HEXES}, {"part": "o2", "not_in": HEXES}]))
    g["H2"].append(task("hd_nut_and_tray", ["Seat the nut in its hex pocket and put the bolt in the tray.",
                                            "Nut into its pocket, bolt into the tray."],
                        [part("nut", "nut_m36", C, NUT_HARD, (0.03, 0.04)), part("bolt", "bolt_m24x70", B, BOLT_HARD)],
                        [{"part": "nut", "seat": "hex_m36"}, {"part": "bolt", "seat": "tray"}]))
    # H3 tray / washer
    g["H3"].append(task("hd_bolt_stand_tray", ["Stand the bolt on its head in the tray.",
                                               "Put the bolt upright, head down, in the tray."],
                        [part("bolt", "bolt_m24x70", A, BOLT_HARD)], [{"part": "bolt", "seat": "tray", "pose": "standing"}]))
    g["H3"].append(task("hd_w33_on_b30", ["Put the washer on the bolt.", "Drop the big washer over the standing bolt."],
                        [part("bolt", "bolt_m30x100", B, {"standing": 1}, (0.04, 0.03)),
                         part("washer", "washer_m33", C, None, (0.03, 0.03))],
                        [{"part": "washer", "on": "bolt"}], clutter=NCL))
    g["H3"].append(task("hd_w33_hole_dec", ["Lay the washer flat over the hole of the matching bolt.",
                                            "Put the washer over the largest hole."],
                        [part("washer", "washer_m33", C, None, (0.03, 0.03)), part("other", "nut_m30", D, NUT_HARD)],
                        [{"part": "washer", "seat": "bore_m30"}], [{"part": "other", "not_in": HEXES + BORES}], clutter=WCL[:2]))
    g["H3"].append(task("hd_tray_three", ["Clear the bolt, the nut and the washer into the tray.",
                                          "Put all three parts in the tray."],
                        [part("bolt", "bolt_m16x50", A, BOLT_HARD), part("nut", "nut_m30", C, NUT_HARD, (0.03, 0.04)),
                         part("washer", "washer_m33", D, None, (0.03, 0.03))],
                        [{"part": "bolt", "seat": "tray"}, {"part": "nut", "seat": "tray"},
                         {"part": "washer", "seat": "tray"}], clutter=NCL))
    # H4 two / three part
    g["H4"].append(task("hd_b30n36_nf", ["Seat the nut in its pocket first, then the bolt in its hole.",
                                         "First the nut, then the bolt, each in its own seat."],
                        [part("bolt", "bolt_m30x100", B, BOLT_HARD), part("nut", "nut_m36", C, NUT_HARD, (0.03, 0.04))],
                        [{"part": "nut", "seat": "hex_m36"}, {"part": "bolt", "seat": "bore_m30"}], ordered=True))
    g["H4"].append(task("hd_bn_dec", ["Insert the smallest bolt in its hole and seat the largest nut in its pocket.",
                                      "Small bolt into its hole, big nut into its pocket; leave the rest."],
                        [part("bolt", "bolt_m16x50", A, BOLT_HARD, JA), part("nut", "nut_m36", C, NUT_HARD, (0.03, 0.04)),
                         part("ob", "bolt_m30x100", B2, BOLT_HARD, JB), part("on", "nut_m24", D, NUT_HARD, (0.03, 0.03))],
                        [{"part": "bolt", "seat": "bore_m16"}, {"part": "nut", "seat": "hex_m36"}],
                        [{"part": "ob", "not_in": BORES}, {"part": "on", "not_in": HEXES}]))
    g["H4"].append(task("hd_wbn_three", ["Put the washer over the largest hole, the bolt through it, and the nut in its pocket.",
                                         "Washer on the big hole, bolt through the washer, then the nut into its hex pocket."],
                        [part("bolt", "bolt_m30x100", B, BOLT_HARD), part("washer", "washer_m33", E, None, (0.02, 0.02)),
                         part("nut", "nut_m24", C, NUT_HARD, (0.03, 0.04))],
                        [{"part": "washer", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "washer"},
                         {"part": "nut", "seat": "hex_m24"}], ordered=True, clutter=NCL))
    g["H4"].append(task("hd_bn_var", [], None, None, variants=[
        {"parts": [part("bolt", b, B, BOLT_HARD), part("nut", n, C, NUT_HARD, (0.03, 0.04))],
         "goals": [{"part": "bolt", "seat": BORE[b]}, {"part": "nut", "seat": HEX[n]}],
         "instructions": ["Put the bolt in its matching hole and the nut in its matching hex pocket.",
                          "Seat both parts in the fixture where they fit."]}
        for b, n in (("bolt_m24x70", "nut_m30"), ("bolt_m30x100", "nut_m24"), ("bolt_m16x50", "nut_m36"))]))
    return g


def main() -> int:
    sys.path.insert(0, str(HERE.parents[1] / "reality-check-contestant-pack" / "reality-check-practice" / "engine"))
    (OUT / "packs").mkdir(parents=True, exist_ok=True)
    groups = build()
    ok = True
    for gname, ts in groups.items():
        for t in ts:
            if not t["instructions"]:
                t.pop("instructions")  # variants carry their own phrasings
            (OUT / "packs" / f"{t["task_id"]}.json").write_text(json.dumps(t, indent=1))
    (OUT / "groups.json").write_text(json.dumps({g: [t["task_id"] for t in ts] for g, ts in groups.items()}, indent=1))
    try:  # validate with the engine's own parser
        from rc_engine.tasks import tabletop as tt
        for f in sorted((OUT / "packs").glob("hd_*.json")):
            try:
                tt.TableTask.from_pack(json.loads(f.read_text()), OUT)
                print("ok  ", f.stem)
            except Exception as e:  # noqa: BLE001
                ok = False
                print("FAIL", f.stem, repr(e)[:300])
    except Exception as e:  # noqa: BLE001
        print("engine parser not importable:", repr(e)[:200])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
