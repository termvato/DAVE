"""Blind-spot sweep (track D): one task per combination axis we have NEVER scored on (spawn side / distance, yaw,
forced start poses, standing-in-tray, washer stacks on other bolts, cross-fit seats, 3-4 part goals, ordered with
the tray, decoys kept out of the tray, spatial references, heavy clutter, mixed-kind variants). Built only from the
engine's task format and limits (tabletop.py), never from hidden-task information. The question per task: does
EVERY build fail it? Writes tracks/D_eval/packs_sweep/packs/*.json + groups.json (groups only for the file format).

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/gen_sweep.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "packs_sweep"
WCL = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
NCL = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}]
BORE = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}
HEX = {"nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
BORES, HEXES = list(BORE.values()), list(HEX.values())


def P(pid, kit, xy, pose=None, jit=(0.03, 0.02), yawj=30):
    s = {"xy": list(xy), "jitter": list(jit), "yaw_deg": 0, "yaw_jitter_deg": yawj}
    if pose:
        s["pose"] = pose
    return {"id": pid, "part": kit, "spawn": s}


def T(tid, group, instr, parts, goals, decoys=None, ordered=False, clutter=None, variants=None):
    t = {"task_id": tid, "kind": "tabletop", "visibility": "public", "clutter": WCL if clutter is None else clutter,
         "ordered": ordered, "description": f"track D blind-spot sweep {tid}", "_group": group}
    if instr:
        t["instructions"] = instr
    if variants:
        t["variants"] = variants
    else:
        t["parts"], t["goals"] = parts, goals
        if decoys:
            t["decoys"] = decoys
    return t


LY = {"lying": 1}


def tasks() -> list[dict]:
    t = []
    hole = lambda kit: [{"part": "p", "seat": BORE[kit]}]  # noqa: E731
    # spawn side / distance (all earlier tasks spawn at y < 0, x 0.62-0.91)
    for tid, xy in (("s_loc_ypos_near", [0.45, 0.28]), ("s_loc_ypos_far", [0.95, 0.25]), ("s_loc_near", [0.48, -0.30]),
                    ("s_loc_far", [0.95, -0.22])):
        t.append(T(tid, "H1", ["Insert the bolt into its matching hole.", "Put the bolt in the hole that fits it."],
                   [P("p", "bolt_m24x70", xy, LY)], hole("bolt_m24x70")))
    t.append(T("s_nut_ypos", "H2", ["Seat the nut in its hex pocket."], [P("p", "nut_m30", [0.92, 0.30], LY)],
               [{"part": "p", "seat": "hex_m30"}]))
    t.append(T("s_wash_ypos_tray", "H3", ["Put the washer in the tray."], [P("p", "washer_m33", [0.45, 0.30])],
               [{"part": "p", "seat": "tray"}], clutter=NCL))
    # yaw: any direction (the public bolt_to_tray uses 180 deg)
    t.append(T("s_yaw180_b16", "H1", ["Put the bolt in its matching hole."],
               [P("p", "bolt_m16x50", [0.72, -0.22], LY, (0.04, 0.04), 180)], hole("bolt_m16x50")))
    t.append(T("s_yaw180_b30", "H1", ["Put the bolt in its matching hole."],
               [P("p", "bolt_m30x100", [0.72, -0.22], LY, (0.04, 0.04), 180)], hole("bolt_m30x100")))
    # forced start poses
    t.append(T("s_b16_standing", "H1", ["Insert the bolt into its hole."], [P("p", "bolt_m16x50", [0.72, -0.22],
               {"standing": 1})], hole("bolt_m16x50")))
    t.append(T("s_b24_leaning", "H1", ["Insert the bolt into its hole."], [P("p", "bolt_m24x70", [0.72, -0.22],
               {"leaning": 1})], hole("bolt_m24x70")))
    t.append(T("s_b30_leaning", "H1", ["Insert the bolt into its hole."], [P("p", "bolt_m30x100", [0.72, -0.22],
               {"leaning": 1})], hole("bolt_m30x100")))
    t.append(T("s_n36_on_edge", "H2", ["Seat the nut flat in its hex pocket."], [P("p", "nut_m36", [0.85, -0.10],
               {"on_edge": 1})], [{"part": "p", "seat": "hex_m36"}]))
    t.append(T("s_n24_edge_tray", "H3", ["Put the nut in the tray."], [P("p", "nut_m24", [0.80, -0.20],
               {"on_edge": 1})], [{"part": "p", "seat": "tray"}]))
    # standing in the tray, other sizes; plain tray for other parts
    for kit in ("bolt_m16x50", "bolt_m30x100"):
        t.append(T(f"s_stand_tray_{kit[5:8]}", "H3", ["Stand the bolt on its head in the tray.",
                                                     "Put the bolt upright in the tray, head down."],
                   [P("p", kit, [0.72, -0.22], LY)], [{"part": "p", "seat": "tray", "pose": "standing"}]))
    t.append(T("s_n36_tray", "H3", ["Put the nut in the tray."], [P("p", "nut_m36", [0.80, -0.20], LY)],
               [{"part": "p", "seat": "tray"}]))
    # washer stacks on other bolts / through other holes
    for kit in ("bolt_m24x70", "bolt_m16x50"):
        t.append(T(f"s_w33_on_{kit[5:8]}", "H3", ["Put the washer on the standing bolt."],
                   [P("b", kit, [0.70, -0.30], {"standing": 1}), P("p", "washer_m33", [0.86, -0.10])],
                   [{"part": "p", "on": "b"}], clutter=NCL))
        t.append(T(f"s_{kit[5:8]}_thru_w33", "H4", ["Lay the washer over the bolt's hole, then insert the bolt through it."],
                   [P("b", kit, [0.70, -0.34], LY), P("w", "washer_m33", [0.86, -0.10])],
                   [{"part": "w", "seat": BORE[kit]}, {"part": "b", "seat": BORE[kit], "on": "w"}],
                   ordered=True, clutter=NCL))
    # cross-fit seats (named seat, not the matching one)
    t.append(T("s_b16_in_bore24", "H1", ["Insert the bolt into the middle hole."], [P("p", "bolt_m16x50", [0.72, -0.22], LY)],
               [{"part": "p", "seat": "bore_m24"}]))
    t.append(T("s_b16_in_bore30", "H1", ["Insert the bolt into the largest hole."], [P("p", "bolt_m16x50", [0.72, -0.22], LY)],
               [{"part": "p", "seat": "bore_m30"}]))
    # 3-4 part goals
    t.append(T("s_three_bolts", "H4", ["Insert every bolt into its matching hole."],
               [P("a", "bolt_m16x50", [0.70, -0.12], LY), P("b", "bolt_m24x70", [0.62, -0.38], LY),
                P("c", "bolt_m30x100", [0.88, -0.30], LY)],
               [{"part": "a", "seat": "bore_m16"}, {"part": "b", "seat": "bore_m24"}, {"part": "c", "seat": "bore_m30"}]))
    t.append(T("s_three_nuts", "H4", ["Seat all three nuts in their hex pockets."],
               [P("a", "nut_m24", [0.70, -0.15], LY), P("b", "nut_m30", [0.70, -0.33], LY),
                P("c", "nut_m36", [0.88, -0.12], LY)],
               [{"part": "a", "seat": "hex_m24"}, {"part": "b", "seat": "hex_m30"}, {"part": "c", "seat": "hex_m36"}]))
    t.append(T("s_all_tray4", "H3", ["Put all the parts in the tray.", "Clear everything into the tray."],
               [P("a", "bolt_m16x50", [0.70, -0.12], LY), P("b", "nut_m30", [0.62, -0.38], LY),
                P("c", "nut_m24", [0.88, -0.12], LY), P("d", "bolt_m24x70", [0.88, -0.34], LY)],
               [{"part": k, "seat": "tray"} for k in "abcd"], clutter=[]))
    # mixed seats incl. the tray, ordered
    t.append(T("s_nut_then_bolt_tray", "H4", ["First seat the nut in its pocket, then put the bolt in the tray."],
               [P("b", "bolt_m24x70", [0.70, -0.34], LY), P("n", "nut_m30", [0.87, -0.07], LY)],
               [{"part": "n", "seat": "hex_m30"}, {"part": "b", "seat": "tray"}], ordered=True))
    # decoy that must stay out of the tray too
    t.append(T("s_decoy_tray", "H1", ["Insert the bolt into its hole and leave the nut where it is."],
               [P("p", "bolt_m24x70", [0.70, -0.34], LY), P("d", "nut_m30", [0.87, -0.07], LY)], hole("bolt_m24x70"),
               decoys=[{"part": "d", "not_in": HEXES + ["tray"]}]))
    # spatial reference between two identical bolts (no size cue)
    t.append(T("s_spatial_near", "H1", ["Insert the bolt closest to the fixture into its hole.",
                                         "Only the bolt nearer the fixture goes into its hole."],
               [P("p", "bolt_m24x70", [0.70, -0.15], LY, (0.03, 0.012)), P("d", "bolt_m24x70", [0.66, -0.40], LY, (0.02, 0.012))],
               hole("bolt_m24x70"), decoys=[{"part": "d", "not_in": BORES}]))
    # heavy clutter
    t.append(T("s_heavy_clutter", "H2", ["Seat the nut in its hex pocket."], [P("p", "nut_m30", [0.80, -0.20], LY)],
               [{"part": "p", "seat": "hex_m30"}], clutter=WCL + NCL[:1]))
    # mixed-kind variants (like the public bolt_to_tray)
    t.append(T("s_var_kinds", "H4", None, None, None, variants=[
        {"parts": [P("p", "bolt_m30x100", [0.72, -0.22], LY)], "goals": hole("bolt_m30x100"),
         "instructions": ["Put the part in its seat on the fixture."]},
        {"parts": [P("p", "nut_m24", [0.80, -0.20], LY)], "goals": [{"part": "p", "seat": "hex_m24"}],
         "instructions": ["Put the part in its seat on the fixture."]},
        {"parts": [P("p", "washer_m33", [0.80, -0.20])], "goals": [{"part": "p", "seat": "bore_m30"}],
         "instructions": ["Put the part in its seat on the fixture."]}]))
    return t


def main() -> int:
    sys.path.insert(0, str(HERE.parents[1] / "reality-check-contestant-pack" / "reality-check-practice" / "engine"))
    from rc_engine.tasks import tabletop as tt
    (OUT / "packs").mkdir(parents=True, exist_ok=True)
    for f in (OUT / "packs").glob("*.json"):
        f.unlink()
    groups: dict[str, list[str]] = {"H1": [], "H2": [], "H3": [], "H4": []}
    for t in tasks():
        g = t.pop("_group")
        try:
            tt.TableTask.from_pack(json.loads(json.dumps(t)), OUT / "packs")
        except Exception as e:  # noqa: BLE001
            print("DROP", t["task_id"], repr(e)[:200])
            continue
        (OUT / "packs" / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1))
        groups[g].append(t["task_id"])
        print("ok  ", t["task_id"])
    (OUT / "groups.json").write_text(json.dumps(groups, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
