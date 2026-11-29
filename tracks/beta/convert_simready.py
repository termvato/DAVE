"""Convert every ProjectSim SimReady Hardware part (51 sizes) into the engine's kit format (track beta).

Writes an engine part manifest (the same format as rc_engine/assets/fasteners/manifest.json, loadable with
tabletop._load_kit) plus one decimated visual OBJ per size and a convex-hull OBJ per nut. Geometry is shared by the 4
materials; `mass_kg` keeps each material's mass from the dataset's sidecars, `materials` their looks.

Frames match the kit: a bolt lies along body +X, head at +X, centred on its overall length, head flats facing +-Z;
a nut / washer is centred with its axis on Z, nut flats facing +-X. Mass properties come from the full-resolution
mesh (as the kit's do); colliders are the kit's primitives from the sidecar dimensions.

  .venv-usd/bin/python tracks/beta/convert_simready.py              # all 51 sizes -> data/beta_parts/
  .venv-usd/bin/python tracks/beta/convert_simready.py --check-kit  # convert the 13 kit sizes, compare with the kit

Needs the USD tool venv (.venv-usd: usd-core, trimesh, fast-simplification, scipy). The dataset is data, never run.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "simready-hardware"
OUT = ROOT / "data" / "beta_parts"
KIT_DIR = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine" / "assets" / "fasteners"
MATERIALS = ("nylon", "stainless_steel", "brass", "aluminum")
# The engine's kit ids for the sizes it already ships (those stay the kit's; we prefix ours "ps_").
KIT_STEMS = {"bolt_iso4017_m16x2_l50": "bolt_m16x50", "bolt_iso4017_m24x3_l70": "bolt_m24x70",
             "bolt_iso4017_m30x3p5_l100": "bolt_m30x100", "nut_iso4032_m12x1p75": "nut_m12",
             "nut_iso4032_m16x2": "nut_m16", "nut_iso4032_m20x2p5": "nut_m20", "nut_iso4032_m24x3": "nut_m24",
             "nut_iso4032_m30x3p5": "nut_m30", "nut_iso4032_m36x4": "nut_m36", "washer_iso7089_m12": "washer_m12",
             "washer_iso7089_m16": "washer_m16", "washer_iso7089_m20": "washer_m20", "washer_din125a_m33": "washer_m33"}
STANDARD = {"ISO4017": "ISO 4017", "ISO4032": "ISO 4032", "ISO7089": "ISO 7089", "DIN125A": "DIN 125-A"}


def stems() -> list[str]:
    return sorted(p.stem for p in (SRC / "masters").glob("*.usda"))


def part_id(stem: str) -> str:
    kind, _std, size, *rest = stem.split("_")
    size = size.split("x")[0]  # m24x3 -> m24
    if kind == "bolt":
        return f"ps_bolt_{size}x{rest[0][1:]}"  # l70 -> m24x70
    return f"ps_{kind}_{size}"


def read_mesh(usd: Path) -> tuple[np.ndarray, np.ndarray]:
    stage = Usd.Stage.Open(str(usd))
    prim = stage.GetPrimAtPath("/part/visual")
    mesh = UsdGeom.Mesh(prim)
    xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    pts = pts @ xf[:3, :3] + xf[3, :3]  # USD row-vector convention
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    tris, k = [], 0
    for c in counts:  # fan-triangulate
        f = idx[k:k + c]
        tris.extend((f[0], f[i], f[i + 1]) for i in range(1, c - 1))
        k += c
    return pts, np.array(tris, dtype=np.int64)


def best_roll(pts2: np.ndarray, flats: float) -> float:
    """Angle (rad) to rotate 2D points about the origin so the hex flats face +-first axis (min extent there)."""
    angs = np.radians(np.arange(0.0, 60.0, 0.1))
    ext = [np.abs(pts2 @ np.array([math.cos(a), math.sin(a)])).max() for a in angs]
    a = float(angs[int(np.argmin(ext))])
    assert abs(min(ext) - flats / 2) < 5e-4, (min(ext), flats / 2)
    return -a


def to_engine_frame(kind: str, pts: np.ndarray, dims: dict) -> np.ndarray:
    if kind == "bolt":
        p = pts[:, [2, 0, 1]].copy()  # src z (head up) -> body +x; cyclic, so still right-handed
        p[:, 0] -= 0.5 * (p[:, 0].min() + p[:, 0].max())
        head = p[p[:, 0] > p[:, 0].max() - 0.5 * dims["head_height"]]
        a = best_roll(head[:, [2, 1]], dims["across_flats"])  # flats facing +-z
        c, s = math.cos(a), math.sin(a)
        z, y = p[:, 2].copy(), p[:, 1].copy()
        p[:, 2], p[:, 1] = c * z - s * y, s * z + c * y
        return p
    p = pts.copy()
    p[:, 2] -= 0.5 * (p[:, 2].min() + p[:, 2].max())
    if kind == "nut":
        a = best_roll(p[:, :2], dims["across_flats"])  # flats facing +-x
        c, s = math.cos(a), math.sin(a)
        x, y = p[:, 0].copy(), p[:, 1].copy()
        p[:, 0], p[:, 1] = c * x - s * y, s * x + c * y
    return p


def dims_of(side: dict) -> tuple[str, dict]:
    sp = side["part"]
    kind = sp["kind"]
    mm = 1e-3
    if kind == "bolt":
        return kind, dict(diameter=sp["diameter_mm"] * mm, length=sp["length_mm"] * mm,
                          head_height=(sp["height_mm"] - sp["length_mm"]) * mm, across_flats=sp["flats_mm"] * mm)
    if kind == "nut":
        return kind, dict(across_flats=sp["flats_mm"] * mm, thickness=sp["height_mm"] * mm, hole=sp["diameter_mm"] * mm)
    return kind, dict(inner_diameter=sp["bore_mm"] * mm, outer_diameter=sp["outside_mm"] * mm,
                      thickness=sp["height_mm"] * mm)


def colliders(kind: str, d: dict) -> list[dict]:
    if kind == "bolt":
        L, k = d["length"], d["head_height"]
        return [{"shape": "cylinder", "name": "head", "radius": 0.5 * d["across_flats"], "half_height": 0.5 * k,
                 "pos": [0.5 * L, 0, 0], "axis": [1, 0, 0]},
                {"shape": "cylinder", "name": "shank", "radius": 0.5 * d["diameter"], "half_height": 0.5 * L,
                 "pos": [-0.5 * k, 0, 0], "axis": [1, 0, 0]}]
    r = 0.5 * (d["across_flats"] if kind == "nut" else d["outer_diameter"])
    return [{"shape": "cylinder", "name": "body", "radius": r, "half_height": 0.5 * d["thickness"], "pos": [0, 0, 0],
             "axis": [0, 0, 1]}]


def target_tris(kind: str, d: dict) -> int:
    if kind == "bolt":
        return 6000
    if kind == "nut":
        return 2500 if d["across_flats"] < 0.03 else 4000
    return 1100


def convert(stem: str, out: Path) -> dict:
    sides = {m: json.loads((SRC / "packages" / f"{stem}_{m}" / "simready_usd" / f"{stem}_{m}.json").read_text())
             for m in MATERIALS}
    kind, d = dims_of(sides["nylon"])
    pts, tris = read_mesh(SRC / "packages" / f"{stem}_nylon" / "simready_usd" / f"{stem}_nylon.usd")
    p = to_engine_frame(kind, pts, d)
    full = trimesh.Trimesh(p, tris, process=True)
    if not full.is_volume:
        trimesh.repair.fix_normals(full)
    vol = float(full.volume)
    com = full.center_mass
    I = full.moment_inertia / full.density  # about com, per unit density
    pid = part_id(stem)
    n = target_tris(kind, d)
    if len(full.faces) > n:
        v2, f2 = fast_simplification.simplify(full.vertices.astype(np.float32), full.faces.astype(np.int32),
                                              target_count=n)
        vis = trimesh.Trimesh(v2, f2, process=True)
    else:
        vis = full
    vis.export(out / f"{pid}.obj")
    entry = {"file": f"{pid}.obj", "kind": kind, **d,
             "size": sides["nylon"]["part"]["key"].strip("()"), "standard": STANDARD[sides["nylon"]["part"]["standard"]],
             "source": stem, "triangles": int(len(vis.faces)), "source_triangles": int(len(full.faces)),
             "volume_m3": vol, "com": [float(c) for c in com],
             "inertia_per_density": [float(I[0, 0]), float(I[1, 1]), float(I[2, 2]), float(I[0, 1]), float(I[0, 2]),
                                     float(I[1, 2])],
             "mass_kg": {m: round(float(sides[m]["mass_kg"]), 6) for m in MATERIALS},
             "bounds_error_mm": round(float(np.abs(vis.bounds - full.bounds).max() * 1e3), 3),
             "colliders": colliders(kind, d)}
    if kind == "nut":
        hull = full.convex_hull
        hull.export(out / f"{pid}_hull.obj")
        entry.update(collision_mesh=f"{pid}_hull.obj", hull_vertices=int(len(hull.vertices)))
    return entry


def materials_block() -> dict:
    return json.loads((KIT_DIR / "manifest.json").read_text())["materials"]


def check_kit(out: Path) -> int:
    kit = {Path(e["file"]).stem: e for e in json.loads((KIT_DIR / "manifest.json").read_text())["parts"]}
    bad = 0
    for stem, kid in KIT_STEMS.items():
        e, k = convert(stem, out), kit[kid]
        ours = trimesh.load(out / e["file"], force="mesh").bounds
        theirs = trimesh.load(KIT_DIR / k["file"], force="mesh").bounds
        db = float(np.abs(ours - theirs).max() * 1e3)
        dv = abs(e["volume_m3"] / k["volume_m3"] - 1)
        dc = float(np.abs(np.array(e["com"]) - np.array(k["com"])).max() * 1e3)
        Ik, Ie = np.array(k["inertia_per_density"]), np.array(e["inertia_per_density"])
        dI = float(np.abs(Ie - Ik).max() / np.abs(Ik[:3]).max())
        dcol = max(abs(a[f] - b[f]) for a, b in zip(e["colliders"], k["colliders"]) for f in ("radius", "half_height"))
        dpos = max(abs(x - y) for a, b in zip(e["colliders"], k["colliders"]) for x, y in zip(a["pos"], b["pos"]))
        ok = db < 1.0 and dv < 2e-3 and dc < 0.05 and dI < 2e-3  # visual decimation moves bounds < 1 mm and dcol < 1e-6 and dpos < 1e-6
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {kid:14s} bounds {db:.3f} mm  volume {dv:.1e}  com {dc:.3f} mm  "
              f"inertia {dI:.1e}  colliders {dcol:.1e}/{dpos:.1e}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check-kit", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.check_kit:
        (a.out / "_kitcheck").mkdir(exist_ok=True)
        return 1 if check_kit(a.out / "_kitcheck") else 0
    parts = []
    for stem in stems():
        if stem in KIT_STEMS:
            continue  # the kit already has it under its own id
        e = convert(stem, a.out)
        parts.append(e)
        print(f"{e['file']:24s} {e['kind']:6s} {e['size']:4s} tris {e['source_triangles']:6d} -> {e['triangles']:5d}")
    rev = (SRC / ".cache").exists() and "827f45cdffe63ae699351fdba58c50de73e4d40a"
    doc = {"units": "metres",
           "source": {"dataset": "https://huggingface.co/datasets/projectsim/simready-hardware",
                      "revision": rev or "827f45cdffe63ae699351fdba58c50de73e4d40a", "license": "CC-BY-4.0",
                      "converter": "tracks/beta/convert_simready.py"},
           "note": "Track beta: every SimReady size the kit does not ship, same format as the kit manifest.",
           "materials": materials_block(), "parts": parts}
    (a.out / "manifest.json").write_text(json.dumps(doc, indent=1))
    print(f"{len(parts)} parts -> {a.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
