"""Event asset pack helpers (projectsim/simready-hardware): catalog lookup, part geometry, Isaac Lab spawn configs.

Pure python except `spawn_cfg` (needs isaaclab, call it after AppLauncher). The pack's files are data, not code.
Frame facts [measured from the USDs, 28 Nov]: Z up, metres, root prim /part is the rigid body.
- nut, washer: origin at the centre of the bottom face, axis +z.
- bolt: origin on the axis at the head underside; head occupies z in [0, head_h], shank z in [-length, 0].
PhysX variant set on /part is "Disabled" by default; "Enabled" only adds physxCollision contactOffset 0.064-0.08 mm
and restOffset 0 on each collider. Collision shapes exist either way (nut/washer: 36 convex sectors; bolt: convex head,
USD Cylinder shank, convex tip, thin end-face cylinder).
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.environ.get("SIMREADY_PACK", os.path.normpath(os.path.join(HERE, "..", "data", "simready-hardware")))
MATERIALS = ("nylon", "aluminum", "brass", "stainless_steel")

_CAT = None


def catalog():
    global _CAT
    if _CAT is None:
        _CAT = json.load(open(os.path.join(PACK, "catalog.json")))
    return _CAT


def find(kind: str, size: str, material: str, standard: str | None = None) -> dict:
    """kind bolt|nut|washer, size like 'M20', material in MATERIALS. Returns a dict with usd path and geometry."""
    hits = [a for a in catalog() if a["part"] == kind and a["nominal_size"].strip("()") == size and
            a["material"] == material and (standard is None or a["standard"] == standard)]
    if not hits:
        raise KeyError(f"no {kind} {size} {material} {standard or ''} in the pack")
    a = hits[0]
    usd = os.path.join(PACK, a["usd"])
    side = json.load(open(usd.replace(".usd", ".json")))
    p = side["part"]
    g = dict(id=a["id"], kind=kind, size=size, material=material, standard=a["standard"], usd=usd,
             mass=side["mass_kg"], mu_s=side["static_friction"], mu_d=side["sliding_friction"],
             restitution=side["restitution"], com_z=side["center_of_mass_m"][2])
    if kind == "nut":
        g.update(flats=p["flats_mm"] / 1000, corners=p["flats_mm"] / 1000 * 2 / math.sqrt(3), height=p["height_mm"] / 1000,
                 bore=(side.get("collision_bore_mm") or p["diameter_mm"]) / 1000, sym=math.pi / 3)
    elif kind == "bolt":
        g.update(flats=p["flats_mm"] / 1000, corners=p["flats_mm"] / 1000 * 2 / math.sqrt(3),
                 head_h=(p["height_mm"] - p["length_mm"]) / 1000, length=p["length_mm"] / 1000,
                 shank_d=p["diameter_mm"] / 1000, height=p["height_mm"] / 1000, sym=math.pi / 3)
    else:
        g.update(od=p["outside_mm"] / 1000, id_=p["bore_mm"] / 1000, height=p["height_mm"] / 1000, sym=None)
    return g


def spawn_cfg(parts: list[dict], physx_variant=True, contact_offset=None, rigid_props=None, random_choice=False):
    """Isaac Lab spawner: one USD per env, in order (env i gets parts[i % len(parts)]). Needs replicate_physics=False.

    contact_offset None keeps the pack's PhysX-variant values (0.064-0.08 mm)."""
    import isaaclab.sim as sim_utils

    kw = dict(usd_path=[p["usd"] for p in parts], random_choice=random_choice,
              variants={"PhysX": "Enabled"} if physx_variant else None, rigid_props=rigid_props)
    if contact_offset is not None:
        kw["collision_props"] = sim_utils.CollisionPropertiesCfg(contact_offset=contact_offset, rest_offset=0.0)
    return sim_utils.MultiUsdFileCfg(**kw)
