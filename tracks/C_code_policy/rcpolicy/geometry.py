"""Fixture seats and kit part dimensions, in the robot BASE frame (table top z = TABLE_Z).

Vendored from the contestant pack (fixture_v3.json, rc_engine/tasks/fixture.py and the fastener kit).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .robot import TABLE_Z

MM = 0.001
SPEC = json.loads((Path(__file__).resolve().parent / "fixture_v3.json").read_text())
NOMINAL = (0.594, 0.009, math.radians(-90.0))  # cell.json fixture.nominal (x, y, yaw) base frame

# part_id -> dims (metres). Bolt: af (head), d (shank), L (under head), hh (head height).
KIT = {
    "bolt_m16x50": dict(shape="bolt", af=0.024, d=0.016, L=0.050, hh=0.010),
    "bolt_m24x70": dict(shape="bolt", af=0.036, d=0.024, L=0.070, hh=0.015),
    "bolt_m30x100": dict(shape="bolt", af=0.046, d=0.030, L=0.100, hh=0.0187),
    "nut_m24": dict(shape="nut", af=0.036, th=0.0215, hole=0.024),
    "nut_m30": dict(shape="nut", af=0.046, th=0.0256, hole=0.030),
    "nut_m36": dict(shape="nut", af=0.055, th=0.031, hole=0.036),
    "washer_m33": dict(shape="washer", od=0.060, th=0.005, hole=0.034),
    "nut_m12": dict(shape="nut", af=0.018, th=0.0108, hole=0.012),
    "nut_m16": dict(shape="nut", af=0.024, th=0.0148, hole=0.016),
    "nut_m20": dict(shape="nut", af=0.030, th=0.018, hole=0.020),
    "washer_m12": dict(shape="washer", od=0.024, th=0.0025, hole=0.013),
    "washer_m16": dict(shape="washer", od=0.030, th=0.003, hole=0.017),
    "washer_m20": dict(shape="washer", od=0.037, th=0.003, hole=0.021),
}
TARGET_PARTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33")
SEAT_PART = {"bore_m16": "bolt_m16x50", "bore_m24": "bolt_m24x70", "bore_m30": "bolt_m30x100",
             "hex_m24": "nut_m24", "hex_m30": "nut_m30", "hex_m36": "nut_m36"}
PART_SEAT = {v: k for k, v in SEAT_PART.items()}


def bolt_total(pid: str) -> float:
    k = KIT[pid]
    return k["L"] + k["hh"]


@dataclass
class Seat:
    seat_id: str
    kind: str  # tray | hole_vertical | hex_pocket
    xy: np.ndarray
    top_z: float
    floor_z: float
    yaw: float  # fixture yaw
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    half: tuple = (0.0, 0.0)

    def local(self, p) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(p[0]) - self.xy[0], float(p[1]) - self.xy[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy])

    def world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.xy[0] + c * local[0] - s * local[1], self.xy[1] + s * local[0] + c * local[1]])


def to_world(pose, local_xy) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * local_xy[0] - s * local_xy[1], y + s * local_xy[0] + c * local_xy[1]])


def to_local(pose, p) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = float(p[0]) - x, float(p[1]) - y
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def seats(pose) -> dict[str, Seat]:
    """Seats in the base frame for fixture pose (x, y, yaw), base frame."""
    oz = TABLE_Z
    top = oz + SPEC["block"]["top_z"] * MM
    yaw = pose[2]
    tray = SPEC["tray"]
    out = {}
    centre = to_world(pose, (0.5 * sum(tray["inner_x"]) * MM, 0.5 * sum(tray["inner_y"]) * MM))
    half = (0.5 * (tray["inner_x"][1] - tray["inner_x"][0]) * MM, 0.5 * (tray["inner_y"][1] - tray["inner_y"][0]) * MM)
    out["tray"] = Seat("tray", "tray", centre, oz + tray["wall_top_z"] * MM, oz + tray["floor_z"] * MM, yaw, half=half)
    for b in SPEC["bores"]:
        out[b["id"]] = Seat(b["id"], "hole_vertical", to_world(pose, np.array(b["xy"]) * MM), top,
                            oz + b["floor_z"] * MM, yaw, diameter=b["diameter"] * MM, chamfer=b["mouth_chamfer"] * MM)
    for p in SPEC["hex_pockets"]:
        out[p["id"]] = Seat(p["id"], "hex_pocket", to_world(pose, np.array(p["xy"]) * MM), top,
                            oz + p["floor_z"] * MM, yaw, across_flats=p["across_flats"] * MM,
                            chamfer=p["mouth_chamfer"] * MM, flat_normal_yaw=math.pi / 2 + yaw)
    return out


def head_sink(pid: str, seat: Seat) -> float:
    corner = KIT[pid]["af"] / math.sqrt(3.0)
    return float(np.clip(seat.diameter / 2 + seat.chamfer - corner, 0.0, seat.chamfer))


@dataclass
class PartState:
    name: str
    part_id: str
    pos: np.ndarray  # body centre, base frame
    rot: np.ndarray  # body rotation (bolt: +x towards head; nut/washer: +z axis)
    conf: float = 1.0
    extra: dict = field(default_factory=dict)

    @property
    def shape(self) -> str:
        return KIT[self.part_id]["shape"]


@dataclass
class World:
    fixture: tuple  # (x, y, yaw) base frame
    parts: dict  # name -> PartState
    goals: list  # [(part_name, seat_id)]
