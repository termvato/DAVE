"""A WIDER variation profile than public.json, for synthetic data (track B).

The engine accepts one extra profile, "eval" (organisers mount theirs from a task pack). We install ours under
that name in-process only, so `env.reset(seed, options={"profile": "eval"})` draws from it. Ranges stay inside
the engine's own bounds check (fixture <= 6 cm / 35 deg, camera <= 5 cm).
"""
from __future__ import annotations

import expert_lib  # noqa: F401  (puts the engine on sys.path)
from rc_engine.tasks import variation

WIDE = {
    "profile": "eval",
    "light": {"azimuth_deg": 70, "elevation_deg": [45, 85], "intensity": [0.65, 1.35], "kelvin": [3800, 7800],
              "ambient": [0.75, 1.25]},
    "table_tint": 0.12,
    "fixture_shade": 0.12,
    "part_shade": 0.10,
    "camera_jitter": {"pos_m": 0.04, "rot_deg": 4.0},
    "sky_rotation": True,
    "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
    "fixture_pose": {"xy_m": 0.06, "yaw_deg": 30},
    "clutter": {"max": 4, "touching": True},
}


def install() -> variation.Profile:
    prof = variation.Profile.from_json(WIDE)
    variation._EVAL = prof  # noqa: SLF001
    return prof
