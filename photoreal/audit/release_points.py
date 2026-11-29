"""Where the real gripper releases parts on the fixture, in the robot base frame (forward kinematics only).

For nut and bolt episodes, the release frame is the first frame after the last close where the opening rises
past 0.5. The pad midpoint xy there is compared with the fixture seats (fixture_v3.json) at the cell.json
nominal pose and at a corrected pose.
"""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa: E402,F403
from rc_engine import cell  # noqa: E402

spec = json.loads((HERE.parent.parent / "reality-check-contestant-pack/reality-check-practice/engine/rc_engine/assets/fixture/fixture_v3.json").read_text())
seats = {b["id"]: np.array(b["xy"]) / 1000 for b in spec["bores"] + spec["hex_pockets"]}
tops = {b["id"]: (115 if b["kind"] == "bore" else b["floor_z"]) / 1000 for b in spec["bores"] + spec["hex_pockets"]}


def world(xy_local, fx, fy, yaw_deg):
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.array([fx, fy]) + R @ xy_local


s = Sim()
pads = [s.m.geom("gripper/right_pad1").id, s.m.geom("gripper/left_pad1").id]
nom = cell.FIXTURE_NOMINAL
rows = []
for ep in sorted(episodes()):
    task = episodes()[ep]["tasks"][0]
    if "tray" in task:
        continue
    st = states(ep)
    g = st[:, 6]
    closed = np.where(g < 0.5)[0]
    if len(closed) == 0:
        continue
    after = np.where((np.arange(len(g)) > closed[-1]))[0]
    if len(after) == 0:
        continue
    f = int(after[0])
    s.set_state(st[f - 1])
    mid = s.d.geom_xpos[pads].mean(0)
    kind = "bore" if "bolt" in task else "hex"
    cands = {k: world(v, nom["xy"][0], nom["xy"][1], nom["yaw_deg"]) for k, v in seats.items() if k.startswith(kind)}
    k = min(cands, key=lambda k: np.linalg.norm(cands[k] - mid[:2]))
    d = mid[:2] - cands[k]
    rows.append((ep, kind, k, f, mid, d))
    print(f"ep {ep:2d} {k:8s} release f {f:3d} pad mid ({mid[0]*1000:6.1f}, {mid[1]*1000:6.1f}, z {mid[2]*1000:6.1f}) mm"
          f"  minus nominal seat: dx {d[0]*1000:+6.1f} dy {d[1]*1000:+6.1f} mm")
D = np.array([r[5] for r in rows]) * 1000
print("median offset from nominal seat (mm)", np.median(D, 0).round(1), "MAD", np.median(np.abs(D - np.median(D, 0)), 0).round(1), "n", len(D))
(TMP / "release_points.json").write_text(json.dumps([{"ep": r[0], "seat": r[2], "frame": r[3], "pad_mid": r[4].tolist(),
                                                       "minus_nominal_mm": (r[5] * 1000).tolist()} for r in rows], indent=1))
