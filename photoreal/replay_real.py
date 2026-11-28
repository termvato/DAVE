"""Real-episode replay for sim-vs-real comparison.

Reads joint states of chosen frames from the organisers' real-arm dataset (LeRobot v3), poses the MuJoCo
robot with them (forward kinematics only), and writes the body poses in the renderer's states format plus
the matching real camera frames:

    uv run python replay_real.py <dataset dir> web/assets/scene/states_real.json web/out/real \
        --frames 0:40,0:120,10:60,30:100

Each --frames item is episode:frame. Output frame k of states_real.json matches real_<k>_<camera>.png.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from export_scene import ARM_JOINTS, GRIPPER_JOINT, ROOM, builtin_catalog, PUBLIC_IDS

CAMERAS = ("left", "right", "wrist")


def gripper_linkage(m: mujoco.MjModel, d0: mujoco.MjData) -> tuple[list[int], np.ndarray]:
    """2F-140 joint table: kinematics moves only the driver joint; the couplers, spring links and followers
    follow it through equality constraints. Settle them with physics over the command range (arm held)."""
    d = mujoco.MjData(m)
    adr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.joint(j).name.startswith("gripper/")]
    ga = m.actuator("gripper/fingers_actuator").id
    rows = []
    for c in np.linspace(*m.actuator_ctrlrange[ga], 26):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = d0.qpos
        d.qpos[adr] = 0
        for a in range(m.nu):
            if a != ga and m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
        d.ctrl[ga] = c
        for _ in range(600):
            mujoco.mj_step(m, d)
        rows.append(d.qpos[adr].copy())
    return adr, np.array(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("states", type=Path)
    ap.add_argument("frames_out", type=Path)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--wrist3-offset", type=float, default=0.0, help="degrees added to wrist_3 (calibration sweep)")
    ap.add_argument("--no-images", action="store_true")
    a = ap.parse_args()
    picks = [tuple(int(x) for x in item.split(":")) for item in a.frames.split(",")]

    episodes = pq.read_table(a.dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    episodes = {e["episode_index"]: e for e in episodes}
    tables = {}

    env = builtin_catalog().make(PUBLIC_IDS[0])
    env.reset(0, {"room": ROOM})
    m, d = env.model, env.data
    qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
    gadr = int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id])
    grip_adr, grip_rows = gripper_linkage(m, d)
    grip_rows = grip_rows[np.argsort(grip_rows[:, grip_adr.index(gadr)])]
    moving = json.loads((a.states.parent / "scene.json").read_text())["moving"]  # same bodies as the export

    a.frames_out.mkdir(parents=True, exist_ok=True)
    frames, info = [], []
    for k, (ep, f) in enumerate(picks):
        e = episodes[ep]
        fi = e["data/file_index"]
        if fi not in tables:
            tables[fi] = pq.read_table(a.dataset / f"data/chunk-000/file-{fi:03d}.parquet",
                                       columns=["observation.state", "episode_index", "frame_index"]).to_pandas()
        t = tables[fi]
        row = t[(t.episode_index == ep) & (t.frame_index == f)]
        if len(row) != 1:
            raise ValueError(f"episode {ep} frame {f}: {len(row)} rows")
        state = np.asarray(row["observation.state"].iloc[0], float)
        d.qpos[qadr] = state[:6] + np.radians([0, 0, 0, 0, 0, a.wrist3_offset])
        # gripper_opening: 0 closed, 1 open (RULES.md); the joint range runs open -> closed.
        q = env.grip_closed_q + (env.grip_open_q - env.grip_closed_q) * state[6]
        drv = grip_rows[:, grip_adr.index(gadr)]
        d.qpos[grip_adr] = [np.interp(q, drv, grip_rows[:, k]) for k in range(len(grip_adr))]
        mujoco.mj_kinematics(m, d)
        frames.append([round(v, 6) for b in moving for v in (*d.xpos[b], *d.xquat[b])])
        for cam in () if a.no_images else CAMERAS:
            key = f"videos/observation.images.{cam}"
            video = a.dataset / f"{key}/chunk-{e[key + '/chunk_index']:03d}/file-{e[key + '/file_index']:03d}.mp4"
            ts = e[key + "/from_timestamp"] + f / 20.0
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.4f}", "-i", str(video), "-frames:v", "1",
                            str(a.frames_out / f"real_{k}_{cam}.png")], check=True)
        info.append({"episode": ep, "frame": f, "state": state.tolist(), "task": e["tasks"][0]})
    a.states.write_text(json.dumps({"bodies": moving, "frames": frames, "source": info}))
    print(f"{len(frames)} real frames -> {a.states}, images -> {a.frames_out}")


if __name__ == "__main__":
    main()
