"""Shared helpers for the real-video clean-up: episode table, frame-exact video decode and encode."""
from __future__ import annotations

from pathlib import Path

FPS = 20


def episodes(root: Path):
    import pandas as pd

    files = sorted((Path(root) / "meta" / "episodes").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_values("episode_index").reset_index(drop=True)
    return df[[c for c in df.columns if not c.startswith("stats/")]]


def _col(cam: str, name: str) -> str:
    return f"videos/observation.images.{cam}/{name}"


def records(root: Path) -> list[dict]:
    """The episode table as a list of dicts (column names keep their slashes)."""
    return episodes(root).to_dict("records")


def file_index(ep: dict, cam: str) -> int:
    return int(ep[_col(cam, "file_index")])


def frame_range(ep: dict, cam: str) -> tuple[int, int]:
    """[first, last+1) frame numbers of this episode inside its video file."""
    f0 = int(round(float(ep[_col(cam, "from_timestamp")]) * FPS))
    return f0, f0 + int(ep["length"])


def video_path(root: Path, cam: str, fi: int) -> Path:
    return Path(root) / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{fi:03d}.mp4"


def decode(path: Path):
    """Yield every frame of an mp4 as an RGB uint8 array, in order."""
    import av

    with av.open(str(path)) as c:
        for frame in c.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def encode(path: Path, frames, fps: int = FPS) -> int:
    """Write RGB frames with the source dataset's settings (h264, yuv420p, g=2, crf 18). Returns the frame count."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.pix_fmt = "yuv420p"
        s.options = {"g": "2", "crf": "18", "preset": "veryfast"}
        for f in frames:
            if n == 0:
                s.height, s.width = f.shape[:2]
            for pkt in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pkt)
            n += 1
        for pkt in s.encode():
            c.mux(pkt)
    return n


# ------------------------------------------------------------------------------------------ table and meta edits
GRIP_OPEN_REAL = 0.8  # the real gripper reads and is commanded 0.8 when open; the simulator uses 1.0
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
POOLS = {
    ("tray", "bolt"): ["Pick up the bolt and place it in the tray.", "Put the bolt in the tray.",
                       "Drop the bolt into the tray.", "Move the bolt to the tray.", "Place the bolt in the tray.",
                       "Pick up the bolt and put it in the tray.", "Set the bolt down in the tray.",
                       "Carry the bolt over to the tray."],
    ("tray", "washer"): ["Pick up the washer and place it in the tray.", "Put the washer in the tray.",
                         "Move the washer to the tray.", "Place the washer in the tray.",
                         "Pick up the washer and put it in the tray.", "Drop the washer into the tray.",
                         "Set the washer down in the tray.", "Carry the washer over to the tray."],
    ("tray", "nut"): ["Pick up the nut and place it in the tray.", "Put the nut in the tray.",
                      "Move the nut to the tray.", "Place the nut in the tray.", "Drop the nut into the tray.",
                      "Set the nut down in the tray."],
    ("pocket", "nut"): ["Seat the nut in the hex pocket that matches its size.",
                        "Put the nut in the hex pocket that matches its size.",
                        "Seat the nut in its matching hex pocket.",
                        "Place the nut in the hex pocket that matches its size.", "Seat the nut in its hex pocket."],
    ("hole", "bolt"): ["Insert the bolt into the hole that matches its size.",
                       "Put the bolt in the hole that matches its size.", "Seat the bolt in its matching hole.",
                       "Insert the bolt into its hole."],
}
SEAT = {0: "tray", 1: "pocket", 2: "hole"}  # the source dataset's task_index
PART = {"bolt": "bolt", "hex_nut": "nut", "washer_or_small_nut": "washer"}
STATS = {"min": lambda x: x.min(0), "max": lambda x: x.max(0), "mean": lambda x: x.mean(0), "std": lambda x: x.std(0),
         "q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def _stat(x, name):
    import numpy as np

    f = STATS[name]
    return np.quantile(x, f, axis=0) if isinstance(f, float) else f(x)


def episode_table(root: Path):
    """One row per episode: source recording, human demo or policy rollout, part, seat, start offset from home."""
    import json

    import numpy as np
    import pandas as pd

    root = Path(root)
    eps = episodes(root)
    sel = json.loads((root / "curation" / "participant_selection.json").read_text())
    ann = pd.read_csv(root / "annotations" / "task_classifications.csv").set_index("path")
    assert len(sel) == len(eps), "selection list and episode table differ in length"
    data = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))]).sort_values("index")
    first = data.groupby("episode_index").first()
    rows = []
    for e, s in zip(eps.to_dict("records"), sel):
        i = int(e["episode_index"])
        q0 = np.asarray(first.loc[i, "observation.state"], dtype=float)
        seat = SEAT[int(first.loc[i, "task_index"])]
        part = PART.get(ann.loc[s["path"], "observed_object"], "bolt")
        if (seat, part) not in POOLS:
            part = {"pocket": "nut", "hole": "bolt"}.get(seat, part)
        dev = float(np.abs(q0[:6] - np.array(HOME_Q)).max())
        rows.append({"episode_index": i, "length": int(e["length"]), "source": s["path"],
                     "kind": "human_demo" if s["kind"] == "json" else "policy_rollout", "seat": seat, "part": part,
                     "start_offset_rad": round(dev, 4), "starts_at_home": dev <= 0.1,
                     "length_matches_source": abs(int(s.get("steps", e["length"])) - int(e["length"])) <= 2})
    return pd.DataFrame(rows)


def edit_tables(src: Path, dst: Path, seed: int = 0) -> dict:
    """Copy data/ and meta/ from src to dst with: gripper rescaled so open = 1.0, instructions in the simulator's
    phrasing, statistics recomputed, and the episode table written to meta/dave_episodes.csv. Videos are not touched."""
    import json
    import shutil

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, dst = Path(src), Path(dst)
    for sub in ("data", "meta"):
        if (dst / sub).exists():
            shutil.rmtree(dst / sub)
        shutil.copytree(src / sub, dst / sub)
    (dst / "meta" / "task_ids.json").unlink(missing_ok=True)  # the source's 3-task map no longer applies
    table = episode_table(src)
    rng = np.random.default_rng(seed)
    table["instruction"] = [POOLS[(r.seat, r.part)][int(rng.integers(len(POOLS[(r.seat, r.part)])))] for r in table.itertuples()]
    tasks = sorted(table.instruction.unique())
    tix = {t: i for i, t in enumerate(tasks)}
    ep_task = dict(zip(table.episode_index, table.instruction.map(tix)))

    def fix(col):  # list<float>[7] column: rescale the gripper entry
        a = np.stack(col.to_numpy(zero_copy_only=False)).astype(np.float32)
        a[:, 6] = np.clip(a[:, 6] / GRIP_OPEN_REAL, 0.0, 1.0)
        return a

    frames = []
    for f in sorted((dst / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        ep = t.column("episode_index").to_numpy()
        for name in ("observation.state", "action"):
            a = fix(t.column(name))
            t = t.set_column(t.schema.get_field_index(name), t.schema.field(name), pa.array(list(a), type=t.schema.field(name).type))
        new_ti = np.array([ep_task[int(x)] for x in ep], dtype=np.int64)
        t = t.set_column(t.schema.get_field_index("task_index"), t.schema.field("task_index"), pa.array(new_ti, type=t.schema.field("task_index").type))
        pq.write_table(t, f)
        frames.append(t.select(["episode_index", "observation.state", "action", "task_index"]).to_pandas())
    data = pd.concat(frames)
    S = np.stack(data["observation.state"].to_numpy()).astype(np.float64)
    A = np.stack(data["action"].to_numpy()).astype(np.float64)
    T = data["task_index"].to_numpy().astype(np.float64)[:, None]
    epi = data["episode_index"].to_numpy()

    pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(dst / "meta" / "tasks.parquet")
    for f in sorted((dst / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        df = t.to_pandas()
        df["tasks"] = [[table.instruction[table.episode_index == i].iloc[0]] for i in df.episode_index]
        for key, X in (("observation.state", S), ("action", A), ("task_index", T)):
            for name in STATS:
                c = f"stats/{key}/{name}"
                if c in df.columns:
                    df[c] = [np.asarray(_stat(X[epi == i], name), dtype=np.asarray(df[c].iloc[0]).dtype) for i in df.episode_index]
        pq.write_table(pa.Table.from_pandas(df, schema=t.schema, preserve_index=False), f)
    sp = dst / "meta" / "stats.json"
    stats = json.loads(sp.read_text())
    for key, X in (("observation.state", S), ("action", A), ("task_index", T)):
        for name in STATS:
            if name in stats.get(key, {}):
                stats[key][name] = np.asarray(_stat(X, name), dtype=float).tolist()
    sp.write_text(json.dumps(stats, indent=4))
    ip = dst / "meta" / "info.json"
    info = json.loads(ip.read_text())
    info["total_tasks"] = len(tasks)
    ip.write_text(json.dumps(info, indent=4))
    table.to_csv(dst / "meta" / "dave_episodes.csv", index=False)
    keep = table[table.starts_at_home].episode_index.tolist()
    (dst / "meta" / "dave_keep_episodes.json").write_text(json.dumps({"starts_at_home": keep, "human_demo": table[table.kind == "human_demo"].episode_index.tolist(), "policy_rollout": table[table.kind == "policy_rollout"].episode_index.tolist()}))
    return {"episodes": len(table), "tasks": len(tasks), "kinds": table.kind.value_counts().to_dict(), "off_home": int((~table.starts_at_home).sum()),
            "length_mismatch": int((~table.length_matches_source).sum()), "seat_part": table.groupby(["seat", "part"]).size().to_dict(),
            "gripper_state_max": float(S[:, 6].max()), "gripper_action_max": float(A[:, 6].max())}
