"""First look at a LeRobot dataset the moment we get it (Reality Check hackathon). CPU only, read-only.

Usage:
  python data_check.py <local_root> [--repo-id X] [--decode 3] [--json out.json]
  (download first: python -c "from huggingface_hub import snapshot_download as s; s('<repo>', repo_type='dataset',
   local_dir='data/<name>')"; a hub id without a version tag fails in LeRobot, a local root does not)

Prints one line per check (PASS / WARN / FAIL / INFO), see data_checklist.md for what each means and what to do.
Checks: files and format version, fps and timestamps, cameras (keys, resolution, codec, decodable first/last frame),
state/action names and ranges, action type guess (absolute joint target vs delta vs velocity, by comparing with the
state), gripper range, episode lengths, leading/trailing idle frames, NaNs, success / reward / done columns, task
strings (count, token length vs SmolVLA's 48), goal-image availability, stats sanity.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

OUT = []


def rep(level, check, msg):
    OUT.append({"level": level, "check": check, "msg": msg})
    print(f"[{level:4}] {check}: {msg}", flush=True)


def names_of(feat):
    n = feat.get("names")
    if isinstance(n, dict):
        n = [x for g in n.values() for x in (g if isinstance(g, (list, tuple)) else [g])]
    return list(n) if isinstance(n, (list, tuple)) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--repo-id", default="local/dataset")
    ap.add_argument("--decode", type=int, default=3, help="episodes whose first and last frames are decoded")
    ap.add_argument("--state-key", default="observation.state")
    ap.add_argument("--action-key", default="action")
    ap.add_argument("--json")
    a = ap.parse_args()
    root = Path(a.root)

    # 1. files and format
    info_p = root / "meta" / "info.json"
    if not info_p.exists():
        rep("FAIL", "format", f"no meta/info.json under {root}")
        sys.exit(1)
    info = json.loads(info_p.read_text())
    ver = info.get("codebase_version")
    rep("PASS" if str(ver).startswith("v3") else "FAIL", "format",
        f"codebase_version {ver}" + ("" if str(ver).startswith("v3") else
                                     " -> convert: python -m lerobot.scripts.convert_dataset_v21_to_v30 "
                                     "--repo-id=<id> (works on the hub copy; v2.0 needs the v2.1 step first)"))
    stray = list((root / "images").glob("*/*")) if (root / "images").exists() else []
    if stray:
        rep("WARN", "format", f"images/ holds {len(stray)} unfinalised episode folders (recording crashed or not "
                              f"finalised); the matching episodes may be missing or meta may be truncated")
    import pyarrow.parquet as pq
    bad = []
    for p in sorted((root / "meta").rglob("*.parquet")) + sorted((root / "data").rglob("*.parquet")):
        try:
            pq.read_metadata(p)
        except Exception as e:  # truncated file, no footer
            bad.append(f"{p.relative_to(root)} ({type(e).__name__})")
    rep("FAIL" if bad else "PASS", "format", f"corrupt parquet: {bad}" if bad else "all parquet files readable")
    if bad:
        sys.exit(1)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo_id, root=root)
    meta, F = ds.meta, ds.meta.features
    rep("INFO", "format", f"robot_type {info.get('robot_type')}, {meta.total_episodes} episodes, {meta.total_frames} "
                          f"frames, {meta.total_tasks} tasks")

    # 2. fps and timestamps
    fps = meta.fps
    tab = ds.hf_dataset.data
    col = lambda k: np.asarray(tab.column(k).to_numpy(zero_copy_only=False))
    ep = col("episode_index").reshape(-1)
    fi = col("frame_index").reshape(-1)
    ts = col("timestamp").reshape(-1).astype(np.float64)
    err = np.abs(ts - fi / fps)
    rep("PASS" if err.max() < 0.5 / fps else "WARN", "fps",
        f"fps {fps}; max |timestamp - frame_index/fps| = {err.max() * 1000:.1f} ms (tolerance {1000 / fps / 2:.0f} ms)"
        + ("" if fps == 20 else f"; event runs at 20 Hz: resample or set the server's step to {fps} Hz data"))

    # 3. cameras
    cams = meta.camera_keys
    for k in cams:
        f = F[k]
        vi = f.get("info") or {}
        rep("INFO", "cameras", f"{k}: {f['dtype']} {f['shape']} codec {vi.get('video.codec')} "
                               f"pix_fmt {vi.get('video.pix_fmt')} fps {vi.get('video.fps')}")
    goalish = [k for k in F if "goal" in k.lower()]
    rep("PASS" if goalish else "WARN", "goal",
        f"goal-image keys present: {goalish}" if goalish else
        "no goal-image key: build it from episode frames (training_patches.py --rc.goal_source=<cam>); ask which "
        "camera the event's goal image comes from and whether it shows the final state")
    n_eps = meta.total_episodes
    pick = sorted(set([0, n_eps // 2, n_eps - 1][: max(1, a.decode)]))
    reader = ds._ensure_reader()
    for e in pick:
        L = int(meta.episodes[e]["length"])
        try:
            for t in (0.0, (L - 1) / fps):
                fr = reader._query_videos({k: [t] for k in meta.video_keys}, e) if meta.video_keys else {}
            shapes = {k.split(".")[-1]: tuple(v.shape) for k, v in fr.items()}
            mean = {k.split(".")[-1]: round(float(v.float().mean()), 3) for k, v in fr.items()}
            black = [k for k, m in mean.items() if m < 0.02]
            rep("WARN" if black else "PASS", "cameras", f"episode {e}: first+last frames decode, shapes {shapes}, "
                                                        f"mean pixel {mean}" + (f"; BLACK: {black}" if black else ""))
        except Exception as ex:
            rep("FAIL", "cameras", f"episode {e}: decode failed: {type(ex).__name__}: {str(ex)[:200]}")

    # 4. state / action
    S = np.stack(col(a.state_key)).astype(np.float64) if a.state_key in F else None
    A = np.stack(col(a.action_key)).astype(np.float64)
    sn, an = (names_of(F[a.state_key]) if S is not None else None), names_of(F[a.action_key])
    rep("INFO", "action", f"action {A.shape[1]} dims {an}")
    if S is not None:
        rep("INFO", "action", f"state {S.shape[1]} dims {sn}")
    for name, X in (("state", S), ("action", A)):
        if X is None:
            continue
        nan = np.flatnonzero(~np.isfinite(X).all(axis=0))
        if len(nan):
            rep("FAIL", name, f"non-finite values in dims {nan.tolist()}")
        lo, hi = np.nanmin(X, 0), np.nanmax(X, 0)
        rep("INFO", name, "range per dim: " + ", ".join(f"{i}:{l:.3g}..{h:.3g}" for i, (l, h) in enumerate(zip(lo, hi))))
        const = np.flatnonzero(hi - lo < 1e-6)
        if len(const):
            rep("WARN", name, f"constant dims {const.tolist()} (drop or expect zero-spread stats)")

    # action type: compare action with state (same dims) at t, t+1 and with the per-step state change
    if S is not None:
        d = min(S.shape[1], A.shape[1], 6)
        same = (an and sn and all(str(x).split(".")[0] == str(y).split(".")[0] for x, y in zip(an[:d], sn[:d])))
        nxt = np.r_[np.flatnonzero(ep[1:] == ep[:-1])]  # rows t whose t+1 is in the same episode
        abs_err = np.median(np.abs(A[nxt, :d] - S[nxt + 1, :d]))
        abs_err0 = np.median(np.abs(A[nxt, :d] - S[nxt, :d]))
        dS = S[nxt + 1, :d] - S[nxt, :d]
        delta_err = np.median(np.abs(A[nxt, :d] - dS))
        vel_err = np.median(np.abs(A[nxt, :d] - dS * fps))
        scale = np.mean(np.abs(A[:, :d]))
        guess = min((abs_err, "ABSOLUTE target (action ~ next state)"), (abs_err0, "ABSOLUTE (action ~ current state)"),
                    (delta_err, "DELTA per step (action ~ state[t+1]-state[t])"),
                    (vel_err, "VELOCITY (action ~ (state[t+1]-state[t]) * fps)"))
        rep("INFO", "action", f"first {d} dims, median |error|: abs-next {abs_err:.4g}, abs-now {abs_err0:.4g}, "
                              f"delta {delta_err:.4g}, velocity {vel_err:.4g}; mean |action| {scale:.4g}; "
                              f"names match state: {bool(same)}")
        rep("WARN" if guess[0] > 0.2 * max(scale, 1e-9) else "PASS", "action",
            f"best guess: {guess[1]}" + (" (weak fit: the action may live in another space, e.g. end-effector)"
                                         if guess[0] > 0.2 * max(scale, 1e-9) else ""))
        step = np.abs(dS).max(axis=1)
        jumps = int((step > 0.2).sum())
        rep("WARN" if jumps else "INFO", "action", f"per-step joint change: p50 {np.median(step):.4f}, p99 {np.quantile(step, .99):.4f}, "
                              f"max {step.max():.4f} (real arm clips deltas at 0.05 rad per 50 ms step)"
                                                     + (f"; {jumps} steps jump > 0.2 rad (glitch or episode join?)" if jumps else ""))

    # gripper
    gi_a = [i for i, n in enumerate(an or []) if "grip" in str(n).lower()]
    gi_s = [i for i, n in enumerate(sn or []) if "grip" in str(n).lower()]
    for nm, X, gi in (("action", A, gi_a), ("state", S, gi_s)):
        for i in gi:
            v = X[:, i]
            u = np.unique(np.round(v, 3))
            rep("INFO", "gripper", f"{nm}[{i}] {(an if nm == 'action' else sn)[i]}: range {v.min():.4g}..{v.max():.4g}, "
                                   f"{len(u)} distinct values{' (binary)' if len(u) <= 3 else ''}; event: opening "
                                   f"0 closed .. 1 open (API); check the sign")
    if not gi_a:
        rep("WARN", "gripper", "no action dim named *grip*: find it by range (last dim?)")

    # episodes: lengths, idle frames
    lengths = np.array([int(meta.episodes[i]["length"]) for i in range(n_eps)])
    q = np.quantile(lengths, [0, .1, .5, .9, 1])
    short = np.flatnonzero(lengths < 0.3 * np.median(lengths)).tolist()
    rep("WARN" if short else "PASS", "episodes",
        f"length frames min/p10/p50/p90/max {q.astype(int).tolist()} = {np.round(q / fps, 1).tolist()} s"
        + (f"; suspiciously short episodes {short[:20]} (aborted? drop them)" if short else ""))
    if S is not None:
        mdims = [i for i, n in enumerate(sn or []) if "joint" in str(n).lower() or "grip" in str(n).lower()] \
            or list(range(S.shape[1]))
        lead, tail, never = [], [], []
        for e in range(n_eps):
            r = np.flatnonzero(ep == e)
            if len(r) < 3:
                continue
            mv = np.flatnonzero(np.abs(np.diff(S[r][:, mdims], axis=0)).max(axis=1) > 1e-3)
            if len(mv) == 0:
                never.append(e)
                continue
            lead.append(mv[0])
            tail.append(len(r) - 2 - mv[-1])
        lead, tail = np.array(lead), np.array(tail)
        rep("WARN" if (lead.mean() + tail.mean()) > 0.1 * lengths.mean() else "INFO", "idle",
            f"leading idle frames mean {lead.mean():.0f} (max {lead.max()}), trailing mean {tail.mean():.0f} "
            f"(max {tail.max()}), {(lead.sum() + tail.sum()) / len(ep) * 100:.0f} % of all frames; "
            f"never-moving episodes {never[:10]}; trim with training_patches.py --rc.trim_idle=true")

    # success labels
    lab = [k for k in F if any(s in k.lower() for s in ("success", "reward", "done", "fail", "quality"))]
    if lab:
        for k in lab:
            v = np.stack(col(k)).astype(np.float64).reshape(len(ep), -1)[:, 0]
            last = np.array([v[np.flatnonzero(ep == e)[-1]] for e in range(n_eps)])
            rep("INFO", "success", f"{k}: values {np.unique(np.round(v, 3))[:6].tolist()}; at episode end: "
                                   f"{np.unique(last, return_counts=True)}")
    else:
        rep("WARN", "success", "no success/reward/done column: assume every episode succeeded only after watching "
                               "a sample; ask organisers whether failed demos are included")

    # tasks
    tasks = list(meta.tasks.index) if hasattr(meta.tasks, "index") else list(meta.tasks)
    lens = []
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        lens = [len(tok(t)["input_ids"]) for t in tasks]
    except Exception:
        pass
    per_task = np.bincount(np.asarray(col("task_index")).reshape(-1))
    rep("INFO", "tasks", f"{len(tasks)} task strings; frames per task {per_task.tolist()[:20]}")
    for t, n in list(zip(tasks, lens or [None] * len(tasks)))[:15]:
        rep("WARN" if n and n > 48 else "INFO", "tasks", f"{t!r}" + (f" ({n} tokens{'; > 48: SmolVLA truncates' if n > 48 else ''})" if n else ""))

    # stats sanity (same rule as preflight.py)
    st = meta.stats or {}
    for k in (a.state_key, a.action_key):
        s = st.get(k, {})
        if "q01" in s and "q99" in s and "min" in s and "max" in s:
            q1, q9, mn, mx = (np.asarray(s[x], dtype=float) for x in ("q01", "q99", "min", "max"))
            c = np.flatnonzero((mx - mn > 1e-6) & ((q9 - q1) < 0.01 * (mx - mn)))
            z = np.flatnonzero(q9 - q1 < 1e-6)
            if len(c) or len(z):
                rep("WARN", "stats", f"{k}: q99-q01 ~ 0 on {z.tolist()}, collapsed vs range on {c.tolist()} -> "
                                     f"preflight.py, recompute stats or MEAN_STD")
            else:
                rep("PASS", "stats", f"{k}: quantile spreads fine")
        elif s:
            rep("WARN", "stats", f"{k}: no quantile stats (pi0.5 default QUANTILES needs them: "
                                 f"python -m lerobot.scripts.augment_dataset_quantile_stats)")

    n_fail = sum(o["level"] == "FAIL" for o in OUT)
    n_warn = sum(o["level"] == "WARN" for o in OUT)
    print(f"\nDATA CHECK: {'FAIL' if n_fail else 'PASS'} ({n_fail} fail, {n_warn} warn)")
    if a.json:
        Path(a.json).write_text(json.dumps(OUT, indent=1, default=str))


if __name__ == "__main__":
    main()
