"""Real frames: does the policy's first survey give the real part the right KIND and SIZE?

A wrong size on the real arm means the wrong hole or pocket. For each real episode (organisers' dataset), the wrist
frame at step 0 and two frames on the way to the pick go through the policy's own perception with the real wrist
camera, as in modal_real.py::real_parts. The detection nearest the pick point (within 6 cm) is "the real part".
Truth:
  kind  = the dataset's annotation (bolt / nut / washer), via rv_lib.episode_table
  size  = for fixture episodes only, the seat the demonstrator released the part into: the nearest hole (bolts) or
          hex pocket (nuts) to the palm at release, fixture at its nominal pose (cell scan). Kept only when the
          gripper is near vertical at release and the palm is within 3 cm of that seat along the fixture's row.
Also records the part's measured outline on the table (long and short side of the mask, mm), to see whether a plain
size rule would separate the classes on real frames.

  modal run tracks/E_real_video/real_sizes.py --out DIR      # needs a checkout of the submit branch (POLICY_DIR)
  python3 tracks/E_real_video/real_sizes.py --score DIR
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
POLICY_DIR = (HERE.parents[3] / "DAVE-rules") if modal.is_local() and len(HERE.parents) > 3 else Path("/nonexistent")
VOL = modal.Volume.from_name("rc-real", create_if_missing=True)
SRC = Path("/vol/src")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libegl1")
    .pip_install("numpy<3", "pandas", "pyarrow", "av", "opencv-python-headless", "pillow", "huggingface_hub",
                 "torch", "torchvision", "safetensors", "mujoco==4.0.1", "scipy")
    .add_local_python_source("rv_lib")
)
if POLICY_DIR.is_dir():
    image = image.add_local_dir(str(POLICY_DIR / "rcpolicy"), "/policy/rcpolicy")
app = modal.App("rc-real-sizes", image=image)


@app.function(volumes={"/vol": VOL}, cpu=16, memory=32768, timeout=3600, max_containers=5)
def sizes(fi: int, weights_rev: str = "sub-10") -> dict:
    import cv2
    import numpy as np
    import pandas as pd
    from huggingface_hub import snapshot_download

    import rv_lib as rv

    sys.path.insert(0, "/policy")
    w = snapshot_download("termvato/DAVE-policy", revision=weights_rev, allow_patterns=["segnet*.safetensors", "assets/**"])
    from rcpolicy import geometry as G
    from rcpolicy import perception as P
    from rcpolicy.robot import TABLE_Z, Robot, project
    from rcpolicy.segnet import Segmenter

    robot = Robot(w + "/assets")
    robot.set_real_camera(True)
    segs = {"plain": Segmenter(w + "/segnet.safetensors")}
    if Path(w + "/segnet_robust.safetensors").is_file():
        segs["robust"] = Segmenter(w + "/segnet_robust.safetensors")
    K = robot.K_wrist
    VOL.reload()
    table = rv.episode_table(SRC).set_index("episode_index")
    seats = G.seats(G.NOMINAL)
    data = pd.concat([pd.read_parquet(f) for f in sorted((SRC / "data").rglob("*.parquet"))]).sort_values("index")
    by_ep = {int(e): g for e, g in data.groupby("episode_index")}
    ranges = {int(e["episode_index"]): rv.frame_range(e, "wrist") for e in rv.records(SRC)
              if rv.file_index(e, "wrist") == fi}
    want, truth = {}, {}
    for ep, (a, b) in ranges.items():
        g = by_ep[ep]
        S = np.stack(g["observation.state"].values).astype(float)
        A = np.stack(g["action"].values).astype(float)
        closed = A[:, 6] < 0.4
        if not closed.any():
            continue
        i0 = int(np.argmax(closed))
        p, R = robot.tcp(S[i0, :6])
        kind, seat = str(table.loc[ep, "part"]), str(table.loc[ep, "seat"])
        t = {"pick_xy": [float(p[0]), float(p[1])], "vertical": bool(R[2, 2] < -0.97), "kind": kind, "seat": seat,
             "size": None, "release_xy": None}
        after = np.where(~closed[i0:])[0]
        if len(after) and seat in ("hole", "pocket"):
            p1, R1 = robot.tcp(S[i0 + int(after[0]), :6])
            t["release_xy"] = [float(p1[0]), float(p1[1])]
            cand = {s: v for s, v in seats.items() if s.startswith("bore_" if seat == "hole" else "hex_")}
            s_best = min(cand, key=lambda s: abs(cand[s].xy[0] - p1[0]))
            if R1[2, 2] < -0.97 and abs(cand[s_best].xy[0] - p1[0]) <= 0.03:
                t["size"] = G.SEAT_PART[s_best]
                t["release_dx_mm"] = float(1000 * (p1[0] - cand[s_best].xy[0]))
        truth[ep] = t
        for tag, k in (("f0", 0), ("mid", int(0.5 * i0)), ("near", int(0.8 * i0))):
            want[a + k] = (ep, tag, S[k, :6])
    rows = []
    for i, f in enumerate(rv.decode(rv.video_path(SRC, "wrist", fi))):
        if i not in want:
            continue
        ep, tag, q = want[i]
        cp, cR = robot.wrist_cam(q)
        t = truth[ep]
        uv = project(K, cp, cR, np.array([[t["pick_xy"][0], t["pick_xy"][1], -0.187 + 0.02]]))[0]
        for sname, seg in segs.items():
            lab = seg(f)
            if hasattr(P, "SEG_ACTIVE"):  # the nut size cuts differ per segmenter: use the ones the policy would
                P.SEG_ACTIVE[0] = sname
            fit = getattr(P, "fit_fixture_any", None)
            fixture, _iou = fit(f, lab, K, cp, cR) if fit else (None, 0.0)
            fx = fixture or G.NOMINAL
            raw = P.part_instances(lab)
            raw_cls = {id(d["mask"]): d["cls"] for d in raw}
            insts = P.relabel_nuts(P.relabel_bolts(raw, K, cp, cR), K, cp, cR)
            ok = None
            try:
                from rcpolicy import plausible
                ok = {id(d["mask"]) for d in plausible.filter_instances(list(insts), K, cp, cR, fixture,
                                                                         log=lambda *a, **k: None, lab=lab)}
            except ImportError:
                pass
            best = None
            for inst in insts:
                try:
                    st = P.estimate_part(inst, K, cp, cR, fx)
                except Exception:  # noqa: BLE001
                    st = None
                if st is None:
                    continue
                d = float(np.hypot(st.pos[0] - t["pick_xy"][0], st.pos[1] - t["pick_xy"][1]))
                if d <= 0.06 and (best is None or d < best["dist"]):
                    pts = P.mask_points(inst["mask"], K, cp, cR, TABLE_Z + 0.01)
                    (rw, rh) = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
                    best = {"dist": d, "part_id": st.part_id, "cls": inst["cls"], "seg_cls": raw_cls.get(id(inst["mask"])),
                            "px": int(inst["px"]), "purity": float(inst["purity"]),
                            "plausible": None if ok is None else bool(id(inst["mask"]) in ok),
                            "long_mm": float(max(rw, rh)), "short_mm": float(min(rw, rh))}
            rows.append({"ep": ep, "tag": tag, "seg": sname, "cam_height": float(cp[2] + 0.187), **t,
                         "pick_in_view": bool(20 <= uv[0] <= 620 and 20 <= uv[1] <= 240), "det": best})
    return {"file": fi, "rows": json.loads(json.dumps(rows, default=float))}


@app.local_entrypoint()
def main(out: str = "/tmp/realsizes"):
    Path(out).mkdir(parents=True, exist_ok=True)
    rows = []
    for r in sizes.map(range(5)):
        rows += r["rows"]
        print("file", r["file"], len(r["rows"]), "rows", flush=True)
    (Path(out) / "rows.json").write_text(json.dumps(rows))
    print("saved", out + "/rows.json")


def score(out: str) -> None:
    from collections import Counter

    rows = json.loads((Path(out) / "rows.json").read_text())
    short = lambda p: (p or "none").replace("bolt_", "b").replace("nut_", "n").replace("washer_", "w")  # noqa: E731
    for seg in sorted({r["seg"] for r in rows}):
        R = [r for r in rows if r["seg"] == seg and r["pick_in_view"] and r["vertical"]]
        D = [r for r in R if r["det"]]
        print(f"\n== segmenter {seg}: {len(R)} frames with the real part in view, detected in {len(D)} ==")
        kind_of = lambda pid: "clutter" if pid == "clutter" else pid.split("_")[0]  # noqa: E731
        k_ok = sum(kind_of(r["det"]["part_id"]) == r["kind"] for r in D)
        print(f"  kind right: {k_ok}/{len(D)}")
        for kind in ("bolt", "nut", "washer"):
            c = Counter(short(r["det"]["part_id"]) for r in D if r["kind"] == kind)
            print(f"    true {kind:6s} ({sum(c.values()):3d}) labelled: {dict(c.most_common())}")
        S = [r for r in D if r["size"]]
        s_ok = sum(r["det"]["part_id"] == r["size"] for r in S)
        print(f"  size right (fixture episodes with a known seat): {s_ok}/{len(S)}")
        for true in sorted({r["size"] for r in S}):
            c = Counter(short(r["det"]["part_id"]) for r in S if r["size"] == true)
            dims = [(r["det"]["long_mm"], r["det"]["short_mm"]) for r in S if r["size"] == true]
            lm = sorted(d[0] for d in dims)
            sm = sorted(d[1] for d in dims)
            print(f"    true {short(true):8s} ({len(dims):3d}) labelled: {dict(c.most_common())} | outline long "
                  f"{lm[len(lm) // 2]:.0f} mm [{lm[0]:.0f}-{lm[-1]:.0f}], short {sm[len(sm) // 2]:.0f} mm [{sm[0]:.0f}-{sm[-1]:.0f}]")
    eps = {r["ep"]: r for r in rows}
    print("\nepisodes:", len(eps), "| kinds:", dict(Counter(r["kind"] for r in eps.values())),
          "| sizes known:", dict(Counter(short(r["size"]) for r in eps.values() if r["size"])))


if __name__ == "__main__" and "--score" in sys.argv:
    score(sys.argv[sys.argv.index("--score") + 1])
