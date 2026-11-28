"""Local episode viewer for Track D evaluation runs: a mosaic of every task of a run, a replay of any episode, and
per-task noise sliders that replay one episode on Modal with that noise.

  python tracks/D_eval/viewer.py            # then open http://127.0.0.1:8791

Run it with a Python that has Modal installed and from the repo root. Lists every result file in
tracks/D_eval/results. Scores, end reasons and policy log lines come from the result file. Pictures exist only for
runs made with `dave_eval.py --frames`. They live on the Modal volume `rc-track-d` (frames/<run>/); start the viewer
with --download to fetch a run into data/eval_frames/<run>/ (git-ignored, 200 MB to 1 GB) the first time it is opened.
Without it, only runs already on disk show pictures.

"Run with this noise" on a tile starts `modal run tracks/D_eval/dave_eval.py --only task:seed:profile --noise {...}
--frames` for that one episode (one small GPU container, about 2 minutes); the build must be on the volume of the
Modal workspace in use (it is, for runs made from this machine).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import report  # noqa: E402
RESULTS = HERE / "results"
FRAMES = ROOT / "data" / "eval_frames"
JOBS: dict[str, dict] = {}  # id -> {"proc", "log", "task", "seed", "profile", "noise"}


def runs() -> list[dict]:
    out = []
    for f in sorted(RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = json.loads(f.read_text())
        if "report" not in d:  # other tools' files (oracle test, ...) are not evaluator runs
            continue
        rep = d["report"]
        out.append({"file": f.name, "build": rep["build"], "set": rep["set"], "reps": rep["reps"],
                    "proxy": rep["variants"]["normal"]["proxy"],
                    "frames": bool(rep.get("frames")) and (DOWNLOAD or (FRAMES / rep["frames"]).is_dir()),
                    "noise": rep.get("noise"), "seeds": rep.get("seeds", "hashed"),
                    "time": time.strftime("%H:%M", time.localtime(f.stat().st_mtime))})
    return out


def replays(build: str, task: str, seed: int) -> list[dict]:
    """Earlier single-episode replays of this episode (any noise), newest first, and the ones still running."""
    out = [{"state": "running", "job": j, "noise": m["noise"]} for j, m in JOBS.items()
           if m["proc"].poll() is None and (m["build"], m["task"], m["seed"]) == (build, task, seed)]
    for f in sorted(RESULTS.glob(f"{build}_*_rerun_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = json.loads(f.read_text())
        for r in d["raw"]:
            for e in (r.get("episodes", []) if isinstance(r, dict) else []):
                if e["task"] == task and e["seed"] == seed:
                    out.append({"state": "done", "file": f.name, "noise": d["report"].get("noise") or {},
                                "success": e["success"], "score": e["score"], "steps": e["steps"],
                                "time": time.strftime("%H:%M", time.localtime(f.stat().st_mtime))})
    return out


DOWNLOAD = False  # --download: fetch the pictures of a run from Modal the first time it is opened


def fetch_frames(name: str) -> None:
    """Into a .part folder first, so a stopped download never looks like a complete run."""
    part = FRAMES / "part" / name
    part.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "rc-track-d", f"frames/{name}",
                    str(part.parent)], check=True)
    part.rename(FRAMES / name)


def run(file: str) -> dict:
    d = json.loads((RESULTS / Path(file).name).read_text())
    rep = d["report"]
    frames = rep.get("frames")
    if frames and not (FRAMES / frames).is_dir():
        if DOWNLOAD:
            fetch_frames(frames)
        else:
            frames = None  # scores and log only, until the viewer is started with --download
    episodes = []
    for r in d["raw"]:
        if not isinstance(r, dict) or "episodes" not in r:  # a task that errored: no episode to show
            continue
        safety = r.get("safety", False)  # files from before the safety column
        variant = rep["variants"]["safety_enforce" if safety else "normal"]
        for e in r["episodes"]:
            episodes.append({
                "task": e["task"], "group": variant["tasks"][e["task"]]["group"], "safety": safety,
                "seed": e["seed"], "profile": e["profile"], "success": e["success"], "score": e["score"],
                "steps": e["steps"], "quality": e["quality"], "quality_limit": e["quality_limit"],
                "end_reason": e["end_reason"], "act_s": e["act"]["total_s"],
                "log": e.get("log", []),  # files from before per-episode logs
                "drawn": e.get("drawn"),  # what the engine and the variation axes drew for this seed (vary.py)
                # what the seed draws for this scene, from the task definition (start poses as the engine draws them)
                "scene": (report.episode_factors({**e, "set": rep["set"], "group": ""})
                          if report.spec_path(rep["set"], e["task"]) else None),  # sealed, blind: not in the repo
                "stem": f"{e['task']}__{e['seed']}{'__safe' if safety else ''}"})
    summary = {k: {"proxy": v["proxy"], "interval": v.get("proxy_interval95"), "worst": v.get("proxy_worst_task"),
                   "public": v["public"], "groups": v["groups"], "errors": len(v["errors"])}
               for k, v in rep["variants"].items()}
    return {"file": file, "build": rep["build"], "set": rep["set"], "reps": rep["reps"], "frames": frames,
            "noise": rep.get("noise"), "summary": summary, "episodes": episodes}


def frame(name: str, stem: str, k: int) -> bytes:
    """One stored picture (the three cameras side by side); k counts like a Python index, 0 is the goal views."""
    base = FRAMES / Path(name).name / Path(stem).name
    f = json.loads(base.with_suffix(".json").read_text())["frames"][k]
    with open(base.with_suffix(".bin"), "rb") as b:
        b.seek(f["offset"])
        return b.read(f["size"])


def rerun(body: dict) -> dict:
    """Replay one episode of a run with the given noise, on Modal, in the background."""
    rep = json.loads((RESULTS / Path(body["file"]).name).read_text())["report"]
    job = f"{int(time.time() * 1000)}"
    log = ROOT / "tmp" / f"viewer_rerun_{job}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "modal", "run", str(HERE / "dave_eval.py"), "--build", rep["build"], "--skip-upload",
           "--set", rep["set"], "--no-post", "--frames", "--name-tag", "rerun",
           "--only", f"{body['task']}:{int(body['seed'])}:{body['profile']}"]
    if body["noise"]:
        cmd += ["--noise", json.dumps(body["noise"])]
    JOBS[job] = {"proc": subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT), "log": log,
                 "build": rep["build"], "task": body["task"], "seed": int(body["seed"]), "noise": body["noise"]}
    return {"job": job}


def job_state(job: str) -> dict:
    j = JOBS[job]
    code = j["proc"].poll()
    lines = j["log"].read_text(errors="replace").splitlines()
    if code is None:
        return {"state": "running"}
    saved = [ln for ln in lines if ln.startswith("saved ")]
    if code != 0 or not saved:
        return {"state": "failed", "tail": lines[-15:]}
    file = Path(saved[-1][6:]).name
    episodes = run(file)["episodes"]
    if not episodes:
        return {"state": "failed", "tail": ["the replay returned no episode"] + lines[-10:]}
    return {"state": "done", "file": file, "episode": {k: v for k, v in episodes[0].items() if k != "log"}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj) -> None:
        self.send(json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = parse_qs(url.query)
        parts = url.path.split("/")
        if url.path == "/":
            self.send((HERE / "viewer.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/runs":
            self.send_json(runs())
        elif url.path == "/api/run":
            self.send_json(run(q["file"][0]))
        elif url.path == "/api/noise":
            axes = json.loads((ROOT / "tracks" / "beta" / "vary.json").read_text())["axes"]  # shared with the recorder
            self.send_json({k: v for k, v in axes.items() if v["where"] != "expert"})
        elif url.path == "/api/replays":
            self.send_json(replays(q["build"][0], q["task"][0], int(q["seed"][0])))
        elif url.path == "/api/job":
            self.send_json(job_state(q["id"][0]))
        elif parts[1] == "frame" and len(parts) == 5:  # /frame/<run>/<stem>/<k>
            self.send(frame(parts[2], parts[3], int(parts[4])), "image/jpeg")
        elif parts[1] == "frames" and len(parts) == 4:  # /frames/<run>/<file>: a whole episode
            f = FRAMES / Path(parts[2]).name / Path(parts[3]).name
            self.send(f.read_bytes(), {".json": "application/json", ".bin": "application/octet-stream"}[f.suffix])
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/rerun":
            self.send_error(404)
            return
        self.send_json(rerun(json.loads(self.rfile.read(int(self.headers["Content-Length"])))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--download", action="store_true", help="fetch a run's pictures from Modal when it is first opened")
    args = ap.parse_args()
    global DOWNLOAD
    DOWNLOAD = args.download
    print(f"episode viewer: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
