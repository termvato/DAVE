"""Local episode viewer for Track D evaluation runs: pick a run, pick an episode, replay its cameras.

  python tracks/D_eval/viewer.py            # then open http://127.0.0.1:8791

Lists every result file in tracks/D_eval/results. Scores, end reasons and policy log lines come from the result
file. Pictures exist only for runs made with `dave_eval.py --frames`: they are downloaded once from the Modal volume
`rc-track-d` (frames/<run>/) into data/eval_frames/<run>/ (git-ignored) the first time the run is opened, with the
Modal profile of the Python that runs this script.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FRAMES = HERE.parents[1] / "data" / "eval_frames"
TYPES = {".json": "application/json", ".bin": "application/octet-stream"}


def runs() -> list[dict]:
    out = []
    for f in sorted(RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = json.loads(f.read_text())
        if "report" not in d:  # other tools' files (oracle test, ...) are not evaluator runs
            continue
        rep = d["report"]
        out.append({"file": f.name, "build": rep["build"], "set": rep["set"], "reps": rep["reps"],
                    "proxy": rep["variants"]["normal"]["proxy"], "frames": bool(rep.get("frames"))})
    return out


def fetch_frames(name: str) -> None:
    if (FRAMES / name).is_dir():
        return
    FRAMES.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "rc-track-d", f"frames/{name}", str(FRAMES)],
                   check=True)


def run(file: str) -> dict:
    d = json.loads((RESULTS / Path(file).name).read_text())
    rep = d["report"]
    if rep.get("frames"):
        fetch_frames(rep["frames"])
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
                "stem": f"{e['task']}__{e['seed']}{'__safe' if safety else ''}"})
    summary = {k: {"proxy": v["proxy"], "public": v["public"], "groups": v["groups"], "errors": len(v["errors"])}
               for k, v in rep["variants"].items()}
    return {"file": file, "build": rep["build"], "set": rep["set"], "reps": rep["reps"], "frames": rep.get("frames"),
            "summary": summary, "episodes": episodes}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:
        pass

    def send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self.send((HERE / "viewer.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/runs":
            self.send(json.dumps(runs()).encode(), "application/json")
        elif url.path == "/api/run":
            self.send(json.dumps(run(parse_qs(url.query)["file"][0])).encode(), "application/json")
        elif url.path.startswith("/frames/"):
            _, _, name, file = url.path.split("/")
            f = FRAMES / Path(name).name / Path(file).name
            self.send(f.read_bytes(), TYPES[f.suffix])
        else:
            self.send_error(404)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()
    print(f"episode viewer: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
