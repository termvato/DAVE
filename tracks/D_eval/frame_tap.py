"""Pass-through between the organisers' runner and the engine for ONE episode (started by dave_eval.py per seed,
stopped with SIGTERM). Two optional jobs, both off unless asked:

--out STEM    record the camera pictures for the episode viewer (tracks/D_eval/viewer.py):
  STEM.bin   small JPEGs back to back: the goal views first, then one per kept step; each JPEG is the three
             cameras side by side (wrist | left | right)
  STEM.json  {"instruction", "width", "every", "frames": [{"offset", "size", "step", "done", "success", "score",
             "quality"}]}; frames[0] is the goal views
  Pictures are recorded as the engine sent them, before any noise.

--noise JSON  perturb what crosses the wire (robustness column of dave_eval, --noise). Keys, all optional:
  track_rad   Gaussian jitter of the commanded joint target, rad. Sent as delta + n_k - n_(k-1), so the target is
              off by n_k at step k and the error does NOT accumulate (the engine sums deltas into a target)
  joint_rad   Gaussian noise on the joint positions the policy reads, rad
  gripper     Gaussian noise on the gripper opening the policy reads (clipped to 0..1)
  pixel       Gaussian noise on every pixel of the three live cameras, in grey levels (0..255)
  gain        brightness factor per episode and camera, Gaussian around 1
  jpeg        JPEG quality the noisy pictures are re-encoded with (the engine sends 90)
  delay       the policy reads the cameras and joints of `delay` steps ago
  Every draw comes from --seed, so the same episode seed always gets the same noise (paired comparisons).

  python frame_tap.py --engine-port 8190 --port 8191 --out /tmp/frames/task__seed --noise '{"pixel": 3}' --seed 7
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import signal
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CAMS = ("wrist", "left", "right")
NOISE_KEYS = {"track_rad", "joint_rad", "gripper", "pixel", "gain", "jpeg", "delay"}
MAX_DELTA = 0.05  # the engine's joint step clamp, rad


class Recorder:
    def __init__(self, out: Path, width: int, every: int) -> None:
        self.out, self.width, self.every = out, width, every
        self.pending: dict | None = None  # last /reset reply: the runner also resets once for warmup, never stepped
        self.bin = open(out.with_suffix(".bin"), "wb")
        self.frames: list[dict] = []
        self.instruction = ""
        self.offset = 0
        self.seen_steps = 0

    def tile(self, images: dict[str, str]) -> bytes:
        from PIL import Image

        h = self.width * 9 // 16
        sheet = Image.new("RGB", (self.width * len(CAMS), h))
        for i, cam in enumerate(CAMS):
            im = Image.open(io.BytesIO(base64.b64decode(images[cam]))).convert("RGB").resize((self.width, h))
            sheet.paste(im, (i * self.width, 0))
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=60)
        return buf.getvalue()

    def add(self, images: dict[str, str], row: dict) -> None:
        data = self.tile(images)
        self.bin.write(data)
        self.frames.append({"offset": self.offset, "size": len(data), **row})
        self.offset += len(data)

    def seen(self, path: str, reply: dict) -> None:
        obs = reply["observation"]
        row = {k: reply.get(k) for k in ("step", "done", "success", "score", "quality")}
        if path == "/reset":
            self.pending = obs
            return
        if self.pending is not None:  # first step of the real episode: goal views, then the start frame
            first, self.pending = self.pending, None
            self.instruction = first["instruction"]
            self.add(first["goal"], {"step": -1})
            self.add(first["images"], {"step": 0})
        self.seen_steps += 1
        if self.seen_steps % self.every == 0 or reply.get("done"):
            self.add(obs["images"], row)

    def close(self) -> None:
        self.bin.close()
        self.out.with_suffix(".json").write_text(json.dumps(
            {"instruction": self.instruction, "width": self.width, "every": self.every, "frames": self.frames}))


class Noise:
    def __init__(self, cfg: dict[str, float], seed: int) -> None:
        import numpy as np

        if set(cfg) - NOISE_KEYS:
            raise ValueError(f"unknown noise keys {sorted(set(cfg) - NOISE_KEYS)}")
        self.np, self.cfg = np, cfg
        self.rng = np.random.default_rng([seed, 0xDA7E])
        self.reset()

    def reset(self) -> None:
        """A /reset starts a new scene: the target jitter restarts from zero, the delay line empties."""
        np = self.np
        self.prev = np.zeros(6)
        self.gains = {c: 1.0 + self.cfg.get("gain", 0.0) * self.rng.standard_normal() for c in CAMS}
        self.line: list[tuple[dict, dict]] = []

    def _delta(self, action: dict) -> None:
        np = self.np
        n = self.cfg["track_rad"] * self.rng.standard_normal(6)
        action["values"] = np.clip(np.asarray(action["values"]) + n - self.prev, -MAX_DELTA, MAX_DELTA).tolist()
        self.prev = n

    def action(self, action: dict) -> None:
        if "track_rad" not in self.cfg:
            return
        for a in (action["actions"] if action["type"] == "action_chunk" else [action]):
            self._delta(a)

    def _picture(self, b64: str, cam: str) -> str:
        from PIL import Image

        np = self.np
        a = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.float32)
        a = a * self.gains[cam] + self.cfg.get("pixel", 0.0) * self.rng.standard_normal(a.shape, dtype=np.float32)
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(self.cfg.get("jpeg", 90)))
        return base64.b64encode(buf.getvalue()).decode()

    def observation(self, obs: dict) -> None:
        np, cfg = self.np, self.cfg
        if cfg.get("delay"):
            self.line.append((obs["images"], obs["proprio"]))
            self.line = self.line[-(int(cfg["delay"]) + 1):]
            obs["images"], obs["proprio"] = dict(self.line[0][0]), dict(self.line[0][1])
        if {"pixel", "gain", "jpeg"} & set(cfg):
            obs["images"] = {c: self._picture(obs["images"][c], c) for c in CAMS}
        pr = obs["proprio"] = dict(obs["proprio"])
        if "joint_rad" in cfg:
            pr["joint_pos"] = (np.asarray(pr["joint_pos"]) + cfg["joint_rad"] * self.rng.standard_normal(6)).tolist()
        if "gripper" in cfg:
            pr["gripper"] = float(np.clip(pr["gripper"] + cfg["gripper"] * self.rng.standard_normal(), 0.0, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-port", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--noise", type=json.loads, default={})
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rec = None
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        rec = Recorder(args.out, args.width, args.every)
    noise = Noise(args.noise, args.seed) if args.noise else None

    class Tap(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a) -> None:
            pass

        def _pass(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n else None
            watched = self.path in ("/reset", "/step")
            if noise and body and self.path == "/step":
                req = json.loads(body)
                noise.action(req["action"])
                body = json.dumps(req).encode()
            c = http.client.HTTPConnection("127.0.0.1", args.engine_port, timeout=600)
            c.request(self.command, self.path, body, {"Content-Type": "application/json"} if body else {})
            r = c.getresponse()
            data = r.read()
            c.close()
            if r.status == 200 and watched:
                reply = json.loads(data)
                if rec:
                    rec.seen(self.path, reply)
                if noise:
                    if self.path == "/reset":
                        noise.reset()
                    noise.observation(reply["observation"])
                    data = json.dumps(reply).encode()
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _pass

    srv = HTTPServer(("127.0.0.1", args.port), Tap)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=srv.shutdown).start())
    srv.serve_forever()
    if rec:
        rec.close()


if __name__ == "__main__":
    main()
