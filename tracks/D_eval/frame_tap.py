"""Record the camera frames of ONE episode for the episode viewer (tracks/D_eval/viewer.py).

Sits between the organisers' runner and the engine: every request is passed through unchanged, and the pictures of
the /reset and /step replies are kept. Started by dave_eval.py (--frames) once per seed, stopped with SIGTERM.

Output, two files:
  <out>.bin   small JPEGs back to back: the goal views first, then one per kept step; each JPEG is the three
              cameras side by side (wrist | left | right)
  <out>.json  {"instruction", "width", "every", "frames": [{"offset", "size", "step", "done", "success", "score",
              "quality"}]}; frames[0] is the goal views

  python frame_tap.py --engine-port 8190 --port 8191 --out /tmp/frames/task__seed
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-port", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--every", type=int, default=3)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rec = Recorder(args.out, args.width, args.every)

    class Tap(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a) -> None:
            pass

        def _pass(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n else None
            c = http.client.HTTPConnection("127.0.0.1", args.engine_port, timeout=600)
            c.request(self.command, self.path, body, {"Content-Type": "application/json"} if body else {})
            r = c.getresponse()
            data = r.read()
            c.close()
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            if r.status == 200 and self.path in ("/reset", "/step"):
                rec.seen(self.path, json.loads(data))

        do_GET = do_POST = _pass

    srv = HTTPServer(("127.0.0.1", args.port), Tap)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=srv.shutdown).start())
    srv.serve_forever()
    rec.close()


if __name__ == "__main__":
    main()
