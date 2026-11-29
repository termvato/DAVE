"""Batched policy server for LOCAL closed-loop evaluation of LeRobot checkpoints in the Isaac stand-in.

Isaac's python cannot import LeRobot, so the policy runs here (project .venv) and standin_gen.py --policy_url talks to
it over HTTP. One request = one observation per env for ALL envs (N x 3 images + N x 7 state), one reply = one action
chunk per env. This is a local eval tool, not the organisers' /act contract (act_server.py implements that).

  env -u PYTHONPATH .venv/bin/python isaac_standin/policy_batch_server.py --port 8765 \
      --ckpt A1=outputs/dm_A1/checkpoints/last/pretrained_model --ckpt A2=...

POST /predict?policy=NAME   body: np.savez(wrist, left, right (N,H,W,3) uint8, state (N,7) float32)
                            reply: np.savez(actions (N,T,D) float32, infer_ms)
GET  /policies              names loaded
"""
from __future__ import annotations

import argparse
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

CAM_KEYS = {"wrist": "observation.images.wrist", "left": "observation.images.left", "right": "observation.images.right"}


class Loaded:
    def __init__(self, path: str, device: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}})
        self.image_keys = [k for k, f in cfg.input_features.items() if getattr(f.type, "name", str(f.type)) == "VISUAL"]
        self.cfg = cfg

    @torch.inference_mode()
    def predict(self, obs: dict) -> np.ndarray:
        batch = {}
        for short, key in CAM_KEYS.items():
            if key in self.image_keys:
                batch[key] = torch.from_numpy(obs[short]).permute(0, 3, 1, 2).float().div_(255.0)
        batch["observation.state"] = torch.from_numpy(obs["state"]).float()
        n = batch["observation.state"].shape[0]
        batch["task"] = ["Pick up the nut and seat it in the fixture pocket."] * n
        prepared = self.pre(batch)
        actions = self.post(self.policy.predict_action_chunk(prepared))
        return actions.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=checkpoint_dir (repeat)")
    a = ap.parse_args()
    t = time.time()
    pols = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        pols[name] = Loaded(path, a.device)
        print(f"loaded {name} from {path} ({pols[name].cfg.type}, images {pols[name].image_keys})", flush=True)
    print(f"all loaded in {time.time() - t:.1f}s", flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _reply(self, code, body: bytes, ctype="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply(200, json.dumps(sorted(pols)).encode(), "application/json")

        def do_POST(self):
            q = parse_qs(urlparse(self.path).query)
            name = q.get("policy", [""])[0]
            if name not in pols:
                return self._reply(404, f"unknown policy {name}".encode(), "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            obs = dict(np.load(io.BytesIO(self.rfile.read(n))))
            t0 = time.perf_counter()
            acts = pols[name].predict(obs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            buf = io.BytesIO()
            np.savez(buf, actions=acts.astype(np.float32), infer_ms=np.float32(ms))
            self._reply(200, buf.getvalue())

    print(f"serving on 127.0.0.1:{a.port}", flush=True)
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
