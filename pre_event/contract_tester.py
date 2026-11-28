#!/usr/bin/env python3
"""A Python re-implementation of the organisers' policy runner (crates/policy-runner), for testing a
policy server against the `/act` contract v0, schema 2, without ROS or a robot.

What it copies from the Rust code (github.com/whistlerobotics/ai-engine-hackathon-2026, 26 Nov):
- policy.rs: GET /healthz and /readyz with a 1 s timeout; ready only if contract "v0" and
  schema_version 2. POST /act with a 100 ms GLOBAL timeout (connect + send + receive). Timeouts and
  connection errors are retried; anything else (non-200, bad JSON, a contract violation) fails the
  episode at once.
- wire.rs: the full reply validation (echo of episode_id/step in body and X-RC-* headers, unknown
  fields rejected unless they start with "_", 6 finite values in [-0.05, 0.05], gripper in [0, 1],
  chunk of 1..16 joint_delta actions, chunk_len equal to len(actions) if present).
- episode.rs: 600 steps of 50 ms, 45 s wall-clock budget, q_cmd starts at the measured joints,
  deltas are added to q_cmd (not to the measured joints), the first action starts one step after
  its observation, a reply after that start is "late" (counted, the schedule slips), at most 20 ms
  between retries, tracking error max|q_cmd - measured| > 0.25 rad fails the episode at every
  observation (also on retries), a chunk is truncated to the steps left.
- ros.rs: each reply becomes one trajectory (points 50 ms apart, from the previous reference, as
  with interpolate_from_desired_state); the gripper gets one command per step.

The arm is simulated: the reference follows the trajectory points, the joints follow the reference
with a first-order lag (tau) and a speed limit; an optional obstacle blocks one joint.

Run:  env -u PYTHONPATH .venv/bin/python contract_tester.py --url http://127.0.0.1:8000 --episodes 1
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import random
import socket
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STEPS = 600  # episode.rs:21
BUDGET_S = 45.0  # episode.rs:22
MAX_TRACKING_ERROR = 0.25  # episode.rs:23
MIN_RETRY_INTERVAL_S = 0.020  # episode.rs:28
ACT_TIMEOUT_S = 0.100  # policy.rs:11
STATUS_TIMEOUT_S = 1.0  # policy.rs:12
STEP_S = 0.050  # policy-contract lib.rs:12
MAX_DELTA = 0.05  # wire.rs:5
MAX_CHUNK = 16  # wire.rs:6
SCHEMA_VERSION = 2
CONTRACT = "v0"
START_POSE = [-3.1477, -1.6507, -2.4943, -0.6170, 1.4267, -4.5194]  # worker.rs:16
FINGER_CLOSED = 0.695


class Transient(Exception):
    """Timeout or connection error: the runner retries."""


class Invalid(Exception):
    """The reply breaks the contract: the runner fails the episode."""


class Failed(Exception):
    pass


# ------------------------------------------------------------------ kinematics (kinematics.rs)
UR12E_DH = [(0.1807, 0.0, math.pi / 2), (0.0, -0.6127, 0.0), (0.0, -0.57155, 0.0),
            (0.17415, 0.0, math.pi / 2), (0.11985, 0.0, -math.pi / 2), (0.11655, 0.0, 0.0)]
_BASE = np.array([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
_TW = -math.pi / 8
_MOUNT = np.array([[math.cos(_TW), -math.sin(_TW), 0, 0], [math.sin(_TW), math.cos(_TW), 0, 0],
                   [0, 0, 1, 0.0244], [0, 0, 0, 1]])
_PALM = np.array([[-1, 0, 0, 0], [0, 0, 1, 0.107], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)


def _dh(d, a, alpha, th):
    ct, st, ca, sa = math.cos(th), math.sin(th), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])


def palm_pose(q) -> tuple[list[float], list[float]]:
    T = _BASE
    for (d, a, al), th in zip(UR12E_DH, q):
        T = T @ _dh(d, a, al, th)
    T = T @ _MOUNT @ _PALM
    R = T[:3, :3]
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    quat = [w, x, y, z]
    largest = max(reversed(quat), key=abs)  # largest-magnitude component positive, ties -> first
    if largest < 0:
        quat = [-c for c in quat]
    return T[:3, 3].tolist(), quat


# ------------------------------------------------------------------ simulated arm
class SimArm:
    def __init__(self, q0, tau=0.03, vmax=2.5, grip_rate=1.5, block_joint=None, block_at=None, noise=0.0):
        self.q = np.array(q0, dtype=float)
        self.qd = np.zeros(6)
        self.ref_hold = self.q.copy()
        self.traj = None  # (t_recv, start_ref, points (n,6), seg)
        self.t = time.perf_counter()
        self.tau, self.vmax, self.noise = tau, vmax, noise
        self.grip = 1.0
        self.grip_cmd = 1.0
        self.grip_rate = grip_rate
        self.block_joint, self.block_at = block_joint, block_at

    def ref(self, t):
        if self.traj is None:
            return self.ref_hold
        t0, start, pts, seg = self.traj
        u = (t - t0) / seg
        if u <= 0:
            return start
        i = int(u)
        if i >= len(pts):
            return pts[-1]
        a = start if i == 0 else pts[i - 1]
        return a + (pts[i] - a) * (u - i)

    def advance(self, now=None):
        now = time.perf_counter() if now is None else now
        dt_total = now - self.t
        n = max(1, int(dt_total / 0.001))
        dt = dt_total / n
        q_prev = self.q.copy()
        for k in range(n):
            tk = self.t + (k + 1) * dt
            r = self.ref(tk)
            v = np.clip((r - self.q) / self.tau, -self.vmax, self.vmax)
            self.q = self.q + v * dt
            if self.block_joint is not None:
                j = self.block_joint
                if self.block_at >= self.ref_hold[j]:
                    self.q[j] = min(self.q[j], self.block_at)
                else:
                    self.q[j] = max(self.q[j], self.block_at)
            self.grip += float(np.clip(self.grip_cmd - self.grip, -self.grip_rate * dt, self.grip_rate * dt))
        if dt_total > 0:
            self.qd = (self.q - q_prev) / dt_total
        self.t = now

    def send_steps(self, targets):
        now = time.perf_counter()
        self.advance(now)
        start = self.ref(now).copy()
        self.traj = (now, start, np.array(targets, dtype=float), STEP_S)

    def measured(self):
        self.advance()
        q = self.q + (np.random.normal(0, self.noise, 6) if self.noise else 0)
        return q.copy(), self.qd.copy(), float(np.clip(self.grip, 0, 1))


# ------------------------------------------------------------------ frames
def encode_jpeg(rgb: np.ndarray, quality=90) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def synthetic_frames(n=40, seed=0) -> list[bytes]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:480, 0:640]
    out = []
    for i in range(n):
        img = np.zeros((480, 640, 3), np.float32)
        img[..., 0] = 90 + 60 * np.sin(xx / 70 + i * 0.2)
        img[..., 1] = 110 + 50 * np.cos(yy / 50 - i * 0.1)
        img[..., 2] = 120 + 40 * np.sin((xx + yy) / 90)
        for _ in range(12):  # parts and fixtures
            cx, cy, r = rng.integers(40, 600), rng.integers(40, 440), rng.integers(8, 40)
            img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = rng.integers(0, 255, 3)
        img += rng.normal(0, 6, img.shape)
        out.append(encode_jpeg(np.clip(img, 0, 255).astype(np.uint8)))
    return out


def folder_frames(path: str) -> list[bytes]:
    import cv2

    files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out = []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        out.append(encode_jpeg(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if not out:
        raise SystemExit(f"no images in {path}")
    return out


def video_frames(path: str, max_frames=600, stride=1) -> list[bytes]:
    import cv2

    cap = cv2.VideoCapture(path)
    out, i = [], 0
    while len(out) < max_frames:
        ok, img = cap.read()
        if not ok:
            break
        if i % stride == 0:
            img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
            out.append(encode_jpeg(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        i += 1
    if not out:  # e.g. AV1 (LeRobot v3 datasets): decode with PyAV instead
        try:
            import av

            with av.open(path) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    if len(out) >= max_frames:
                        break
                    if i % stride == 0:
                        img = cv2.resize(frame.to_ndarray(format="rgb24"), (640, 480), interpolation=cv2.INTER_AREA)
                        out.append(encode_jpeg(img))
        except ImportError:
            pass
    if not out:
        raise SystemExit(f"no frames decoded from {path}")
    return out


def jpeg_size(jpeg: bytes) -> tuple[int, int] | None:
    """Width and height from the SOF header, as image.rs checks (imagesize crate)."""
    if jpeg[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(jpeg):
        if jpeg[i] != 0xFF:
            return None
        marker = jpeg[i + 1]
        seglen = int.from_bytes(jpeg[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(jpeg[i + 7:i + 9], "big"), int.from_bytes(jpeg[i + 5:i + 7], "big")
        i += 2 + seglen
    return None


# ------------------------------------------------------------------ reply validation (wire.rs)
def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _reject_unknown(obj: dict, allowed: set, prefix: str):
    for k in obj:
        if k not in allowed and not k.startswith("_"):
            raise Invalid(f"unknown field {prefix}{k}")


def _joint_delta(a, at: str):
    if not isinstance(a, dict):
        raise Invalid(f"malformed reply: {at} is not an object")
    if a.get("type") != "joint_delta":
        raise Invalid(f"malformed reply: {at}.type is {a.get('type')!r}")
    if "values" not in a or "gripper" not in a:
        raise Invalid(f"malformed reply: {at} lacks values or gripper")
    vals, g = a["values"], a["gripper"]
    if not isinstance(vals, list) or not all(_is_num(v) for v in vals) or not _is_num(g):
        raise Invalid(f"malformed reply: {at} has a non-number")
    _reject_unknown(a, {"type", "values", "gripper"}, f"{at}.")
    if len(vals) != 6:
        raise Invalid(f"{at}.values has {len(vals)} entries, not 6")
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            raise Invalid(f"{at}.values[{i}] is not finite")
        if abs(v) > MAX_DELTA:
            raise Invalid(f"{at}.values[{i}] is out of range ({v})")
    if not math.isfinite(g):
        raise Invalid(f"{at}.gripper is not finite")
    if not 0.0 <= g <= 1.0:
        raise Invalid(f"{at}.gripper is out of range ({g})")
    return [float(v) for v in vals], float(g)


def _no_const(name):
    raise ValueError(f"non-standard JSON constant {name}")


def validate(body: bytes, headers: dict, episode_id: str, step: int):
    try:
        reply = json.loads(body, parse_constant=_no_const)
    except Exception as e:
        raise Invalid(f"malformed reply: {e}") from None
    if not isinstance(reply, dict):
        raise Invalid("malformed reply: not an object")
    for k in ("episode_id", "step", "action"):
        if k not in reply:
            raise Invalid(f"malformed reply: missing {k}")
    if not isinstance(reply["episode_id"], str):
        raise Invalid("malformed reply: episode_id is not a string")
    if not (isinstance(reply["step"], int) and not isinstance(reply["step"], bool) and reply["step"] >= 0):
        raise Invalid("malformed reply: step is not an unsigned integer")
    # serde parses 1e400 to inf -> error; Python gives inf: treat as malformed
    _reject_unknown(reply, {"episode_id", "step", "action"}, "")
    if reply["episode_id"] != episode_id:
        raise Invalid(f"episode_id is {reply['episode_id']!r}, not {episode_id!r}")
    if str(reply["step"]) != str(step):
        raise Invalid(f"step is {reply['step']!r}, not {step!r}")
    h_ep = headers.get("x-rc-episode-id", "missing")
    h_st = headers.get("x-rc-step", "missing")
    if h_ep != episode_id:
        raise Invalid(f"X-RC-Episode-Id is {h_ep!r}, not {episode_id!r}")
    if h_st != str(step):
        raise Invalid(f"X-RC-Step is {h_st!r}, not {str(step)!r}")
    act = reply["action"]
    if not isinstance(act, dict):
        raise Invalid("malformed reply: action is not an object")
    t = act.get("type")
    if t == "joint_delta":
        return [_joint_delta(act, "action")]
    if t == "action_chunk":
        if "actions" not in act or not isinstance(act["actions"], list):
            raise Invalid("malformed reply: action_chunk without actions")
        cl = act.get("chunk_len")
        if cl is not None and not (isinstance(cl, int) and not isinstance(cl, bool) and cl >= 0):
            raise Invalid("malformed reply: chunk_len is not an unsigned integer")
        # serde deserialises every action (type tag) before the checks below run
        for i, a in enumerate(act["actions"]):
            if not isinstance(a, dict) or a.get("type") != "joint_delta":
                raise Invalid(f"malformed reply: action.actions[{i}] is not a joint_delta")
        _reject_unknown(act, {"type", "actions", "chunk_len"}, "action.")
        n = len(act["actions"])
        if not 1 <= n <= MAX_CHUNK:
            raise Invalid(f"a chunk of {n} actions, not 1 to {MAX_CHUNK}")
        if cl is not None and cl != n:
            raise Invalid(f"chunk_len is {cl}, but there are {n} actions")
        return [_joint_delta(a, f"action.actions[{i}]") for i, a in enumerate(act["actions"])]
    raise Invalid(f"malformed reply: unknown action type {t!r}")


# ------------------------------------------------------------------ HTTP client (ureq-like)
class Client:
    def __init__(self, url: str):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
        self.https = u.scheme == "https"
        self.base = u.path.rstrip("/")
        self.conn: http.client.HTTPConnection | None = None

    def _connect(self, timeout):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        c = cls(self.host, self.port, timeout=timeout)
        c.connect()
        c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return c

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = None

    def request(self, method, path, body: bytes | None, timeout: float):
        """Global deadline over connect + send + receive, like ureq's timeout_global."""
        deadline = time.perf_counter() + timeout
        try:
            if self.conn is None:
                self.conn = self._connect(timeout)
            left = deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError
            self.conn.sock.settimeout(left)
            hdrs = {"Content-Type": "application/json"} if body is not None else {}
            self.conn.request(method, self.base + path, body=body, headers=hdrs)
            left = deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError
            self.conn.sock.settimeout(left)
            resp = self.conn.getresponse()
            data = resp.read()
            if time.perf_counter() > deadline:
                raise TimeoutError
            headers = {k.lower(): v for k, v in resp.getheaders()}
            if resp.getheader("connection", "").lower() == "close":
                self.close()
            return resp.status, headers, data
        except (TimeoutError, socket.timeout, OSError, http.client.HTTPException) as e:
            self.close()
            raise Transient(type(e).__name__) from None


# ------------------------------------------------------------------ the runner
@dataclass
class Report:
    outcome: str = "Completed"
    reason: str = ""
    steps: int = 0
    late: int = 0
    retries: int = 0
    duration_s: float = 0.0
    latencies_ms: list = field(default_factory=list)
    chunk_sizes: dict = field(default_factory=dict)
    max_tracking_error: float = 0.0
    timeouts: int = 0
    conn_errors: int = 0
    server_handle_ms: list = field(default_factory=list)
    dup_checks: int = 0
    dup_mismatch: int = 0
    srcs: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def summary(self) -> dict:
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.zeros(1)
        pct = {f"p{p}": round(float(np.percentile(lat, p)), 2) for p in (50, 90, 99)}
        pct["max"] = round(float(lat.max()), 2)
        pct["n"] = len(self.latencies_ms)
        pct["over_50ms"] = int((lat > 50).sum()) if self.latencies_ms else 0
        pct["over_100ms"] = int((lat > 100).sum()) if self.latencies_ms else 0
        out = {"outcome": self.outcome, "reason": self.reason, "steps": self.steps, "duration_s": round(self.duration_s, 2),
               "late": self.late, "retries": self.retries, "timeouts": self.timeouts, "conn_errors": self.conn_errors,
               "latency_ms": pct, "chunk_sizes": dict(sorted(self.chunk_sizes.items())),
               "max_tracking_error": round(self.max_tracking_error, 4), "dup_checks": self.dup_checks,
               "dup_mismatch": self.dup_mismatch, "action_sources": self.srcs, "warnings": self.warnings[:20]}
        if self.server_handle_ms:
            h = np.array(self.server_handle_ms)
            out["server_handle_ms"] = {"p50": round(float(np.percentile(h, 50)), 2), "p99": round(float(np.percentile(h, 99)), 2),
                                       "max": round(float(h.max()), 2)}
        return out


class Runner:
    def __init__(self, args):
        self.a = args
        self.client = Client(args.url)
        self.status_client = Client(args.url)
        self.rng = random.Random(args.seed)
        if args.frames_dir:
            self.frames = folder_frames(args.frames_dir)
        elif args.video:
            self.frames = video_frames(args.video, stride=args.video_stride)
        else:
            self.frames = synthetic_frames()
        sizes = [len(f) for f in self.frames]
        dims = {jpeg_size(f) for f in self.frames}
        if dims != {(640, 480)}:
            raise SystemExit(f"frames must be 640x480 JPEG (image.rs); got {dims}")
        self.frames_b64 = [base64.b64encode(f).decode() for f in self.frames]
        print(f"frames: {len(self.frames)} x 640x480 JPEG, {np.mean(sizes) / 1024:.0f} KiB average", file=sys.stderr)

    # policy.rs status()
    def status(self) -> tuple[str, str]:
        try:
            st, _, _ = self.status_client.request("GET", "/healthz", None, STATUS_TIMEOUT_S)
            health = "up" if st == 200 else f"HTTP {st}"
        except Transient as e:
            health = f"unreachable ({e})"
        try:
            st, _, data = self.status_client.request("GET", "/readyz", None, STATUS_TIMEOUT_S)
            if st != 200:
                ready = f"HTTP {st}"
            else:
                r = json.loads(data)
                if not isinstance(r.get("ready"), bool):
                    ready = "malformed"
                elif not r["ready"]:
                    ready = "not ready"
                elif r.get("contract") == CONTRACT and r.get("schema_version") == SCHEMA_VERSION:
                    ready = "ready"
                else:
                    ready = f"incompatible ({r.get('contract')}, {r.get('schema_version')})"
        except Transient as e:
            ready = f"unreachable ({e})"
        except Exception as e:
            ready = f"malformed ({e})"
        return health, ready

    def wait_ready(self, timeout: float) -> None:
        t0 = time.perf_counter()
        last = None
        while True:
            h, r = self.status()
            if (h, r) != last:
                print(f"policy health: {h}; readiness: {r}", file=sys.stderr)
                last = (h, r)
            if r == "ready":
                return
            if r.startswith("incompatible") or r.startswith("malformed"):
                raise SystemExit(f"policy not usable: {r}")
            if time.perf_counter() - t0 > timeout:
                raise SystemExit(f"policy not ready after {timeout} s: {h}, {r}")
            time.sleep(1.0)  # main.rs POLICY_POLL_PERIOD

    def run_episode(self, ep_index: int) -> Report:
        a = self.a
        rep = Report()
        start_pose = np.array(START_POSE) + np.array([self.rng.uniform(-a.start_jitter, a.start_jitter) for _ in range(6)])
        block_at = None
        if a.block_joint is not None:
            block_at = start_pose[a.block_joint] + a.block_offset
        arm = SimArm(start_pose, tau=a.tau, vmax=a.vmax, block_joint=a.block_joint, block_at=block_at, noise=a.joint_noise)
        arm.advance()
        self.arm = arm
        self.episode_id = str(int(time.time() * 1000))  # episode.rs: ms since epoch
        self.started = time.perf_counter()
        self.q_cmd = arm.measured()[0]  # episode.rs step_loop: q_cmd = measured_arm()
        self.steps = 0
        self.frame_i = 0
        self.trace = [] if a.trace else None
        next_start = time.perf_counter() + STEP_S
        try:
            while self.steps < a.steps:
                actions = self.act(rep)
                now = time.perf_counter()
                if now > next_start:
                    rep.late += 1
                    start = now
                else:
                    start = next_start
                remaining = a.steps - self.steps
                actions = actions[:remaining]
                rep.chunk_sizes[len(actions)] = rep.chunk_sizes.get(len(actions), 0) + 1
                targets, q = [], self.q_cmd.copy()
                for d, _ in actions:
                    q = q + np.array(d)
                    targets.append(q.copy())
                for i, (_, g) in enumerate(actions):
                    self.sleep_until(start + STEP_S * i)
                    if i == 0:
                        arm.send_steps(targets)
                        self.q_cmd = q
                    arm.grip_cmd = g  # command_finger(finger(g)); opening == 1 - finger/0.695
                    if self.trace is not None:
                        self.trace.append({"step": self.steps, "q_target": targets[i].tolist(), "gripper_cmd": g,
                                           "q_measured": arm.measured()[0].tolist()})
                    self.steps += 1
                next_start = start + STEP_S * len(actions)
            self.sleep_until(next_start)
        except Failed as e:
            rep.outcome, rep.reason = "Failed", str(e)
        rep.steps = self.steps
        rep.duration_s = time.perf_counter() - self.started
        if self.trace is not None:
            Path(a.trace.replace("{ep}", str(ep_index))).write_text(json.dumps(
                {"episode_id": self.episode_id, "start_pose": start_pose.tolist(), "steps": self.trace}))
        return rep

    def check_budget(self):
        if time.perf_counter() - self.started > self.a.budget:
            raise Failed(f"not completed within {self.a.budget:.0f} s")

    def sleep_until(self, deadline: float):
        while True:
            self.check_budget()
            now = time.perf_counter()
            if now >= deadline:
                return
            time.sleep(min(deadline - now, 0.005))

    def observe(self, rep: Report) -> dict:
        q, qd, g = self.arm.measured()
        err = np.abs(self.q_cmd - q)
        j = int(np.argmax(err))
        rep.max_tracking_error = max(rep.max_tracking_error, float(err[j]))
        if err[j] > MAX_TRACKING_ERROR:
            raise Failed(f"joint {j} is {err[j]:.3f} rad from its command")
        pos, quat = palm_pose(q)
        return {"joint_pos": q.tolist(), "joint_vel": qd.tolist(), "gripper": g, "ee_pos": pos, "ee_quat": quat}

    def act(self, rep: Report):
        a = self.a
        while True:
            self.check_budget()
            attempt = time.perf_counter()
            proprio = self.observe(rep)
            img = self.frames_b64[self.frame_i % len(self.frames_b64)]
            self.frame_i += 1
            req = {"episode_id": self.episode_id, "step": self.steps, "task_id": a.task_id,
                   "schema_version": SCHEMA_VERSION, "images": {"top": img}, "proprio": proprio}
            if a.extra_request:
                req.update(json.loads(a.extra_request))
            body = json.dumps(req).encode()
            sent = time.perf_counter()
            try:
                status, headers, data = self.client.request("POST", "/act", body, a.timeout)
                lat = (time.perf_counter() - sent) * 1000
                if a.drop_prob and self.rng.random() < a.drop_prob:
                    raise Transient("injected timeout (reply discarded)")
                if status != 200:
                    raise Invalid(f"HTTP status {status}")
                actions = validate(data, headers, self.episode_id, self.steps)
                if a.dup_prob and self.rng.random() < a.dup_prob:
                    # the same (episode_id, step) again, as after a lost reply: both must be valid
                    st2, h2, d2 = self.client.request("POST", "/act", body, a.timeout)
                    if st2 != 200:
                        raise Invalid(f"HTTP status {st2} on a repeated step")
                    actions2 = validate(d2, h2, self.episode_id, self.steps)
                    rep.dup_checks += 1
                    if actions2 != actions:
                        rep.dup_mismatch += 1
                    actions, data = actions2, d2
                rep.latencies_ms.append(lat)
                try:
                    dbg = json.loads(data).get("_rc")
                    if dbg:
                        rep.server_handle_ms.append(dbg.get("handle_ms", 0.0))
                        for s in dbg.get("src", []):
                            rep.srcs[s] = rep.srcs.get(s, 0) + 1
                except Exception:
                    pass
                return actions
            except Transient as e:
                if "timeout" in str(e).lower() or "Timeout" in str(e):
                    rep.timeouts += 1
                else:
                    rep.conn_errors += 1
                rep.retries += 1
                self.sleep_until(attempt + MIN_RETRY_INTERVAL_S)
            except Invalid as e:
                raise Failed(f"step {self.steps}: invalid reply: {e}") from None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--task-id", default="bench_test_v0")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--budget", type=float, default=BUDGET_S)
    p.add_argument("--timeout", type=float, default=ACT_TIMEOUT_S, help="global /act timeout, s")
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--frames-dir", help="folder of images (resized to 640x480)")
    p.add_argument("--video", help="video file (e.g. a LeRobot dataset mp4), resized to 640x480")
    p.add_argument("--video-stride", type=int, default=1)
    p.add_argument("--tau", type=float, default=0.03, help="arm lag time constant, s")
    p.add_argument("--vmax", type=float, default=2.5, help="arm joint speed limit, rad/s")
    p.add_argument("--joint-noise", type=float, default=0.0)
    p.add_argument("--start-jitter", type=float, default=0.0, help="rad, uniform per joint around START_POSE")
    p.add_argument("--block-joint", type=int, default=None, help="obstacle: this joint cannot pass start+offset")
    p.add_argument("--block-offset", type=float, default=0.1)
    p.add_argument("--dup-prob", type=float, default=0.0, help="send a step twice with this probability")
    p.add_argument("--drop-prob", type=float, default=0.0, help="discard a reply as if timed out")
    p.add_argument("--extra-request", default=None, help="JSON merged into every request (sim-variant fields)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", help="write the reports here")
    p.add_argument("--trace", help="write per-step command/measured joints here ({ep} -> episode index)")
    args = p.parse_args()

    r = Runner(args)
    r.wait_ready(args.ready_timeout)
    reports = []
    for i in range(args.episodes):
        rep = r.run_episode(i)
        s = rep.summary()
        reports.append(s)
        print(json.dumps(s), flush=True)
        if i + 1 < args.episodes:
            h, rd = r.status()  # the runner polls between episodes
            if rd != "ready":
                print(f"policy {rd} between episodes", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=1))
    ok = all(s["outcome"] == "Completed" for s in reports)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
