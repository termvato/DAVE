#!/usr/bin/env python3
"""Tests for act_server.py and contract_tester.py.

  env -u PYTHONPATH .venv/bin/python test_act_server.py unit         # seconds
  env -u PYTHONPATH .venv/bin/python test_act_server.py integration  # ~6 min, full 600-step episodes
  env -u PYTHONPATH .venv/bin/python test_act_server.py lerobot      # SmolVLA base on CPU, shapes only
Results of the integration matrix go to test_results/act_matrix.json.
"""

from __future__ import annotations

import base64
import copy
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import act_server as srv  # noqa: E402
import contract_tester as ct  # noqa: E402

PY = sys.executable
OUT = HERE / "test_results"


# ------------------------------------------------------------------ helpers
def jpeg_b64(h=480, w=640) -> str:
    import cv2

    img = np.full((h, w, 3), 127, np.uint8)
    return base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()


IMG = None


def request(ep="ep", step=0, q=None, **extra) -> dict:
    global IMG
    IMG = IMG or jpeg_b64()
    q = list(ct.START_POSE) if q is None else list(q)
    r = {"episode_id": ep, "step": step, "task_id": "t", "schema_version": 2, "images": {"top": IMG},
         "proprio": {"joint_pos": q, "joint_vel": [0.0] * 6, "gripper": 1.0, "ee_pos": [0.4, 0, 0.2],
                     "ee_quat": [1, 0, 0, 0]}}
    r.update(extra)
    return r


def app_with(policy, **cfg) -> srv.ActServer:
    a = srv.ActServer(policy, srv.ServerConfig(**cfg), srv.load_adapter(None))
    a.ready = True
    return a


def call(app, req) -> tuple[bytes, dict, list]:
    status, obj, headers, data = app.handle_act(req)
    assert status == 200, (status, obj)
    if data is None:
        data = json.dumps(obj).encode()
    acts = ct.validate(data, {k.lower(): v for k, v in headers.items()}, req["episode_id"], req["step"])
    return data, headers, acts


class FailingPolicy(srv.Policy):
    name = "failing"

    def predict_chunk(self, obs):
        raise RuntimeError("boom")


class NanPolicy(srv.Policy):
    name = "nan"

    def predict_chunk(self, obs):
        t = np.full((50, 6), np.nan)
        return srv.Chunk(t, np.full(50, np.nan))


class ConstPolicy(srv.Policy):
    def __init__(self, target, grip):
        self.target, self.grip = np.asarray(target, float), np.asarray(grip, float)

    def predict_chunk(self, obs):
        return srv.Chunk(np.repeat(self.target[None], len(self.grip), 0), self.grip.copy())


# ------------------------------------------------------------------ validator parity (wire.rs tests)
def _delta(g):
    return {"type": "joint_delta", "values": [0.05, -0.05, 0.0, 0.01, 0.0, 0.0], "gripper": g}


def _chunk(n):
    return {"type": "action_chunk", "chunk_len": n, "actions": [_delta(0.5) for _ in range(n)]}


def _without(o, k):
    o = copy.deepcopy(o)
    o.pop(k, None)
    return o


WIRE_CASES = [  # (name, edit(reply, headers), expect ok?, expected count)  -- wire.rs:251-292
    ("joint delta", lambda r, h: None, True, 1),
    ("chunk", lambda r, h: r.__setitem__("action", _chunk(3)), True, 3),
    ("chunk of 16", lambda r, h: r.__setitem__("action", _chunk(16)), True, 16),
    ("chunk without chunk_len", lambda r, h: r.__setitem__("action", _without(_chunk(2), "chunk_len")), True, 2),
    ("underscore at top", lambda r, h: r.__setitem__("_debug", {"anything": 1}), True, 1),
    ("underscore in action", lambda r, h: r["action"].__setitem__("_debug", "x"), True, 1),
    ("underscore in chunk action", lambda r, h: (r.__setitem__("action", _chunk(2)), r["action"]["actions"][1].__setitem__("_debug", None)), True, 2),
    ("delta above range", lambda r, h: r["action"]["values"].__setitem__(0, 0.051), False, 0),
    ("delta below range", lambda r, h: r["action"]["values"].__setitem__(5, -0.051), False, 0),
    ("gripper above range", lambda r, h: r["action"].__setitem__("gripper", 1.01), False, 0),
    ("gripper below range", lambda r, h: r["action"].__setitem__("gripper", -0.01), False, 0),
    ("chunk delta out of range", lambda r, h: (r.__setitem__("action", _chunk(2)), r["action"]["actions"][1]["values"].__setitem__(2, 0.06)), False, 0),
    ("five values", lambda r, h: r["action"].__setitem__("values", [0.0] * 5), False, 0),
    ("seven values", lambda r, h: r["action"].__setitem__("values", [0.0] * 7), False, 0),
    ("null value", lambda r, h: r["action"]["values"].__setitem__(0, None), False, 0),
    ("string value", lambda r, h: r["action"]["values"].__setitem__(0, "0.0"), False, 0),
    ("missing gripper", lambda r, h: r.__setitem__("action", _without(_delta(1.0), "gripper")), False, 0),
    ("missing values", lambda r, h: r.__setitem__("action", _without(_delta(1.0), "values")), False, 0),
    ("unknown at top", lambda r, h: r.__setitem__("extra", 1), False, 0),
    ("unknown in action", lambda r, h: r["action"].__setitem__("speed", 1), False, 0),
    ("unknown in chunk action", lambda r, h: (r.__setitem__("action", _chunk(2)), r["action"]["actions"][0].__setitem__("x", 1)), False, 0),
    ("unknown action type", lambda r, h: r["action"].__setitem__("type", "cartesian"), False, 0),
    ("chunk in a chunk", lambda r, h: (r.__setitem__("action", _chunk(1)), r["action"]["actions"].__setitem__(0, _chunk(1))), False, 0),
    ("empty chunk", lambda r, h: r.__setitem__("action", _chunk(0)), False, 0),
    ("chunk of 17", lambda r, h: r.__setitem__("action", _chunk(17)), False, 0),
    ("wrong chunk_len", lambda r, h: (r.__setitem__("action", _chunk(3)), r["action"].__setitem__("chunk_len", 2)), False, 0),
    ("wrong episode_id", lambda r, h: r.__setitem__("episode_id", "other"), False, 0),
    ("wrong step", lambda r, h: r.__setitem__("step", 8), False, 0),
    ("wrong episode header", lambda r, h: h.__setitem__("x-rc-episode-id", "other"), False, 0),
    ("wrong step header", lambda r, h: h.__setitem__("x-rc-step", "8"), False, 0),
    ("missing step header", lambda r, h: h.pop("x-rc-step"), False, 0),
]


def test_validator_parity():
    for name, edit, ok, n in WIRE_CASES:
        r = {"episode_id": "ep", "step": 7, "action": _delta(1.0)}
        h = {"x-rc-episode-id": "ep", "x-rc-step": "7"}
        edit(r, h)
        try:
            acts = ct.validate(json.dumps(r).encode(), h, "ep", 7)
            assert ok and len(acts) == n, f"{name}: accepted {len(acts)} but expected {'ok' if ok else 'error'}"
        except ct.Invalid as e:
            assert not ok, f"{name}: rejected ({e}) but wire.rs accepts it"
    body = b'{"episode_id": "ep", "step": 7, "action": {"type": "joint_delta", "values": [1e400, 0, 0, 0, 0, 0], "gripper": 1}}'
    try:
        ct.validate(body, {"x-rc-episode-id": "ep", "x-rc-step": "7"}, "ep", 7)
        raise AssertionError("1e400 accepted")
    except ct.Invalid:
        pass
    print(f"validator parity: {len(WIRE_CASES) + 1} wire.rs cases agree")


# ------------------------------------------------------------------ server unit tests
def test_retry_identical_and_unknown_fields():
    app = app_with(srv.DummyPolicy())
    r = request(step=0, extra_top=1, _x=2)
    r["proprio"]["new_sensor"] = [1, 2, 3]
    r["images"]["depth"] = "abc"
    d1, h1, a1 = call(app, r)
    d2, h2, a2 = call(app, r)
    assert d1 == d2 and h1 == h2, "retry must return identical bytes"
    assert h1 == {"X-RC-Episode-Id": "ep", "X-RC-Step": "0"}
    _, _, a3 = call(app, request(step=1))
    assert app.ep.counts["cached"] == 1


def test_clip_and_cap():
    q0 = np.array(ct.START_POSE)
    app = app_with(ConstPolicy(q0 + np.array([1.0, -1.0, 0.3, 0, 0, 0]), np.ones(50)))
    q_cmd = q0.copy()
    for step in range(30):  # measured stays at q0 (arm blocked): command must stay within the cap
        _, _, acts = call(app, request(step=step, q=q0))
        for d, g in acts:
            assert max(abs(x) for x in d) <= 0.05
            q_cmd = q_cmd + np.array(d)
        assert np.abs(q_cmd - q0).max() <= 0.2 + 1e-9, np.abs(q_cmd - q0).max()
    assert np.allclose(q_cmd, app.ep.q_cmd)
    assert abs(q_cmd[0] - q0[0] - 0.2) < 1e-6 and abs(q_cmd[2] - q0[2] - 0.2) < 1e-6


def test_cap_pulls_back():
    """If the command is already beyond the cap (arm pushed away), the command moves back."""
    q0 = np.array(ct.START_POSE)
    app = app_with(ConstPolicy(q0, np.ones(50)))
    call(app, request(step=0, q=q0))
    _, _, acts = call(app, request(step=1, q=q0 + 0.3))  # measured jumps 0.3 away
    d = np.array(acts[0][0])
    assert (d > 0).all() and np.abs(d).max() <= 0.05


def test_absolute_tracking_exact():
    """Targets within reach are reproduced exactly by the cumulative deltas."""
    q0 = np.array(ct.START_POSE)
    traj = q0 + 0.02 * np.sin(np.arange(200)[:, None] / 10 + np.arange(6)[None])
    path = OUT / "unit_traj.npy"
    OUT.mkdir(exist_ok=True)
    np.save(path, np.concatenate([traj, np.ones((200, 1))], 1))
    pol = srv.ReplayPolicy(str(path), relative=False, horizon=50)
    app = app_with(pol, execute_n=10)
    q = q0.copy()
    for step in range(150):
        _, _, acts = call(app, request(step=step, q=q))
        q = q + np.array(acts[0][0])
        assert np.abs(q - traj[step]).max() < 1e-5 + 0.02 * (step == 0), (step, np.abs(q - traj[step]).max())


def test_nan_and_failing_policy_hold():
    for pol in (NanPolicy(), FailingPolicy()):
        app = app_with(pol)
        for step in range(5):
            _, _, acts = call(app, request(step=step))
            assert acts[0][0] == [0.0] * 6 and acts[0][1] == 1.0


def test_new_episode_resets():
    q0 = np.array(ct.START_POSE)
    app = app_with(srv.DummyPolicy(mode="reach"))
    for s in range(5):
        call(app, request(ep="a", step=s, q=q0))
    assert not np.allclose(app.ep.q_cmd, q0)
    q1 = q0 + 0.1
    call(app, request(ep="b", step=0, q=q1))
    assert app.ep.episode_id == "b" and np.allclose(app.ep.q_start, q1)


def test_chunk_reply():
    app = app_with(srv.DummyPolicy(), reply_chunk=16, execute_n=8)
    data, _, acts = call(app, request(step=0))
    assert len(acts) == 16 and json.loads(data)["action"]["chunk_len"] == 16
    _, _, acts = call(app, request(step=16))
    assert 1 <= len(acts) <= 16
    app2 = app_with(srv.DummyPolicy(horizon=5), reply_chunk=16)
    _, _, acts = call(app2, request(step=0))
    assert len(acts) == 5  # never more than the chunk covers


def test_gripper_hysteresis():
    seq = np.array([1, 0.5, 0.39, 0.5, 0.59, 0.61, 0.45, 0.2])
    app = app_with(ConstPolicy(ct.START_POSE, seq), gripper_hysteresis=True, reply_chunk=8)
    _, _, acts = call(app, request(step=0))
    assert [g for _, g in acts] == [1, 1, 0, 0, 0, 1, 1, 0], [g for _, g in acts]


def test_sim_variant_adapter():
    r = request(step=3, instruction="put the bolt in the left hole")
    r["images"] = {"wrist": IMG, "left": IMG, "right": IMG}
    r["goal_image"] = IMG
    obs = srv.Observation(r, srv.load_adapter(None))
    assert obs.instruction.startswith("put") and set(obs.image_names) >= {"wrist", "left", "right", "goal"}
    assert obs.image("goal").shape == (480, 640, 3)
    custom = srv.load_adapter(json.dumps({"joint_pos": "obs.qpos", "instruction": "lang", "images": {"top": "obs.cams.hand"}}))
    r2 = {"episode_id": "e", "step": 0, "lang": "x", "obs": {"qpos": list(range(7)), "cams": {"hand": IMG}}}
    o2 = srv.Observation(r2, custom)
    assert o2.joint_pos.tolist() == [0, 1, 2, 3, 4, 5] and o2.state_extra.tolist() == [6] and o2.instruction == "x"
    assert o2.image("top").shape == (480, 640, 3)
    app = app_with(srv.DummyPolicy())
    call(app, r)


def test_missing_ids_400():
    app = app_with(srv.DummyPolicy())
    st, *_ = app.handle_act({"proprio": {"joint_pos": [0] * 6}})
    assert st == 400


def run_unit():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t0 = time.perf_counter()
        t()
        print(f"PASS {t.__name__} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    print(f"{len(tests)} unit tests passed")


# ------------------------------------------------------------------ integration matrix
def wait_ready(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + "/readyz", timeout=1) as r:
                if json.loads(r.read())["ready"]:
                    return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("server not ready")


def run_case(name, server_args, tester_args, port, expect_ok=True):
    url = f"http://127.0.0.1:{port}"
    OUT.mkdir(exist_ok=True)
    log = open(OUT / f"server_{name}.log", "w")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    sp = subprocess.Popen([PY, str(HERE / "act_server.py"), "--port", str(port), "--debug-fields", *server_args],
                          stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(url)
        res = subprocess.run([PY, str(HERE / "contract_tester.py"), "--url", url, "--json", str(OUT / f"tester_{name}.json"), *tester_args],
                             capture_output=True, text=True, env=env, timeout=600)
        reports = json.loads((OUT / f"tester_{name}.json").read_text())
        with urllib.request.urlopen(url + "/stats", timeout=2) as r:
            stats = json.loads(r.read())
    finally:
        sp.terminate()
        sp.wait(timeout=10)
        log.close()
    ok = all(r["outcome"] == "Completed" for r in reports)
    verdict = "PASS" if ok == expect_ok else "FAIL"
    lat = [r["latency_ms"] for r in reports]
    print(f"{verdict} {name}: outcome {[r['outcome'] for r in reports]} {[r['reason'] for r in reports if r['reason']]} "
          f"latency p50 {[l['p50'] for l in lat]} p99 {[l['p99'] for l in lat]} max {[l['max'] for l in lat]} ms, "
          f"late {[r['late'] for r in reports]}, retries {[r['retries'] for r in reports]}, "
          f"track_err {[r['max_tracking_error'] for r in reports]}, chunks {[r['chunk_sizes'] for r in reports]}, "
          f"srcs {[r['action_sources'] for r in reports]}, infer {stats['infer_ms']}", flush=True)
    return {"name": name, "server_args": server_args, "tester_args": tester_args, "expect_ok": expect_ok,
            "verdict": verdict, "reports": reports, "server_stats": stats}


def make_replay_files():
    """A smooth pick-like joint trajectory (organisers' recording format) for the replay tests."""
    OUT.mkdir(exist_ok=True)
    q0 = np.array(ct.START_POSE)
    n = 560
    t = np.arange(n) / 20.0
    s = 0.5 - 0.5 * np.cos(np.pi * np.clip(t / 8.0, 0, 1))  # 0 -> 1 over 8 s, then back
    back = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - 16) / 8.0, 0, 1))
    u = s - back
    offs = np.array([0.5, -0.3, 0.4, -0.3, 0.3, 0.8])
    q = q0[None] + u[:, None] * offs[None]
    g = np.where((t > 8.5) & (t < 16), 0.0, 1.0)
    steps = [{"step": i, "t": float(t[i]), "images": {"top": ""}, "proprio": {"joint_pos": q[i].tolist(), "joint_vel": [0] * 6,
              "gripper": float(g[i]), "ee_pos": [0, 0, 0], "ee_quat": [1, 0, 0, 0]}, "gripper_command": float(g[i])} for i in range(n)]
    rec = {"episode_id": "synthetic", "task_id": "replay_test", "schema_version": 2, "step_s": 0.05, "steps": steps}
    p = OUT / "replay_recording.json"
    p.write_text(json.dumps(rec))
    return p, q


def run_integration():
    rec_path, rec_q = make_replay_files()
    full = []  # default 600 steps, 45 s budget
    cases = [
        ("dummy_single", ["--policy", "dummy"], full),
        ("dummy_chunk8", ["--policy", "dummy", "--reply-chunk", "8", "--execute-n", "8"], full),
        ("replay_single", ["--policy", "replay", "--replay", str(rec_path)], full + ["--trace", str(OUT / "trace_replay_single.json")]),
        ("replay_chunk10", ["--policy", "replay", "--replay", str(rec_path), "--reply-chunk", "10", "--execute-n", "10"], full + ["--trace", str(OUT / "trace_replay_chunk10.json")]),
        ("slow300_sleep_single", ["--policy", "dummy", "--slow-ms", "300", "--execute-n", "10"], full),
        ("slow300_busy_single", ["--policy", "dummy", "--slow-ms", "300", "--slow-busy", "--execute-n", "10"], full),
        ("slow300_busy_chunk8", ["--policy", "replay", "--replay", str(rec_path), "--slow-ms", "300", "--slow-busy", "--reply-chunk", "8", "--execute-n", "8"], full + ["--trace", str(OUT / "trace_slow_chunk8.json")]),
        ("retries_dup_drop", ["--policy", "dummy", "--slow-ms", "150"], full + ["--dup-prob", "0.1", "--drop-prob", "0.05"]),
        ("multi_episode", ["--policy", "replay", "--replay", str(rec_path), "--slow-ms", "120"], ["--episodes", "3", "--steps", "200", "--start-jitter", "0.05"]),
        ("blocked_with_cap", ["--policy", "dummy", "--dummy-mode", "reach"], ["--steps", "200", "--block-joint", "0", "--block-offset", "0.1"]),
    ]
    results = []
    port = 8100
    for name, sargs, targs in cases:
        results.append(run_case(name, sargs, targs, port))
        port += 1
    results.append(run_case("blocked_no_cap_expect_fail", ["--policy", "dummy", "--dummy-mode", "reach", "--unsafe-no-cap"],
                            ["--steps", "200", "--block-joint", "0", "--block-offset", "0.1"], port, expect_ok=False))
    # replay fidelity: commanded joints vs the recording (relative replay starts at START_POSE)
    for tr in ("trace_replay_single", "trace_replay_chunk10", "trace_slow_chunk8"):
        d = json.loads((OUT / f"{tr}.json").read_text())
        q_t = np.array([s["q_target"] for s in d["steps"]])
        q_m = np.array([s["q_measured"] for s in d["steps"]])
        ref = rec_q - rec_q[0] + np.array(d["start_pose"])
        n = min(len(ref), len(q_t))
        lag = np.argmin([np.abs(q_t[k:n] - ref[: n - k]).max() for k in range(0, 15)])
        err = np.abs(q_t[lag:n] - ref[: n - lag]).max()
        final = np.abs(q_t[-1] - ref[-1]).max()
        msg = f"{tr}: command follows the recording with a delay of {lag} steps, max error {err:.4f} rad after it, final error {final:.4f} rad, max |cmd-measured| {np.abs(q_t - q_m).max():.3f}"
        print(msg)
        results.append({"name": tr + "_fidelity", "lag_steps": int(lag), "max_err": float(err), "final_err": float(final)})
    (OUT / "act_matrix.json").write_text(json.dumps(results, indent=1))
    bad = [r["name"] for r in results if r.get("verdict") == "FAIL"]
    print("integration:", "ALL PASS" if not bad else f"FAILED {bad}")


# ------------------------------------------------------------------ LeRobot (CPU, shapes only)
def run_lerobot(checkpoint="lerobot/smolvla_base"):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    pol = srv.LeRobotPolicy(checkpoint, device="cpu", camera_map={"observation.images.camera1": "top"},
                            missing_camera="top", gripper_index=None, instruction="pick up the bolt")
    t0 = time.perf_counter()
    pol.load()
    print(f"loaded {checkpoint} in {time.perf_counter() - t0:.1f} s; image keys {pol.image_keys}, state dim {pol.state_dim}, horizon {pol.horizon}")
    app = app_with(pol)
    obs = srv.Observation(request(step=0), app.adapter, q_cmd=np.array(ct.START_POSE), q_start=np.array(ct.START_POSE))
    times = []
    for i in range(3):
        pol.reset()
        t0 = time.perf_counter()
        ch = srv.ActServer._check_chunk(pol.predict_chunk(obs))
        times.append(time.perf_counter() - t0)
    print(f"chunk targets {ch.targets.shape} {ch.targets.dtype}, gripper {ch.gripper.shape} (NaN = no gripper output: {np.isnan(ch.gripper).all()}), "
          f"finite {np.isfinite(ch.targets).all()}, CPU latency {[round(t, 2) for t in times]} s")
    print("first target row:", np.round(ch.targets[0], 3).tolist())
    # through the planner: the reply is valid and capped even though smolvla_base's actions are for another robot
    for step in range(3):
        _, _, acts = call(app, request(step=step))
        print(f"step {step}: reply {len(acts)} action(s), delta {np.round(acts[0][0], 4).tolist()}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "unit"
    {"unit": run_unit, "integration": run_integration, "lerobot": lambda: run_lerobot(*sys.argv[2:3])}[what]()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # the inference daemon thread may be inside torch; a normal exit can abort or hang
