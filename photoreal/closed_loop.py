"""The organisers' engine server with this folder's photoreal renderer as its cameras (closed loop, issue #92).

Started in place of `python -m rc_engine`, same arguments: the engine steps the physics and scores exactly as
before, the organisers' runner and the policy talk to it over the usual HTTP contract, but every picture a policy
gets (the three cameras and the three goal views) is drawn by the viewer page (web/loop.mjs) at the engine's body
poses and delivered as on the real arm: JPEG quality 80, 4:2:2 (camera/codec.py, the --no-h264 path). Pictures are
drawn only when an observation is sent (once per policy call), never for the steps inside an action chunk.

    DAVE_PHOTOREAL='{"hour": 15.75, "real_like": true}' MUJOCO_GL=cgl uv run python closed_loop.py --port 8090

DAVE_PHOTOREAL (JSON), all optional:
  hour, renderer   lighting hour (default 15.75) and renderer (default 2, the fast one; 1 = path tracer)
  real_like        what was measured on the real arm: pictures lag the joint state by one 20 Hz step; the gripper
                   starts at 0.80 open (89 of the 90 real episodes start with a reading of 0.802; the policy's
                   real-arm mode switches on between 0.5 and 0.90 at step 0); the fixture stands at its nominal pose
  gripper          with real_like. "start" (default): the fingers really start at 0.80 and the reading is in the
                   engine's units. The real recordings (capture/rc_dataset, 22,410 frames) show reading = command
                   when at rest (0.40 -> 0.396, 0.53 -> 0.533, 0.64 -> 0.639, 0.80 -> 0.802) and no command above
                   0.80: same units, no scaling. "cap": also never opens past 0.80 (if the real driver refuses
                   more; no recording tells). "scale": reading x 0.80 with fingers fully open (the first
                   assumption, contradicted by the recordings; kept to reproduce the first runs)
  cameras          "real": the calibrated real cameras (measured/cameras.json, the fitted wrist mount);
                   "engine_wrist": the wrist camera on the engine's mount, for a policy in simulator mode. The side
                   cameras stay the real ones either way (the room model has tripods standing at the real poses,
                   40 and 61 mm from the engine's), so turn the policy's side-camera features off for such a run.
                   Default: "real" with real_like, otherwise "engine_wrist"
  lag              steps the pictures are late, 0 to 4 (default 1 with real_like, otherwise 0)
  place            {"part id": [x, y]}: start that part there instead of where the seed puts it (scenario runs)
  goal             the three goal pictures: "photoreal" (default: the engine's finished state drawn by the viewer),
                   "engine" (MuJoCo's, as in the simulator) or "blank" (black pictures: goal withheld)
  pictures         "engine": keep MuJoCo's pictures and proprio (parity check of this launcher: it must then score
                   what the plain engine scores); default "photoreal"
  out              directory: the pictures of every policy call as <task>_s<seed>/s<step>.jpg (left | right | wrist)
                   and goal.jpg, plus <task>_s<seed>/truth.json (true start positions of the parts)
tracks/beta/vary.py runs in front as usual when DAVE_VARIATION or DAVE_VARIATION_LOG is set.
"""
from __future__ import annotations

import atexit
import base64
import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from export_scene import write_scene  # also puts the pack's engine on sys.path

from rc_engine import schema  # noqa: E402
from rc_engine.tasks import variation  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
CAMS = ("left", "right", "wrist")  # web/loop.mjs order
W, H = 640, 360
REAL_OPEN = 0.80  # gripper command and reading at the start of the real episodes (capture/rc_dataset)
CFG = {"hour": 15.75, "renderer": 2, "real_like": False, "place": {}, "out": None, "pictures": "photoreal",
       "goal": "photoreal", "gripper": "start",
       **json.loads(os.environ.get("DAVE_PHOTOREAL") or "{}")}
CFG.setdefault("cameras", "real" if CFG["real_like"] else "engine_wrist")
CFG.setdefault("lag", 1 if CFG["real_like"] else 0)
BLANK = base64.b64encode((_b := io.BytesIO(), Image.new("RGB", (W, H)).save(_b, "JPEG", quality=80, subsampling=1),
                          _b.getvalue())[2]).decode("ascii")
TIMES = {"draw_s": 0.0, "draws": 0, "load_s": 0.0, "loads": 0}


def post(url: str, data: bytes) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST"), timeout=900) as r:
        return r.read()


class Page:
    """The persistent renderer page (web/loop.mjs)."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(["node", "loop.mjs"], cwd=WEB, stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline().split()
        if line[:1] != ["loop"]:
            raise RuntimeError(f"loop.mjs said {line}")
        self.url = f"http://127.0.0.1:{line[1]}"
        self.scene = WEB / "assets" / f"scene_loop_{os.getpid()}"
        self.loaded = None

    def use(self, env: TabletopEnv) -> None:
        """Load the page on this env's model, unless it is the one already loaded (same task and variant)."""
        key = (env.spec.task_id, env.variant, env.model.ngeom, env.model.nbody)
        if key == self.loaded:
            return
        t0 = time.time()
        env.moving = write_scene(self.scene, env, env.spec.task_id, 0)
        for f in (WEB / "assets/scene").glob("table_*"):  # tape layout and table textures: the same real table
            if not (self.scene / f.name).exists():
                (self.scene / f.name).symlink_to(f)
        (self.scene / "states.json").write_text(json.dumps(
            {"bodies": env.moving, "frames": [[v for b in env.moving for v in (*env.data.xpos[b], *env.data.xquat[b])]]}))
        adapter = post(f"{self.url}/load?scene=./assets/{self.scene.name}/&renderer={CFG['renderer']}"
                       f"&hour={CFG['hour']}&background=1", b"").decode()
        self.loaded = key
        TIMES["load_s"] += time.time() - t0
        TIMES["loads"] += 1
        print(f"[photoreal] page loaded for {key} on {adapter} in {time.time() - t0:.1f} s", flush=True)

    def jpegs(self, state: dict, t: int) -> tuple[dict[str, str], np.ndarray]:
        """The three cameras at these body poses, delivered: {camera: base64 JPEG} and the decoded strip."""
        t0 = time.time()
        px = np.frombuffer(post(f"{self.url}/frames?t={t}", json.dumps(state).encode()), np.uint8).reshape(3, H, W, 4)
        out, strip = {}, []
        for cam, frame in zip(CAMS, px):
            buf = io.BytesIO()  # the real cameras' JPEG: quality 80, 4:2:2 (camera/codec.py jpeg_stage)
            Image.fromarray(frame[..., :3]).save(buf, "JPEG", quality=80, subsampling=1)
            out[cam] = base64.b64encode(buf.getvalue()).decode("ascii")
            strip.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
        TIMES["draw_s"] += time.time() - t0
        TIMES["draws"] += 1
        return out, np.hstack(strip)


def poses(env: TabletopEnv, d) -> dict:
    out = {str(b): [*d.xpos[b].tolist(), *d.xquat[b].tolist()] for b in env.moving}
    if CFG["cameras"] == "engine_wrist":  # camera pose in its parent body's frame, and field of view
        m, c = env.model, env.model.camera("wrist").id
        out["cameras"] = {"wrist": [*m.cam_pos[c].tolist(), *m.cam_quat[c].tolist(), float(m.cam_fovy[c])]}
    return out


def install() -> None:
    """Patch the engine in this process: no MuJoCo pictures, the page's pictures in every observation."""
    page = Page()
    atexit.register(lambda: (print(f"[photoreal] {json.dumps(TIMES)}", flush=True), page.proc.terminate(),
                             shutil.rmtree(page.scene, ignore_errors=True)))
    live: dict = {"env": None, "seed": None, "goal": None, "before": []}
    reset, step, draw_episode, goal_jpeg, proprio, grab = (
        TabletopEnv.reset, TabletopEnv.step, TabletopEnv._draw_episode, schema.GoalSet.jpeg, schema.encode_proprio,
        TabletopEnv._grab)

    def out_dir() -> Path | None:
        if not CFG["out"]:
            return None
        d = Path(CFG["out"]) / f"{live['env'].spec.task_id}_s{live['seed']}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def new_reset(self, seed, options=None):
        raw = reset(self, seed, options)
        live.update(env=self, seed=seed, goal=None, before=[])
        if CFG["real_like"] and CFG["gripper"] != "scale":  # close the fingers to 0.80 before the first reading
            self.data.ctrl[self.grip_act] = self.grip_closed_ctrl + REAL_OPEN * (self.grip_open_ctrl - self.grip_closed_ctrl)
            self._settle(400)
            raw = self._obs()
        page.use(self)
        if out_dir():
            (out_dir() / "truth.json").write_text(json.dumps(
                {n: {"part": tp.part.part_id, "pos": self.part_pose(n)[0].round(4).tolist()} for n, tp in self._parts.items()}))
        return raw

    def new_step(self, action):
        live["before"] = [*live["before"][-3:], poses(self, self.data)]  # states before the reading: what a late picture shows
        if CFG["real_like"] and CFG["gripper"] == "cap":
            action = type(action)(action.values, min(action.gripper, REAL_OPEN))
        return step(self, action)

    def placed(self, *args):
        ep, layout = draw_episode(self, *args)
        for part, (x, y) in CFG["place"].items():
            if part not in layout:  # another task or variant (the engine warms every task up)
                continue
            s = layout[part]
            layout[part] = dataclasses.replace(s, xy=np.array([x, y]), pos=np.array([x, y, s.pos[2]]))
        return ep, layout

    def images(frames, quality):
        env = live["env"]
        state = live["before"][-CFG["lag"]:][0] if CFG["lag"] and live["before"] else poses(env, env.data)
        out, strip = page.jpegs(state, env.step_count)
        if out_dir():
            Image.fromarray(strip).save(out_dir() / f"s{env.step_count:04d}.jpg", quality=92)
        return out

    def goal(self, quality):
        env = live["env"]
        if env is None or self is not env.episode_goal:
            return goal_jpeg(self, quality)  # the task list's nominal goal: nobody plays from it
        if live["goal"] is None:
            if CFG["goal"] == "photoreal":
                live["goal"], strip = page.jpegs(poses(env, env._goal_data), 0)
            else:
                shots = goal_jpeg(self, quality) if CFG["goal"] == "engine" else dict.fromkeys(CAMS, BLANK)
                live["goal"] = shots
                strip = np.hstack([np.asarray(Image.open(io.BytesIO(base64.b64decode(shots[c])))) for c in CAMS])
            if out_dir():
                Image.fromarray(strip).save(out_dir() / "goal.jpg", quality=92)
        return dict(live["goal"])

    def new_proprio(raw):
        if not CFG["real_like"]:
            return proprio(raw)
        return proprio(dataclasses.replace(raw, gripper=raw.gripper * REAL_OPEN) if CFG["gripper"] == "scale" else raw)

    TabletopEnv.reset, TabletopEnv.step = new_reset, new_step
    if CFG["place"]:
        TabletopEnv._draw_episode = placed
    if CFG["pictures"] == "engine":
        return
    # MuJoCo draws only what is still sent: the goal state (goal "engine", the task list), never the live cameras.
    TabletopEnv._grab = lambda self, data, camera, size=(640, 480): (
        np.zeros((size[1], size[0], 3), np.uint8) if data is self.data else grab(self, data, camera, size))
    schema.encode_policy_images, schema.GoalSet.jpeg, schema.encode_proprio = images, goal, new_proprio
    if CFG["real_like"]:
        variation.draw_fixture = lambda *args, **kwargs: None  # the real fixture is at its nominal pose


if __name__ == "__main__":
    if os.environ.get("DAVE_VARIATION") or os.environ.get("DAVE_VARIATION_LOG"):
        sys.path.insert(0, os.environ.get("DAVE_VARY_DIR", str(HERE.parent / "tracks/beta")))
        import vary
        vary.configure(json.loads(os.environ.get("DAVE_VARIATION") or "{}"), os.environ.get("DAVE_VARIATION_LOG"))
    install()
    from rc_engine.__main__ import main
    sys.argv[0] = "rc_engine"
    raise SystemExit(main())
