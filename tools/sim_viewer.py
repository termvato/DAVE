"""Drive the organisers' simulator by hand in a browser: three live cameras, the three goal views, keyboard jogging.

Starts the engine from the contestant pack (if it is not already running), serves a page on http://127.0.0.1:8100
and turns key presses into joint_delta chunks, the same actions a policy sends. Cartesian jogging uses the engine's
own robot model (damped least-squares on the palm Jacobian). The engine API stays on :8090 for scripts.

Run from the repo root (first run installs MuJoCo into the pack's engine/.venv):
  uv run --project reality-check-contestant-pack/reality-check-practice/engine python tools/sim_viewer.py
Options: --engine URL (use an engine that is already running, e.g. one hosted elsewhere), --host, --port,
--gl egl|osmesa. To run all of it on Modal and only open a browser tab locally, see tools/modal_sim_viewer.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[1] / "reality-check-contestant-pack/reality-check-practice/engine"
sys.path.insert(0, str(ENGINE_DIR))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from rc_engine import embodiment as E  # noqa: E402

MAX_DELTA = 0.05  # rad per 50 ms step, the engine's clamp
ROOMS = ("", "real_cell", "workshop", "office", "industrial_bay")


class Arm:
    """The engine's arm model, used only for the palm Jacobian."""

    def __init__(self) -> None:
        self.m = E.robot_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(E.GRIPPERFRAME).id
        self.base = self.m.body("base_link").id
        self.qadr = [int(self.m.jnt_qposadr[self.m.joint(j).id]) for j in E.ARM_JOINTS]
        self.dofs = [int(self.m.jnt_dofadr[self.m.joint(j).id]) for j in E.ARM_JOINTS]

    def dq(self, q: list[float], lin: list[float], rot: list[float]) -> np.ndarray:
        """Joint change that moves the palm by `lin` metres and turns it by `rot` radians, in the base frame."""
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
        rb = self.d.xmat[self.base].reshape(3, 3)
        jac = np.vstack([rb.T @ jp[:, self.dofs], rb.T @ jr[:, self.dofs]])
        target = np.array([*lin, *rot], dtype=float)
        return jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), target)


class Session:
    def __init__(self, engine: str) -> None:
        self.engine, self.arm = engine.rstrip("/"), Arm()
        self.episode: str | None = None
        self.q = list(E.HOME_Q)
        self.gripper = 1.0

    def call(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.engine + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            return json.loads(e.read() or b"{}") or {"error": {"message": f"HTTP {e.code}"}}

    def view(self, r: dict, with_goal: bool) -> dict:
        if "error" in r:
            return {"error": r["error"].get("message", str(r["error"]))}
        obs = r["observation"]
        cmd = (r.get("simulator_state") or {}).get("q_cmd")
        self.q = list(cmd) if cmd else list(obs["proprio"]["joint_pos"])
        out = {k: r.get(k) for k in ("step", "done", "success", "score", "quality", "quality_limit")}
        out.update(instruction=obs.get("instruction"), images=obs["images"], proprio=obs["proprio"],
                   gripper_cmd=self.gripper, limits=(r.get("info") or {}).get("speed_scaled"))
        if with_goal:
            out["goal"] = obs.get("goal")
        return out

    def reset(self, body: dict) -> dict:
        req = {"task_id": body["task_id"], "seed": int(body.get("seed", 0))}
        if body.get("room"):
            req["options"] = {"room": body["room"]}
        r = self.call("/reset", req)
        if "error" not in r:
            self.episode, self.gripper = r["episode_id"], 1.0
        return self.view(r, True)

    def jog(self, body: dict) -> dict:
        if self.episode is None:
            return {"error": "press Reset first"}
        if "gripper" in body:
            self.gripper = float(min(1.0, max(0.0, body["gripper"])))
        if any(body.get("lin", [])) or any(body.get("rot", [])):
            total = self.arm.dq(self.q, body.get("lin", [0, 0, 0]), body.get("rot", [0, 0, 0]))
        else:
            total = np.array(body.get("joints", [0.0] * 6), dtype=float)
        n = int(min(16, max(int(body.get("hold", 1)), np.ceil(np.abs(total).max() / MAX_DELTA))))
        step = np.clip(total / n, -MAX_DELTA, MAX_DELTA)
        actions = [{"type": "joint_delta", "values": [float(x) for x in step], "gripper": self.gripper}] * n
        r = self.call("/step", {"episode_id": self.episode, "action": {"type": "action_chunk", "actions": actions}})
        return self.view(r, False)


PAGE = r"""<!doctype html><meta charset=utf-8><title>DAVE sim viewer</title>
<style>
body{font:14px system-ui,sans-serif;margin:12px;background:#15171a;color:#e6e6e6}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:6px 0}
figure{margin:0}figcaption{color:#9aa;font-size:12px}img{width:400px;height:225px;background:#000;display:block}
button,select,input{font:inherit;background:#262a30;color:#e6e6e6;border:1px solid #444;border-radius:4px;padding:4px 8px}
input{width:70px}kbd{background:#262a30;border:1px solid #555;border-radius:3px;padding:0 4px}
#status{font-weight:600}.ok{color:#6fd08c}.bad{color:#ff8a80}pre{margin:0;color:#9aa}
</style>
<div class=row>
 task <select id=task></select> seed <input id=seed type=number value=0 min=0>
 room <select id=room></select> <button id=reset>Reset (Enter)</button>
 step size <select id=size><option value=0.005>5 mm</option><option value=0.02 selected>2 cm</option><option value=0.05>5 cm</option></select>
 <span id=status>loading</span>
</div>
<div class=row><b id=instr></b></div>
<div class=row id=live></div><div class=row id=goal></div>
<div class=row><pre id=info></pre></div>
<div class=row>
 <span><kbd>W</kbd>/<kbd>S</kbd> away/toward robot</span><span><kbd>A</kbd>/<kbd>D</kbd> left/right</span>
 <span><kbd>R</kbd>/<kbd>F</kbd> up/down</span><span><kbd>Q</kbd>/<kbd>E</kbd> turn gripper</span>
 <span><kbd>Z</kbd>/<kbd>X</kbd> tilt</span><span><kbd>Space</kbd> open/close gripper</span>
 <span><kbd>1</kbd>-<kbd>6</kbd> joint + (<kbd>Shift</kbd> for -)</span><span><kbd>H</kbd> hold 10 steps</span>
</div>
<script>
const $=id=>document.getElementById(id), cams=["wrist","left","right"];
for(const [row,pre] of [["live",""],["goal","goal "]]) for(const c of cams)
  $(row).insertAdjacentHTML("beforeend",`<figure><img id=${row}_${c}><figcaption>${pre}${c}</figcaption></figure>`);
let busy=false, grip=1;
async function api(path,body){
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});
  return r.json();
}
function show(v){
  if(v.error){$("status").textContent=v.error;$("status").className="bad";return}
  for(const c of cams){$("live_"+c).src="data:image/jpeg;base64,"+v.images[c]; if(v.goal)$("goal_"+c).src="data:image/jpeg;base64,"+v.goal[c]}
  if(v.instruction)$("instr").textContent=v.instruction;
  grip=v.gripper_cmd;
  const p=v.proprio, f=a=>a.map(x=>x.toFixed(3)).join(" ");
  $("status").textContent=`step ${v.step}/1200 (${(v.step/20).toFixed(1)} s)`+(v.done?(v.success?"  SUCCESS":"  ended"):"");
  $("status").className=v.done?(v.success?"ok":"bad"):"";
  $("info").textContent=`joints ${f(p.joint_pos)}\npalm xyz ${f(p.ee_pos)}   gripper ${p.gripper.toFixed(2)} (command ${grip})\n`+
    `score ${v.score??"-"}  precision ${v.quality??"-"}  limited by ${v.quality_limit??"-"}  clamps ${JSON.stringify(v.limits??{})}`;
}
async function reset(){busy=true;$("status").textContent="resetting";show(await api("/api/reset",{task_id:$("task").value,seed:+$("seed").value,room:$("room").value}));busy=false}
async function jog(body){if(busy)return;busy=true;show(await api("/api/jog",body));busy=false}
$("reset").onclick=reset;
document.addEventListener("keydown",e=>{
  if(e.target.tagName==="INPUT"||e.ctrlKey||e.metaKey)return;
  const s=+$("size").value, a=s*4, k=e.key.toLowerCase();
  const lin={w:[s,0,0],s:[-s,0,0],a:[0,s,0],d:[0,-s,0],r:[0,0,s],f:[0,0,-s]}[k];
  const rot={q:[0,0,a],e:[0,0,-a],z:[0,a,0],x:[0,-a,0]}[k];
  if(lin)jog({lin}); else if(rot)jog({rot});
  else if(k===" ")jog({gripper:grip>0.5?0:1,hold:12});
  else if(k==="h")jog({hold:10});
  else if(k==="enter")reset();
  else if("123456".includes(e.code.slice(-1))&&e.code.startsWith("Digit")){const j=[0,0,0,0,0,0];j[+e.code.slice(-1)-1]=(e.shiftKey?-1:1)*a;jog({joints:j})}
  else return;
  e.preventDefault();
});
(async()=>{
  const m=await api("/api/meta");
  for(const t of m.tasks)$("task").add(new Option(t,t));
  for(const r of m.rooms)$("room").add(new Option(r||"by seed",r));
  await reset();
})();
</script>"""


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep connections open: every reply carries Content-Length

        def log_message(self, *a) -> None:
            pass

        def _send(self, body: bytes, ctype: str = "application/json", status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                return self._send(PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/meta":
                tasks = session.call("/readyz").get("tasks", [])
                return self._send(json.dumps({"tasks": tasks, "rooms": ROOMS}).encode())
            self._send(b"{}", status=404)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            try:
                out = session.reset(body) if self.path == "/api/reset" else session.jog(body)
            except Exception as exc:  # noqa: BLE001 - show the problem in the page instead of dropping the request
                out = {"error": repr(exc)}
            self._send(json.dumps(out).encode())

    return Handler


def ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/readyz", timeout=2) as r:
            return bool(json.load(r).get("ready"))
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="http://127.0.0.1:8090")
    ap.add_argument("--host", default="127.0.0.1", help="address to serve the page on (0.0.0.0 inside a container)")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--gl", default=os.environ.get("MUJOCO_GL", "egl"), help="renderer for an engine started here")
    ap.add_argument("--jpeg-quality", type=int, default=90,
                    help="image quality of an engine started here (90 = what a policy sees; lower loads faster)")
    a = ap.parse_args()
    proc = None
    if not ready(a.engine):
        if not a.engine.startswith(("http://127.0.0.1", "http://localhost")):
            raise SystemExit(f"engine at {a.engine} is not answering")
        port = a.engine.rsplit(":", 1)[1]
        print(f"starting the engine on port {port} (MUJOCO_GL={a.gl})", flush=True)
        proc = subprocess.Popen([sys.executable, "-m", "rc_engine", "--port", port, "--jpeg-quality", str(a.jpeg_quality)],
                                cwd=ENGINE_DIR,
                                env={**os.environ, "MUJOCO_GL": a.gl})
        for _ in range(120):
            if ready(a.engine) or proc.poll() is not None:
                break
            time.sleep(1)
        if not ready(a.engine):
            raise SystemExit("the engine did not start; try --gl osmesa (software rendering, slower)")
    server = ThreadingHTTPServer((a.host, a.port), make_handler(Session(a.engine)))
    print(f"open http://{a.host}:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()
