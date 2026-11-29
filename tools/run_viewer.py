"""Watch a submitted build play an episode, in a browser: live cameras, goal views, score at the end.

Runs inside the judged policy image (see tools/modal_run_viewer.py, which hosts it on Modal). For each run it does
what Track D's evaluator does for one episode: fetches the build (code from the public submit repo at a tag, weights
from the public Hugging Face repo at the same tag), serves it with the image's own loader (rc_runtime, offline,
weights read-only), starts the organisers' engine and plays the episode with the organisers' runner in judged mode.
The runner talks to the engine through a small pass-through on :8091 that keeps every camera frame of the episode
for the page; nothing in the traffic is changed. A run is usually much faster than real time, so the page plays the
stored frames back at a chosen speed, with pause and a slider. It shows smaller JPEGs than the policy gets.

Tasks include the two public ones, Track D's dev packs and the two-nut practice scene.
Enable "record decisions and actions" to download timestamped JSONL after a run.
Frame 0 is the reset. Each later frame shows the result of the preceding control step.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PK = Path(os.environ.get("RC_PK", "/pk"))
CACHE = Path(os.environ.get("RC_BUILD_CACHE", "/vol/builds"))
SUBMIT_REPO = os.environ.get("RC_SUBMIT_REPO", "termvato/dave-policy")
WEIGHTS_REPO = os.environ.get("RC_WEIGHTS_REPO", "termvato/DAVE-policy")
ENGINE_PORT, TAP_PORT, POLICY_PORT = 8090, 8091, 8080
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ROOMS = ("", "real_cell", "workshop", "office", "industrial_bay")
# Track D's dev groups (copy of DEV in tracks/D_eval/dave_eval.py): group number = the wire id the policy sees
DEV = {
    1: ["g_b16_hole_d24", "g_b24_hole", "g_b30_hole_d16", "syn_two_bolts"],
    2: ["g_n24_pocket_d36", "g_n30_pocket", "g_n36_pocket_d24", "syn_nut24_pocket"],
    3: ["g_n30_tray", "g_b16_tray", "syn_washer_hole", "g_w33_on_b30"],
    4: ["g_b16n24", "g_b24n36_bf", "g_b30n30_nf", "syn_bolt_nut_big"],
}
GROUP_OF = {t: g for g, ts in DEV.items() for t in ts}


def fetch(url: str, timeout: float = 5.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "rc-run-viewer"}), timeout=timeout) as r:
        return r.read()


def answers(url: str, key: str) -> bool:
    try:
        return key in fetch(url, 3).decode()
    except Exception:  # noqa: BLE001
        return False


def small_jpeg(b64: str, quality: int = 55) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.busy = False
        self.status = "idle: pick a build and a task, then Run"
        self.episode = 0  # id of the episode on show; changes when a new episode takes its first step
        self.frames: list[dict] = []  # per engine reply of this episode: the three pictures as the engine sent them
        self.steps: list[dict] = []  # per frame: step, done, success, score, precision
        self.goal: dict = {}
        self.instruction = ""
        self.result: dict | None = None
        self.trace = b""
        self.frame_events: dict[int, dict] = {}
        self.decisions: dict[int, dict] = {}
        self.engine_episode = ""
        self.log: list[str] = []
        self.policy: subprocess.Popen | None = None
        self.policy_tag = ""
        self.engine: subprocess.Popen | None = None
        self.runner: subprocess.Popen | None = None
        self.stop = False
        self._small: dict[tuple, bytes] = {}
        self._pending: tuple | None = None
        self._tags: tuple[float, list[str]] = (0.0, [])

    def say(self, text: str) -> None:
        print(text, flush=True)
        with self.lock:
            self.status = text
            self.log = (self.log + [f"{time.strftime('%H:%M:%S')} {text}"])[-30:]

    def seen(self, path: str, reply: dict) -> None:
        obs = reply.get("observation")
        if not isinstance(obs, dict) or "images" not in obs:
            return
        row = {k: reply.get(k) for k in ("step", "done", "success", "score", "quality", "quality_limit")}
        with self.lock:
            if path == "/reset":
                # not shown yet: the runner also resets once for its warmup calls (another scene, never stepped)
                self._pending = (obs, row, reply["episode_id"])
                return
            if self._pending is not None:
                first, first_row, self.engine_episode = self._pending
                self._pending = None
                self.episode = int(time.time() * 1000)  # unique across restarts, so a browser never reuses old pictures
                self.frames, self.steps, self._small = [first["images"]], [first_row], {}
                self.goal = first.get("goal") or {}
                self.instruction = first.get("instruction") or ""
            self.frames.append(obs["images"])
            self.steps.append(row)

    def view(self) -> dict:
        with self.lock:
            return {"busy": self.busy, "status": self.status, "episode": self.episode, "frames": len(self.frames),
                    "instruction": self.instruction, "last": self.steps[-1] if self.steps else None,
                    "result": self.result, "log": self.log[-12:], "has_trace": bool(self.trace)}

    def load_trace(self, path: Path) -> None:
        with path.open() as stream:
            rows = [json.loads(line) for line in stream if line.endswith("\n")]
        with self.lock:
            rows = [r for r in rows if r["episode_id"] == self.engine_episode]
            for r in rows:
                if r["event"] == "reset":
                    r["build"] = self.policy_tag
            self.trace = "".join(json.dumps(r) + "\n" for r in rows).encode()
            self.frame_events = {r["frame"]: r for r in rows if r["event"] == "frame"}
            self.decisions = {r["step"]: r for r in rows if r["event"] == "decision"}

    def picture(self, episode: int, index: int, cam: str) -> bytes | None:
        """One stored picture as a small JPEG; index -1 is the goal view."""
        with self.lock:
            if episode != self.episode:
                return None
            key = (episode, index, cam)
            if key in self._small:
                return self._small[key]
            src = self.goal if index < 0 else (self.frames[index] if index < len(self.frames) else {})
            raw = src.get(cam)
        if raw is None:
            return None
        data = small_jpeg(raw)
        with self.lock:
            if episode == self.episode:
                self._small[key] = data
        return data

    def step_info(self, episode: int, index: int) -> dict:
        with self.lock:
            if episode != self.episode or not 0 <= index < len(self.steps):
                return {}
            row = self.steps[index]
            step = row.get("step")
            outgoing = self.decisions.get(step)
            frame = self.frame_events.get(step)
            if frame is None:
                return {**row, "next_decision": outgoing} if outgoing else row
            return {**row, "command": frame["engine_command"], "measured": frame["measured"],
                    "decision": self.decisions.get(frame["decision_step"]), "next_decision": outgoing}

    def tags(self) -> list[str]:
        if time.time() - self._tags[0] > 120:
            try:
                names = [t["name"] for t in json.loads(fetch(f"https://api.github.com/repos/{SUBMIT_REPO}/tags?per_page=100", 10))]
            except Exception:  # noqa: BLE001
                names = self._tags[1]
            self._tags = (time.time(), names)
        return self._tags[1]


S = State()


# ------------------------------------------------------------------------------------------- build, policy, engine
def get_build(tag: str) -> Path:
    """Code and weights of a build, downloaded once into the cache: <cache>/<tag>/{repo,weights}."""
    dst = CACHE / tag
    if (dst / "ok").exists():
        return dst
    S.say(f"downloading build {tag} (code from {SUBMIT_REPO}, weights from {WEIGHTS_REPO})")
    shutil.rmtree(dst, ignore_errors=True)
    tmp = dst / "tmp"
    tmp.mkdir(parents=True)
    data = None
    for ref in (f"refs/tags/{tag}", f"refs/heads/{tag}"):
        try:
            data = fetch(f"https://codeload.github.com/{SUBMIT_REPO}/tar.gz/{ref}", 120)
            break
        except Exception:  # noqa: BLE001
            continue
    if data is None:
        raise RuntimeError(f"no tag or branch '{tag}' in {SUBMIT_REPO}")
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(tmp)
    (next(p for p in tmp.iterdir() if p.is_dir())).rename(dst / "repo")
    shutil.rmtree(tmp)
    # in its own process with look-ups allowed: the judged image sets HF_HUB_OFFLINE=1 for everything else
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])")
    env = {**os.environ, "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
    for rev in (tag, "main"):
        r = subprocess.run([sys.executable, "-c", code, WEIGHTS_REPO, rev, str(dst / "weights")], env=env,
                           capture_output=True, text=True)
        if r.returncode == 0:
            break
        S.say(f"weights: revision '{rev}' did not download ({r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else 'no message'})")
    else:
        raise RuntimeError(f"could not download weights from {WEIGHTS_REPO}")
    shutil.rmtree(dst / "weights" / ".cache", ignore_errors=True)
    (dst / "ok").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return dst


def stop(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def base_env() -> dict:
    return {**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def start_policy(tag: str, fresh: bool) -> None:
    if S.policy_tag == tag and S.policy is not None and S.policy.poll() is None and not fresh:
        return
    stop(S.policy)
    build = get_build(tag)
    S.say(f"starting the policy for {tag}")
    sub, weights = Path("/sub"), Path("/weights")
    for d in (sub, weights):
        if d.exists():
            subprocess.run(["chmod", "-R", "u+w", str(d)])
            shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(build / "repo", sub)
    shutil.copytree(build / "weights", weights)
    subprocess.run(["chmod", "-R", "a-w", str(weights)])
    os.makedirs("/scratch/tmp", exist_ok=True)
    env = {**base_env(), "RC_WEIGHTS_DIR": "/weights", "TMPDIR": "/scratch/tmp", "PYTHONUNBUFFERED": "1"}
    S.policy = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port", str(POLICY_PORT),
                                 "--host", "127.0.0.1"], cwd=str(sub), env=env, stdout=open("/tmp/policy.log", "w"),
                                stderr=subprocess.STDOUT)
    S.policy_tag = tag
    t0 = time.time()
    while not answers(f"http://127.0.0.1:{POLICY_PORT}/readyz", '"ready": true'):
        if S.policy.poll() is not None or time.time() - t0 > 1800 or S.stop:
            raise RuntimeError("the policy did not start:\n" + Path("/tmp/policy.log").read_text()[-1500:])
        time.sleep(1)
    S.say(f"policy ready after {time.time() - t0:.0f} s")


def start_engine(task: str, safety: bool) -> None:
    stop(S.engine)
    packs = Path("/tmp/packs")
    shutil.rmtree(packs, ignore_errors=True)
    packs.mkdir(parents=True)
    if task not in PUBLIC:
        group = 2 if task == "hd_two_nuts" else GROUP_OF[task]
        source = PK / ("packs_hard" if task == "hd_two_nuts" else "packs_dev") / f"{task}.json"
        spec = json.loads(source.read_text())
        (packs / f"{task}.json").write_text(json.dumps({**spec, "visibility": "hidden", "wire_id": str(group)}))
    env = {**base_env(), "MUJOCO_GL": "egl", "PYTHONPATH": str(PK / "engine")}
    if safety:
        env["RC_SAFETY_STOP"] = "enforce"
    S.engine = subprocess.Popen([sys.executable, "-m", "rc_engine", "--port", str(ENGINE_PORT), "--task-packs", str(packs)],
                                cwd=str(PK / "engine"), env=env, stdout=open("/tmp/engine.log", "w"),
                                stderr=subprocess.STDOUT)
    t0 = time.time()
    while not answers(f"http://127.0.0.1:{ENGINE_PORT}/tasks", "tasks"):
        if S.engine.poll() is not None or time.time() - t0 > 300:
            raise RuntimeError("the engine did not start:\n" + Path("/tmp/engine.log").read_text()[-1500:])
        time.sleep(0.5)


def run(body: dict) -> None:
    tag, task, seed = str(body["tag"]).strip(), str(body["task"]), int(body.get("seed", 0))
    try:
        start_policy(tag, bool(body.get("fresh")))
        S.say(f"starting the engine for {task}")
        start_engine(task, bool(body.get("safety")))
        args = ["--engine", f"http://127.0.0.1:{TAP_PORT}", "--policy", f"http://127.0.0.1:{POLICY_PORT}",
                "--tasks", task, "--seeds", str(seed), "--judged"]
        if body.get("room"):
            args += ["--room", str(body["room"])]
        env = {**base_env(), "PYTHONPATH": f"{PK / 'runner'}:{PK / 'checks'}"}
        S.say(f"running {tag} on {task}, seed {seed}")
        t0 = time.time()
        with tempfile.TemporaryDirectory() as work:
            trace_path = Path(work) / "trace.jsonl"
            runner = ["-m", "rc_runner.practice"]
            if body.get("trace"):
                runner = [str(Path(__file__).with_name("trace_practice.py")), str(trace_path), "/tmp/policy.log"]
            cmd = [sys.executable, *runner, *args]
            S.runner = subprocess.Popen(cmd, cwd=str(PK / "runner"), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            out, err = S.runner.communicate()
            if trace_path.exists():
                S.load_trace(trace_path)
        rows = [ln for ln in out.splitlines() if ln.startswith("{")]
        eps = json.loads(rows[-1]).get("episodes", []) if rows else []
        if S.stop:
            S.say("stopped")
        elif eps:
            e = eps[0]
            with S.lock:
                S.result = {"build": tag, "task": task, "seed": seed, "wall_s": round(time.time() - t0, 1),
                            **{k: e.get(k) for k in ("success", "score", "quality", "steps", "end_reason", "act")}}
            S.say(f"finished: {'SUCCESS' if e.get('success') else 'not finished'}, {e.get('score')} points, "
                  f"{e.get('steps')} steps ({e.get('end_reason')})")
        else:
            S.say("the runner returned no episode: " + (out + err)[-800:])
    except Exception as exc:  # noqa: BLE001 - show the problem in the page
        S.say(f"failed: {exc}")
    finally:
        with S.lock:
            S.busy, S.runner = False, None


# ------------------------------------------------------------------------------------------------------ servers
class Tap(BaseHTTPRequestHandler):
    """Pass every request through to the engine unchanged; keep the pictures of /reset and /step replies."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:
        pass

    def _pass(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n else None
        c = http.client.HTTPConnection("127.0.0.1", ENGINE_PORT, timeout=600)
        c.request(self.command, self.path, body, {"Content-Type": "application/json"} if body else {})
        r = c.getresponse()
        data = r.read()
        c.close()
        if r.status == 200 and self.path in ("/reset", "/step"):
            try:
                S.seen(self.path, json.loads(data))
            except Exception:  # noqa: BLE001
                pass
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _pass


class Page(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:
        pass

    def _send(self, body: bytes, ctype: str = "application/json", status: int = 200, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        if path == "/":
            return self._send(PAGE.encode(), "text/html; charset=utf-8")
        if path == "/api/meta":
            tasks = [{"id": t, "label": t} for t in PUBLIC] + [{"id": t, "label": f"hidden-like {g}: {t}"}
                                                              for g, ts in DEV.items() for t in ts]
            tasks.append({"id": "hd_two_nuts", "label": "two-nut practice (hd_two_nuts)"})
            return self._send(json.dumps({"tasks": tasks, "rooms": ROOMS, "tags": S.tags(),
                                          "repos": [SUBMIT_REPO, WEIGHTS_REPO]}).encode())
        if path == "/api/state":
            v = S.view()
            if "i" in q:
                v["shown"] = S.step_info(int(q.get("ep", 0)), int(q["i"]))
            return self._send(json.dumps(v).encode())
        if path == "/api/trace":
            with S.lock:
                data = S.trace if q.get("ep") == str(S.episode) else b""
            return self._send(data, "application/x-ndjson", 200 if data else 404)
        if path == "/api/img":
            data = S.picture(int(q.get("ep", 0)), int(q.get("i", 0)), q.get("cam", "left"))
            if data is None:
                return self._send(b"", "image/jpeg", 404)
            return self._send(data, "image/jpeg", cache="public, max-age=3600, immutable")
        self._send(b"{}", status=404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        if self.path == "/api/run":
            with S.lock:
                if S.busy:
                    return self._send(json.dumps({"error": "a run is already going"}).encode())
                S.busy, S.stop, S.result = True, False, None
                S.trace, S.frame_events, S.decisions = b"", {}, {}
            threading.Thread(target=run, args=(body,), daemon=True).start()
            return self._send(b'{"ok": true}')
        if self.path == "/api/stop":
            S.stop = True
            stop(S.runner)
            return self._send(b'{"ok": true}')
        self._send(b"{}", status=404)


PAGE = r"""<!doctype html><meta charset=utf-8><title>DAVE run viewer</title>
<style>
body{font:14px system-ui,sans-serif;margin:12px;background:#15171a;color:#e6e6e6}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:6px 0}
figure{margin:0}figcaption{color:#9aa;font-size:12px}img{width:400px;height:225px;background:#000;display:block}
button,select,input{font:inherit;background:#262a30;color:#e6e6e6;border:1px solid #444;border-radius:4px;padding:4px 8px}
input[type=number]{width:70px}#tag{width:110px}label{color:#9aa}
#status{font-weight:600}.ok{color:#6fd08c}.bad{color:#ff8a80}pre{margin:0;color:#9aa;white-space:pre-wrap}
</style>
<div class=row>
 build <input id=tag list=tags placeholder="sub-04"><datalist id=tags></datalist>
 task <select id=task></select> seed <input id=seed type=number value=0 min=0>
 room <select id=room></select>
 <label><input type=checkbox id=safety> safety stop enforced</label>
 <label><input type=checkbox id=fresh> restart the policy first</label>
 <label><input type=checkbox id=trace> record decisions and actions</label>
 <button id=run>Run</button> <button id=stop>Stop</button>
</div>
<div class=row><span id=status>loading</span></div>
<div class=row>
 <button id=play>Pause</button>
 <button id=previous aria-label="Previous frame">−1 frame</button><button id=next aria-label="Next frame">+1 frame</button>
 speed <select id=speed><option value=0.25>0.25x</option><option value=0.5>0.5x</option><option value=1 selected>1x</option><option value=2>2x</option><option value=4>4x</option></select>
 <input id=pos type=range min=0 max=0 value=0 style="width:520px"> <span id=where></span>
 <a id=download hidden download="episode-trace.jsonl">Download trace</a>
</div>
<div class=row><b id=instr></b></div>
<div class=row id=live></div><div class=row id=goal></div>
<div class=row><pre id=info></pre></div>
<div class=row><pre id=log></pre></div>
<script>
const $=id=>document.getElementById(id), cams=["wrist","left","right"];
for(const [row,pre] of [["live",""],["goal","goal "]]) for(const c of cams)
  $(row).insertAdjacentHTML("beforeend",`<figure><img id=${row}_${c}><figcaption>${pre}${c}</figcaption></figure>`);
let ep=-1, n=0, pos=0, shown=-1, playing=true, loading=0, last=performance.now(), state={};
async function api(path,body){
  const r=await fetch(path,{method:body?"POST":"GET",headers:{"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});
  return r.json();
}
for(const c of cams){const im=$("live_"+c);im.onload=im.onerror=()=>{loading=Math.max(0,loading-1)}}
function draw(){
  // advance the play position by wall time, then show that frame once the previous pictures have arrived
  const now=performance.now(), dt=(now-last)/1000; last=now;
  if(playing&&n>0)pos=Math.min(n-1,pos+dt*20*+$("speed").value);
  const i=Math.floor(pos);
  if(n>0&&i!==shown&&loading===0){
    shown=i;loading=cams.length;
    for(const c of cams)$("live_"+c).src=`/api/img?ep=${ep}&i=${i}&cam=${c}`;
    $("pos").value=i;
  }
  $("where").textContent=n?`frame ${Math.max(0,shown)} / ${n-1}`:"";
  requestAnimationFrame(draw);
}
function show(v){
  state=v;
  if(v.episode!==ep){
    ep=v.episode;pos=0;shown=-1;playing=true;$("play").textContent="Pause";
    if(ep>0)for(const c of cams)$("goal_"+c).src=`/api/img?ep=${ep}&i=-1&cam=${c}`;
  }
  n=v.frames;$("pos").max=Math.max(0,n-1);
  const r=v.result, s=v.shown||{};
  $("status").textContent=v.status;
  $("status").className=r?(r.success?"ok":"bad"):(v.status.startsWith("failed")?"bad":"");
  $("instr").textContent=v.instruction||"";
  $("run").disabled=v.busy;
  $("download").hidden=!v.has_trace;
  $("download").href=`/api/trace?ep=${v.episode}`;
  let t=s.step!=null?`shown: step ${s.step}/1200 (${(s.step/20).toFixed(1)} s of simulated time)`+(s.done?(s.success?"  SUCCESS":"  ended"):""):"";
  if(s.command)t+=`\nCommand into step ${s.step}: ${JSON.stringify(s.command)}\nMeasured gripper: ${s.measured?.gripper??"?"}`;
  if(s.decision)t+=`\nCommand came from decision at step ${s.decision.step}`;
  if(s.next_decision)t+=`\nDecision using this image (${s.next_decision.response_ms?.toFixed(1)??"?"} ms)\n`+s.next_decision.policy_log.join("\n");
  if(r)t+=`\nresult: ${r.success?"SUCCESS":"not finished"}  points ${r.score!=null?r.score.toFixed(2):"-"}  precision ${r.quality??"-"}  steps ${r.steps}`+
    `  end ${r.end_reason??"-"}  run took ${r.wall_s} s  act ${JSON.stringify(r.act??{})}`;
  $("info").textContent=t;
  $("log").textContent=(v.log||[]).join("\n");
}
$("run").onclick=async()=>{const r=await api("/api/run",{tag:$("tag").value||$("tag").placeholder,task:$("task").value,
  seed:+$("seed").value,room:$("room").value,safety:$("safety").checked,fresh:$("fresh").checked,trace:$("trace").checked});
  if(r.error)alert(r.error)};
$("stop").onclick=()=>api("/api/stop",{});
$("play").onclick=()=>{playing=!playing;if(playing&&pos>=n-1)pos=0;$("play").textContent=playing?"Pause":"Play"};
$("pos").oninput=()=>{pos=+$("pos").value;playing=false;$("play").textContent="Play"};
for(const [button,delta] of [["previous",-1],["next",1]])$(button).onclick=()=>{
  $("pos").value=Math.min(n-1,Math.max(0,Math.floor(pos)+delta));$("pos").oninput();
};
async function poll(){
  try{show(await api(`/api/state?ep=${ep}&i=${Math.max(0,shown)}`))}catch(e){$("status").textContent="no answer from the server"}
  setTimeout(poll,300);
}
(async()=>{
  const m=await api("/api/meta");
  for(const t of m.tasks)$("task").add(new Option(t.label,t.id));
  for(const r of m.rooms)$("room").add(new Option(r||"by seed",r));
  for(const t of m.tags)$("tags").insertAdjacentHTML("beforeend",`<option value="${t}">`);
  if(m.tags.length){$("tag").value=m.tags[0];$("tag").placeholder=m.tags[0]}
  poll();requestAnimationFrame(draw);
})();
</script>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", TAP_PORT), Tap).serve_forever, daemon=True).start()
    print(f"run viewer on http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Page).serve_forever()


if __name__ == "__main__":
    main()
