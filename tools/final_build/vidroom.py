import os, sys, json
PKG, OUT, TASK, SEEDS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.environ.setdefault("MUJOCO_GL", "egl")
ENGINE = "/home/termvato/VatoLabs/rc-trackC/reality-check-contestant-pack/reality-check-practice/engine"
sys.path.insert(0, ENGINE)   # rc_engine (shared engine for both runs)
sys.path.insert(0, PKG)      # rcpolicy comes from the package under test (index 0)

import numpy as np, subprocess
try:
    import cv2
except Exception:
    cv2=None
FF=None
from rc_engine.tasks import builtin_catalog
from rc_engine.packs import load_packs
from rc_engine.schema import JointDelta

cat = builtin_catalog()
# dev packs (public tasks live here too) + any extra packs for hidden tasks
for d in [os.path.join(os.path.dirname(ENGINE), "..", "packs")] + os.environ.get("RC_EXTRA_PACKS", "").split(":"):
    if d and os.path.isdir(d):
        try:
            load_packs(d, cat)
        except Exception as e:
            print("packfail", d, e, flush=True)

env = cat.make(TASK)

import rcpolicy
print("rcpolicy from", os.path.dirname(rcpolicy.__file__), flush=True)
from rcpolicy.policy import CodePolicy

os.environ["RC_WEIGHTS_DIR"] = os.environ["WEIGHTS"]
pol = CodePolicy()
pol.load()


def seeds(s):
    out = []
    for tok in s.split(","):
        if "-" in tok:
            a, b = tok.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def run_ep(seed, fh):
    env._goal_episode = None
    env.render = True
    from rc_engine.tasks.variation import parse_options
    raw = env.reset(seed, options={'profile': parse_options({'room': 'real_cell'}), 'room': 'real_cell'})
    env.render = False
    goal = {k: np.asarray(v) for k, v in env.spec.episode_goal.frames().items()}
    ep = f"ep{seed}"
    step = 0
    res = None
    while True:
        imgs = dict(raw.images) if raw.images else _Lazy(env)
        obs = {"episode_id": ep, "step": step, "task_id": env.spec.task_id,
               "instruction": env.spec.instruction, "images_np": imgs, "goal_np": goal,
               "proprio": {"joint_pos": raw.joint_pos.tolist(), "joint_vel": raw.joint_vel.tolist(),
                           "gripper": float(raw.gripper), "ee_pos": raw.ee_pos.tolist(),
                           "ee_quat": raw.ee_quat.tolist()}}
        out = pol.act(obs)
        for a in out["actions"]:
            d = a["values"]; g = a["gripper"]
            fh.write(f"{seed} {step} " + " ".join("%.10g" % float(x) for x in d) + " %.10g\n" % float(g))
            res = env.step(JointDelta(list(d), float(g)))
            step += 1
            fr = env._grab(env.data, "wrist", (320, 180))[..., :3].astype(np.uint8)
            if cv2 is not None:
                fr = np.ascontiguousarray(fr); cv2.putText(fr, f"seed {seed} step {step}", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            FF.stdin.write(fr.tobytes())
            raw = res.obs
            if res.done:
                return res, step
        if step >= 1200:
            return res, step


class _Lazy(dict):
    def __init__(self, env):
        super().__init__(); self.env = env
    def __contains__(self, k):
        return k in ("wrist", "left", "right")
    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            dict.__setitem__(self, k, self.env._grab(self.env.data, k, (640, 360)))
        return dict.__getitem__(self, k)


with open(OUT, "w") as fh:
    for sd in seeds(SEEDS):
        FF = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-r", "20", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", OUT + f".{TASK}.s{sd}.mp4"], stdin=subprocess.PIPE)
        res, steps = run_ep(sd, fh)
        FF.stdin.close(); FF.wait()
        print(json.dumps({"seed": sd, "success": bool(res.success), "steps": steps,
                          "score": round(res.score, 2), "quality": round(res.quality or 0, 3)}), flush=True)
