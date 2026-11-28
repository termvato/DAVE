"""Open-loop first-target pilot for the explore/REAL policy. Use a packaged policy via RC_AUDIT_POLICY.

Prepare the candidate by overlaying cd041d9:tracks/C_code_policy/rcpolicy on the sub-20 package.
Run with modal run tracks/E_real_video/reach_audit.py. Final recorded camera frames stand in for goal images.
"""
import contextlib
import io
import json
import os
from pathlib import Path

import modal

app = modal.App("dan-real-reach-audit")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libegl1")
    .pip_install("numpy<3", "pandas", "pyarrow", "av", "opencv-python-headless", "pillow", "huggingface_hub",
                 "torch", "torchvision", "safetensors", "mujoco==4.0.1", "scipy")
    .add_local_python_source("rv_lib")
)
if modal.is_local():
    image = image.add_local_dir(str(Path(os.environ["RC_AUDIT_POLICY"]) / "rcpolicy"), "/policy/rcpolicy")


@app.function(image=image, volumes={"/vol": modal.Volume.from_name("rc-real")}, cpu=4, memory=8192,
              timeout=1500, max_containers=4)
def replay(episode: int, mode: str, controls: bool = False):
    import sys
    import tempfile
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import rv_lib as rv
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/policy")
    os.environ["RCP_SEGMODE"] = mode
    os.environ["RC_SCRATCH"] = tempfile.mkdtemp()
    os.environ["RC_WEIGHTS_DIR"] = snapshot_download("termvato/DAVE-policy", revision="sub-10",
        allow_patterns=["assets/**", "engine_assets/**", "segnet*.safetensors"])
    from rcpolicy.policy import CodePolicy

    torch.set_num_threads(2)
    src = Path("/vol/src")
    meta = next(r for r in rv.records(src) if r["episode_index"] == episode)
    data = pd.concat(pd.read_parquet(p, filters=[("episode_index", "=", episode)])
                     for p in sorted((src / "data").rglob("*.parquet"))).sort_values("index")
    state = np.stack(data["observation.state"])
    assert len(state) == meta["length"]
    velocity = np.stack(data["observation.velocity"])
    closes = np.flatnonzero(np.stack(data["action"])[:, 6] < 0.4)
    cams = {}
    for cam in ("wrist", "left", "right"):
        cap = cv2.VideoCapture(str(rv.video_path(src, cam, rv.file_index(meta, cam))))
        cams[cam] = (cap, rv.frame_range(meta, cam)[0])

    def frames(step):
        out = {}
        for cam, (cap, offset) in cams.items():
            cap.set(cv2.CAP_PROP_POS_FRAMES, offset + step)
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"missing {cam} frame {offset + step}")
            out[cam] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return out

    policy = CodePolicy()
    policy.load()
    assert policy.agent.twin is not None and hasattr(policy.segmenter, "robust")
    truth = None
    if len(closes):
        xyz, rotation = policy.robot.tcp(state[closes[0], :6])
        truth = dict(step=int(closes[0]), xy=xyz[:2].tolist(), vertical=bool(rotation[2, 2] < -0.97))
    result = dict(ep=episode, mode=mode, instruction=meta["tasks"][0], recorded_pick=truth,
                  surveys=[], plan=None)
    masks = {}
    if controls:
        selection = json.loads((src / "curation/participant_selection.json").read_text())
        eps = rv.episodes(src)["episode_index"].tolist()
        source = selection[eps.index(episode)]["path"]
        annotations = pd.read_csv(src / "annotations/task_classifications.csv").set_index("path")
        label = str(annotations.loc[source, "observed_object"])
        result["source_label"] = label
        if "tray" in result["instruction"].lower():
            noun = rv.PART[label]
            result["instruction"] = result["instruction"].replace("the object", f"the {noun}")
        elif truth:
            from rcpolicy.robot import project
            look = policy.perceiver.look
            result["mask_samples"] = []

            def capture(obs):
                rgb, lab, cp, cr = look(obs)
                step = int(obs["step"])
                key = f"{episode}-{mode}-{step}"
                if step < truth["step"] and key not in masks and len(masks) < 4:
                    # Project at 20 mm above the table, the same reference as the real-frame benchmark.
                    point = np.array([[*truth["xy"], -0.187 + 0.02]])
                    uv = project(policy.robot.K_wrist, cp, cr, point)[0]
                    masks[key] = cv2.imencode(".png", lab.astype(np.uint8))[1].tobytes()
                    sample = dict(step=step, pixel=uv.tolist())
                    u, v = np.rint(uv).astype(int)
                    if 6 <= u < lab.shape[1] - 6 and 6 <= v < lab.shape[0] - 6:
                        labels, counts = np.unique(lab[v-6:v+7, u-6:u+7], return_counts=True)
                        sample["histogram"] = dict(zip(map(str, labels), map(int, counts)))
                    result["mask_samples"].append(sample)
                return rgb, lab, cp, cr

            policy.perceiver.look = capture

    original = policy.agent._init_world

    def instrument(obs):
        world = yield from original(obs)
        parts = {n: dict(kind=p.part_id, xy=p.pos[:2].tolist()) for n, p in world.parts.items()}
        result["surveys"].append(dict(step=current, goals=world.goals.copy(), parts=parts,
                                      real_camera=policy.robot.real_cam, active=policy.segmenter.active))
        return world

    policy.agent._init_world = instrument
    goal = frames(len(state) - 1)
    current = 0
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        while current < min(240, len(state)):
            obs = dict(episode_id=f"r{episode}", step=current, task_id="real", instruction=result["instruction"],
                       images_np=frames(current), goal_np=goal,
                       proprio=dict(joint_pos=state[current, :6].tolist(), gripper=float(state[current, 6]),
                                    joint_vel=velocity[current].tolist(), ee_pos=[0., 0., 0.], ee_quat=[1., 0., 0., 0.]))
            chunk = policy.act(obs)
            entry = getattr(policy.agent, "_last_plan", None)
            if entry:
                plan, _ = entry
                result["plan"] = dict(step=current, goals=plan.get("goals"), phases=plan.get("phases"),
                    parts={n: dict(kind=p.part_id, xy=p.pos[:2].tolist()) for n,p in policy.agent.world.parts.items()})
                break
            current += len(chunk["actions"])
    result["log"] = log.getvalue()
    for cap, _ in cams.values():
        cap.release()
    return result, masks


@app.local_entrypoint()
def main(eps: str = "0,15,30,45,60,75", modes: str = "plain,robust", out: str = "/tmp/reach-pilot", controls: bool = False):
    dest = Path(out)
    dest.mkdir(exist_ok=True, parents=True)
    cases = [(int(ep), mode, controls) for ep in eps.split(",") for mode in modes.split(",")]
    for row, masks in replay.starmap(cases, order_outputs=False):
        for key, png in masks.items():
            (dest / f"{key}.png").write_bytes(png)
        (dest / f"{row['ep']}-{row['mode']}.json").write_text(json.dumps(row, indent=2))
        print(row["ep"], row["mode"], len(row["surveys"]), "surveys, plan", bool(row["plan"]), flush=True)
