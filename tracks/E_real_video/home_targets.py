"""Score the candidate's first survey at the recorded initial pose, with the recorded last wrist frame as the goal.

Mount a packaged candidate via RC_AUDIT_POLICY, as in reach_audit.py. No generated motion is executed.
Both segmenters see identical frames. Distances use the palm XY at the first recorded close command.
"""
import csv
import json
import os
from pathlib import Path

import modal
from reach_audit import image as replay_image

image = replay_image.add_local_python_source("reach_audit")

app = modal.App("dan-home-targets")


@app.function(image=image, volumes={"/vol": modal.Volume.from_name("rc-real")}, cpu=4, memory=8192,
              timeout=1500, max_containers=5)
def score_file(fi: int, modes: tuple[str, ...]):
    import sys
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import rv_lib as rv
    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/policy")
    from rcpolicy import geometry as G
    from rcpolicy.agent import Agent, OBS
    from rcpolicy.perception import Perceiver
    from rcpolicy import policy  # load the candidate environment defaults
    from rcpolicy.robot import Robot, project
    from rcpolicy.segnet import DualSegmenter, Segmenter

    os.environ["RCP_SURVEY2"] = "0"
    torch.set_num_threads(2)
    wd = Path(snapshot_download("termvato/DAVE-policy", revision="sub-10",
                                allow_patterns=["assets/**", "segnet*.safetensors"]))
    seg = DualSegmenter(Segmenter(str(wd / "segnet.safetensors")), Segmenter(str(wd / "segnet_robust.safetensors")))
    robot = Robot(str(wd / "assets"))
    src = Path("/vol/src")
    data = pd.concat(pd.read_parquet(p) for p in (src / "data").rglob("*.parquet")).sort_values("index")
    cap = cv2.VideoCapture(str(rv.video_path(src, "wrist", fi)))

    def frame(index):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"missing wrist frame {fi}/{index}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    rows = []
    for ep in rv.records(src):
        if rv.file_index(ep, "wrist") != fi:
            continue
        i = int(ep["episode_index"])
        data_ep = data[data.episode_index == i]
        state = np.stack(data_ep["observation.state"])
        q = state[0, :6]
        close = np.flatnonzero(np.stack(data_ep.action)[:, 6] < 0.4)
        pick_xy, vertical = None, False
        if len(close):
            xyz, rot = robot.tcp(state[close[0], :6])
            pick_xy, vertical = xyz[:2], bool(rot[2, 2] < -0.97)
        first, end = rv.frame_range(ep, "wrist")
        obs = dict(step=0, episode_id=f"home{i}", task_id="real", instruction=ep["tasks"][0],
                   images_np={"wrist": frame(first)}, goal_np={"wrist": frame(end - 1)},
                   proprio=dict(joint_pos=q.tolist(), gripper=float(state[0, 6])))
        for mode in modes:
            seg.mode = mode
            seg.active = "plain" if mode == "auto" else mode
            per = Perceiver(robot, seg, log=lambda *_: None)
            agent = Agent(robot, per, log=lambda *_: None)
            agent._start(obs)
            # The goal and object map are complete before the optional close look at the fixture.
            per._fixture_refined = obs["episode_id"]
            survey = per.initial(agent, obs)
            next(survey)  # discard the requested joint move; hold the recorded initial camera pose
            assert next(survey) is OBS
            try:
                survey.send(obs)
            except StopIteration as done:
                world = done.value
            else:
                raise ValueError("unexpected extra observation in a single-frame survey")

            def distance(part):
                return float(np.linalg.norm(part.pos[:2] - pick_xy)) if pick_xy is not None else None

            available = sorted(((n, p) for n, p in world.parts.items()
                                if not p.extra.get("on_fixture") and p.part_id in G.TARGET_PARTS),
                               key=lambda item: -item[1].conf)
            ranked = [(n, distance(p)) for n, p in available]
            rank = next((j for j, (_, d) in enumerate(ranked, 1) if d is not None and d <= 0.06), None)
            chosen = world.goals[0][0] if world.goals else None
            dist = distance(world.parts[chosen]) if chosen else None
            in_view = False
            if pick_xy is not None:
                cp, cr = robot.wrist_cam(q)
                uv = project(robot.K_wrist, cp, cr, np.array([[*pick_xy, -0.187 + 0.02]]))[0]
                in_view = bool(20 <= uv[0] <= 620 and 20 <= uv[1] <= 240)
            rows.append(dict(episode=i, mode=mode, active=seg.active, instruction=obs["instruction"], real_camera=robot.real_cam,
                             close_step=int(close[0]) if len(close) else None, vertical=vertical, in_view=in_view,
                             home_offset_rad=float(max(abs(q - rv.HOME_Q))), goal=chosen, seat=world.goals[0][1] if chosen else None,
                             distance_mm=None if dist is None else round(1000 * dist, 1),
                             within_6cm=dist is not None and dist <= 0.06, kept_targets=len(ranked),
                             detected_rank=rank, ranked=json.dumps([(n, None if d is None else round(1000*d, 1))
                                                                   for n,d in ranked])))
    cap.release()
    return rows


@app.local_entrypoint()
def main(out: str, modes: str = "plain,robust"):
    selected = tuple(modes.split(","))
    if not selected or any(m not in ("auto", "robust", "plain") for m in selected):
        raise ValueError("expected auto, robust or plain")
    results = []
    for batch in score_file.starmap([(i, selected) for i in range(5)]):
        results.extend(batch)
    keys = {(r["episode"], r["mode"]) for r in results}
    assert len(results) == len(keys) and len(keys) == 90 * len(selected)
    with Path(out).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda r: (r["episode"], r["mode"])))
