"""Convert stand-in npz episodes (from standin_gen.py --cameras --save_dir) into a LeRobot v3 dataset.

env -u PYTHONPATH .venv/bin/python isaac_standin/npz_to_lerobot.py \
    --raw isaac_standin/out/raw --root isaac_standin/out/lerobot_standin [--max_episodes N]

Features
  observation.images.{wrist,left,right}  video (H,W,3)
  observation.images.goal                 video, LAST image key, constant per episode = final frame of the goal camera
                                          (the final recorded frame is the goal state: part seated, arm at home)
  observation.state                       6 arm joints [rad] + gripper [0..1]
  action                                  absolute joint targets (6) + gripper command [0..1] (the clean expert label)
  action_delta                            action minus current state (arm) / previous gripper command
  action_exec                             what was actually executed (label + exploration noise, clipped)
  phase                                   expert state id (approach, look, descend, ...) for phase-aware speed-up
"""
import argparse
import glob
import os
import time

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

p = argparse.ArgumentParser()
p.add_argument("--raw", required=True)
p.add_argument("--root", required=True)
p.add_argument("--repo_id", default="local/isaac_standin_rehearsal")
p.add_argument("--goal_cam", default="left_cam")
p.add_argument("--max_episodes", type=int, default=None)
p.add_argument("--task", default="Pick up the nut and seat it in the fixture pocket.")
p.add_argument("--vcodec", default=None, help="e.g. libsvtav1 (LeRobot default) or h264")
args = p.parse_args()

files = sorted(glob.glob(os.path.join(args.raw, "*.npz")))[: args.max_episodes]
assert files, "no npz files"
first = np.load(files[0])
H, W = first["img_wrist_cam"].shape[1:3]
JN = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper"]
vid = lambda: {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
features = {
    "observation.images.wrist": vid(),
    "observation.images.left": vid(),
    "observation.images.right": vid(),
    "observation.images.goal": vid(),
    "observation.state": {"dtype": "float32", "shape": (7,), "names": JN},
    "action": {"dtype": "float32", "shape": (7,), "names": JN},
    "action_delta": {"dtype": "float32", "shape": (7,), "names": JN},
    "action_exec": {"dtype": "float32", "shape": (7,), "names": JN},
    "phase": {"dtype": "int64", "shape": (1,), "names": None},
}
kw = {}
if args.vcodec:
    from lerobot.configs.video import RGBEncoderConfig
    kw["rgb_encoder"] = RGBEncoderConfig(vcodec=args.vcodec)
ds = LeRobotDataset.create(repo_id=args.repo_id, fps=int(first["fps"]), features=features, root=args.root,
                           robot_type="ur10e_2f140_sim_standin", use_videos=True, image_writer_threads=4, **kw)
t0 = time.time()
n_frames = 0
for f in files:
    d = np.load(f)
    T = d["state"].shape[0]
    goal = d[f"img_{args.goal_cam}"][-1]
    for t in range(T):
        ds.add_frame({
            "observation.images.wrist": d["img_wrist_cam"][t],
            "observation.images.left": d["img_left_cam"][t],
            "observation.images.right": d["img_right_cam"][t],
            "observation.images.goal": goal,
            "observation.state": d["state"][t],
            "action": d["action"][t],
            "action_delta": d["action_delta"][t],
            "action_exec": d["action_exec"][t],
            "phase": np.array([d["phase"][t]], dtype=np.int64),
            "task": args.task,
        })
    ds.save_episode()
    n_frames += T
    print(f"{os.path.basename(f)}: {T} frames", flush=True)
ds.finalize()
dt = time.time() - t0
print(f"wrote {len(files)} episodes, {n_frames} frames to {args.root} in {dt:.1f}s ({len(files)/dt*3600:.0f} ep/h)")

# sanity: reload
ds2 = LeRobotDataset(args.repo_id, root=args.root)
it = ds2[0]
print("reload ok:", ds2.num_episodes, "episodes", ds2.num_frames, "frames; keys", sorted(it.keys()))
print("image keys order:", ds2.meta.camera_keys)
