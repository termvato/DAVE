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
p.add_argument("--label", choices=["action", "action_exec"], default="action",
               help="what goes into `action`: the clean expert label, or what was executed (emulated tele-op)")
p.add_argument("--minimal", action="store_true",
               help="only wrist/left/right video, observation.state, action, phase (no goal, no action_* extras: "
                    "LeRobot treats every key starting with 'action' as a policy output)")
p.add_argument("--shard", default=None, help="i/n: convert every n-th file starting at i (parallel converters)")
p.add_argument("--delete_src", action="store_true", help="delete each npz after it is written")
args = p.parse_args()

raws = args.raw.split(",")
files = sorted(f for r in raws for f in glob.glob(os.path.join(r, "*.npz")))[: args.max_episodes]
if args.shard:
    si, sn = (int(x) for x in args.shard.split("/"))
    files = files[si::sn]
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
if args.minimal:
    for k in ("observation.images.goal", "action_delta", "action_exec"):
        features.pop(k)
kw = {}
if args.vcodec:
    from lerobot.configs.video import RGBEncoderConfig
    kw["rgb_encoder"] = RGBEncoderConfig(vcodec=args.vcodec)
ds = LeRobotDataset.create(repo_id=args.repo_id, fps=int(first["fps"]), features=features, root=args.root,
                           robot_type="ur10e_2f140_sim_standin", use_videos=True, image_writer_threads=4, **kw)
t0 = time.time()
n_frames = 0
manifest = []
for f in files:
    d = dict(np.load(f))  # load each array once (indexing a lazy NpzFile re-reads the whole array per frame)
    T = d["state"].shape[0]
    goal = d[f"img_{args.goal_cam}"][-1]
    lab = d[args.label]
    for t in range(T):
        fr = {
            "observation.images.wrist": d["img_wrist_cam"][t],
            "observation.images.left": d["img_left_cam"][t],
            "observation.images.right": d["img_right_cam"][t],
            "observation.images.goal": goal,
            "observation.state": d["state"][t],
            "action": lab[t],
            "action_delta": d["action_delta"][t],
            "action_exec": d["action_exec"][t],
            "phase": np.array([d["phase"][t]], dtype=np.int64),
            "task": args.task,
        }
        for k in list(fr):
            if k not in features and k != "task":
                fr.pop(k)
        ds.add_frame(fr)
    ds.save_episode()
    manifest.append(dict(file=os.path.basename(f), src=os.path.basename(os.path.dirname(f)), frames=int(T),
                         label=args.label, style=str(d["style"]) if "style" in d else "clean",
                         kind=str(d["kind"]) if "kind" in d else "nominal"))
    if args.delete_src:
        os.remove(f)
    n_frames += T
    print(f"{os.path.basename(f)}: {T} frames", flush=True)
ds.finalize()
import json
with open(os.path.join(args.root, "manifest.json"), "w") as fh:
    json.dump(manifest, fh)
dt = time.time() - t0
print(f"wrote {len(files)} episodes, {n_frames} frames to {args.root} in {dt:.1f}s ({len(files)/dt*3600:.0f} ep/h)")

# sanity: reload
ds2 = LeRobotDataset(args.repo_id, root=args.root)
it = ds2[0]
print("reload ok:", ds2.num_episodes, "episodes", ds2.num_frames, "frames; keys", sorted(it.keys()))
print("image keys order:", ds2.meta.camera_keys)
