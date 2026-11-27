"""Probe UR10e + 2F-140: joint/body names, TCP offset, finger gap vs finger_joint.

~/IsaacLab/isaaclab.sh -p isaac_standin/probe_robot.py --headless
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(),
                          init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -1.0)))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    robot = UR10e_ROBOTIQ_GRIPPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, device="cuda:0"))
scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=3.0))
sim.reset()
robot = scene["robot"]
print("JOINTS", robot.joint_names)
print("BODIES", robot.body_names)
print("DEFAULT_Q", robot.data.default_joint_pos[0].tolist())
print("LIMITS", robot.data.soft_joint_pos_limits[0].tolist())
fj = robot.joint_names.index("finger_joint")
w3 = robot.body_names.index("wrist_3_link")
for tgt in [0.0]:
    for _ in range(120):
        t = robot.data.default_joint_pos.clone()
        t[:, fj] = tgt
        robot.set_joint_position_target(t)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
    q = robot.data.joint_pos[0]
    root = robot.data.body_pose_w[:, w3]
    out = {}
    for i, n in enumerate(robot.body_names):
        if "finger" in n or "pad" in n or "knuckle" in n or "robotiq" in n:
            p, _ = subtract_frame_transforms(root[:, :3], root[:, 3:7], robot.data.body_pose_w[:, i, :3])
            out[n] = [round(x, 4) for x in p[0].tolist()]
    print("TGT", tgt, "Q_gripper", {robot.joint_names[j]: round(q[j].item(), 3) for j in range(6, len(robot.joint_names))})
    print("  BODIES_IN_W3", out)
    from pxr import UsdGeom, Usd
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    sim.render()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], useExtentsHint=False)
    for name in ["left_inner_finger/Fingertip_01", "left_inner_finger/Finger4_01", "right_inner_finger/Fingertip_01", "../wrist_3_link/flange", "../wrist_3_link", "../wrist_3_link/visuals", "robotiq_base_link"]:
        prim = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/ee_link/{name}")
        if not prim.IsValid():
            print("  NOPRIM", name); continue
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        mn, mx = rng.GetMin(), rng.GetMax()
        print("  BBOX_W", name, [round(v, 4) for v in mn], [round(v, 4) for v in mx])
from pxr import Usd
import omni.usd
st = omni.usd.get_context().get_stage()
for p in Usd.PrimRange(st.GetPrimAtPath("/World/envs/env_0/Robot")):
    if p.GetPath().pathElementCount <= 8 and "inner_finger" in str(p.GetPath()):
        print("PRIM", p.GetPath(), p.GetTypeName())
print("W3_POSE_W", robot.data.body_pose_w[0, w3].tolist())
print("ROOT_POSE_W", robot.data.root_pose_w[0].tolist())
app.close()
