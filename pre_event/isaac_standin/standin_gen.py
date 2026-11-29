"""Stand-in scripted-expert data generator (local Isaac Lab 2.3.2, UR10e + Robotiq 2F-140).

Pick a square "nut-like" prism from the table and seat it into a square pocket of a fixture.
Vectorised torch state machine with privileged poses, joint-space actions clipped to 0.05 rad per 50 ms step,
20 Hz policy rate, re-planned from the current state every step.

Run (from the project root):
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --num_envs 16 --num_batches 4
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --cameras --num_envs 8 \
      --num_batches 2 --save_dir isaac_standin/out/raw
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_batches", type=int, default=4)
parser.add_argument("--max_steps", type=int, default=400, help="policy steps (20 Hz) per episode")
parser.add_argument("--physics_hz", type=int, default=120)
parser.add_argument("--part_iters", type=int, default=16, help="solver position iterations for the part")
parser.add_argument("--robot_iters", type=int, default=16, help="solver position iterations for the robot")
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--gripper_profile", choices=["asset", "gear"], default="gear",
                    help="asset = UR10e_ROBOTIQ_GRIPPER_CFG defaults; gear = GearAssembly 2F-140 inner-finger override")
parser.add_argument("--arm_gains", choices=["asset", "stiff"], default="stiff")
parser.add_argument("--finger_effort", type=float, default=None, help="override finger_joint effort limit")
parser.add_argument("--finger_vel", type=float, default=None, help="override finger_joint velocity limit (rad/s)")
parser.add_argument("--pad_stiffness", type=float, default=0.0, help="stiffness on the passive pad joints (asset: 0)")
parser.add_argument("--sweep", type=str, default=None,
                    help="per-env-group gripper physics, e.g. 'inner=0.2,pad=0;inner=10,pad=0;inner=0.2,pad=5' (env i -> group i%%G)")
parser.add_argument("--preshape", type=float, default=0.5,
                    help="finger_joint [rad] while approaching/descending (0 = fully open). Limits the fingertip arc on close")
parser.add_argument("--tip_clear", type=float, default=0.008, help="min fingertip height above the part's support [m]")
parser.add_argument("--part", choices=["square", "cylinder"], default="square")
parser.add_argument("--part_half", type=float, default=0.015, help="half width (or radius) of the part [m]")
parser.add_argument("--part_height", type=float, default=0.05)
parser.add_argument("--wall_h", type=float, default=0.014, help="pocket depth (wall height above the floor) [m]")
parser.add_argument("--clearance", type=float, default=0.003, help="pocket clearance per side [m]")
parser.add_argument("--noise", type=float, default=0.003, help="action noise std [rad] on arm joint deltas (free space)")
parser.add_argument("--noise_fine", type=float, default=0.0005, help="noise std in precision phases (descend/insert)")
parser.add_argument("--cameras", action="store_true", help="render wrist + 2 side TiledCameras and record")
parser.add_argument("--img", type=int, default=224)
parser.add_argument("--cam_test", action="store_true", help="diagnostic: move left cam top-down at reset")
parser.add_argument("--save_dir", type=str, default=None, help="dump successful episodes as npz here")
parser.add_argument("--save_failures", action="store_true", help="also dump failed episodes (debug)")
parser.add_argument("--save_max", type=int, default=1000000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--stats_json", type=str, default=None)
parser.add_argument("--debug_env", type=int, default=-1, help="print per-step trace for this env index")
# ---- data-mix rehearsal additions (27 Nov evening)
parser.add_argument("--style", choices=["clean", "teleop"], default="clean",
                    help="teleop = EMULATED tele-op: slower (speed_scale 0.6), 2x noise, random hesitation pauses; "
                         "train on action_exec (what was executed), not the clean expert label")
parser.add_argument("--speed_scale", type=float, default=None, help="multiplies all Cartesian speeds (teleop: 0.6)")
parser.add_argument("--pause_prob", type=float, default=None, help="per-step chance to start a hold pause (teleop: 0.03)")
parser.add_argument("--pause_len", type=str, default="4,12", help="pause length range in policy steps")
parser.add_argument("--recovery_frac", type=float, default=0.0,
                    help="share of envs with perturbed starts: arm displaced +-0.15 rad; half of them also with the "
                         "part lying next to the fixture (as after a missed insert)")
parser.add_argument("--ood_frac", type=float, default=0.0,
                    help="share of envs whose part or fixture pose is sampled OUTSIDE the training range (eval bank)")
parser.add_argument("--bank_out", type=str, default=None, help="write the sampled initial states (per batch) here")
parser.add_argument("--bank_in", type=str, default=None, help="reset from this logged bank instead of sampling")
parser.add_argument("--policy_url", type=str, default=None,
                    help="EVAL mode: drive the envs with a batched policy server (policy_batch_server.py)")
parser.add_argument("--policies", type=str, default="", help="eval: comma-separated policy names on the server")
parser.add_argument("--exec_n", type=int, default=10, help="eval: actions executed per predicted chunk")
parser.add_argument("--eval_json", type=str, default=None, help="eval: per-episode results file")
parser.add_argument("--action_mode", choices=["abs", "delta"], default="abs",
                    help="eval: policy arm output is absolute joint targets, or per-step deltas applied to the measured "
                         "joints at the step each chunk element is executed (gripper always absolute [0,1])")
parser.add_argument("--dump_obs", type=str, default=None, help="eval debug: save policy inputs/outputs of batch 0")
parser.add_argument("--sparse_render", type=int, default=0,
                    help="eval: render only the last N policy steps before each query (0 = render every step, as in "
                         "data generation). Faster; validate against dense rendering before trusting it")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.style == "teleop":
    args.speed_scale = 0.6 if args.speed_scale is None else args.speed_scale
    args.pause_prob = 0.03 if args.pause_prob is None else args.pause_prob
    args.noise, args.noise_fine = args.noise * 2, args.noise_fine * 2
args.speed_scale = 1.0 if args.speed_scale is None else args.speed_scale
args.pause_prob = 0.0 if args.pause_prob is None else args.pause_prob
PAUSE_MIN, PAUSE_MAX = (int(x) for x in args.pause_len.split(","))
if args.policy_url:
    args.cameras = True
if args.bank_in:
    _bank = json.load(open(args.bank_in))
    assert _bank["num_envs"] == args.num_envs, "eval must use the bank's num_envs (camera jitter is per env slot)"
    args.seed = _bank["seed"]
    args.num_batches = len(_bank["batches"])
if args.cameras:
    args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as mu
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim.simulation_cfg import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG

torch.manual_seed(args.seed)
np.random.seed(args.seed)
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- geometry constants
POLICY_HZ = 20
DECIM = args.physics_hz // POLICY_HZ
DT = 1.0 / POLICY_HZ
MAX_DQ = 0.05  # rad per policy step (the real API limit)
FINGER_MAX = 0.785  # finger_joint closed limit [rad]
TCP_OFFSET = (0.0, 0.0, 0.200)  # wrist_3_link frame -> 11 mm above the fingertip ends (pads span 0.145-0.211 m)
PART_H = args.part_height
PART_S = args.part_half
INNER = PART_S + args.clearance  # pocket inner half width
WALL_T, WALL_H, BASE_T, BASE_HALF = 0.015, args.wall_h, 0.01, 0.06
FLOOR_Z = BASE_T
GRASP_BELOW_TOP = 0.021  # TCP this far below the part top: pad ends 32 mm below the top
RELEASE_GAP = 0.004  # release with part bottom this far above the pocket floor
HOME_TCP = (-0.70, 0.0, 0.38)
SIDE_CAMS = {"left_cam": (-1.25, -0.55, 0.55), "right_cam": (-1.25, 0.55, 0.55)}
CAM_TARGET = (-0.70, 0.0, 0.05)
HOME_YAW = math.pi / 2  # gripper x axis (closing direction) along world +y at home


def build_fixture_usd(path: str):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Fixture")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(1.0)

    def box(name, center, size, color):
        c = UsdGeom.Cube.Define(stage, f"/Fixture/{name}")
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*center))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    col_b, col_w = (0.25, 0.27, 0.32), (0.55, 0.58, 0.62)
    box("base", (0, 0, BASE_T / 2), (2 * BASE_HALF, 2 * BASE_HALF, BASE_T), col_b)
    zc = BASE_T + WALL_H / 2
    oh = INNER + WALL_T
    box("wall_px", (INNER + WALL_T / 2, 0, zc), (WALL_T, 2 * oh, WALL_H), col_w)
    box("wall_nx", (-INNER - WALL_T / 2, 0, zc), (WALL_T, 2 * oh, WALL_H), col_w)
    box("wall_py", (0, INNER + WALL_T / 2, zc), (2 * INNER, WALL_T, WALL_H), col_w)
    box("wall_ny", (0, -INNER - WALL_T / 2, zc), (2 * INNER, WALL_T, WALL_H), col_w)
    stage.GetRootLayer().Save()


os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
FIXTURE_USD = os.path.join(HERE, "assets", f"fixture_{int(INNER * 1e4)}.usda")
build_fixture_usd(FIXTURE_USD)

# ---------------------------------------------------------------- scene
robot_cfg = UR10e_ROBOTIQ_GRIPPER_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=UR10e_ROBOTIQ_GRIPPER_CFG.spawn.replace(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True, max_depenetration_velocity=5.0,
            solver_position_iteration_count=args.robot_iters, solver_velocity_iteration_count=1),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=args.robot_iters,
            solver_velocity_iteration_count=1),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
)
if args.arm_gains == "stiff":
    # uniform tracking time constant D/K = 0.03 s for every arm joint (asset: 0.055 s shoulder, 0.136 s wrist).
    # With the asset gains the slow wrists lag the shoulder, the TCP swings sideways during straight moves.
    for name, (k, d) in {"shoulder": (10000.0, 300.0), "elbow": (6000.0, 180.0), "wrist": (2500.0, 75.0)}.items():
        robot_cfg.actuators[name] = robot_cfg.actuators[name].replace(stiffness=k, damping=d)
if args.gripper_profile == "gear":
    robot_cfg.actuators["gripper_finger"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_inner_finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=10.0,
        stiffness=10.0, damping=0.05, friction=0.0, armature=0.0)
if args.finger_effort is not None or args.finger_vel is not None:
    a = robot_cfg.actuators["gripper_drive"]
    robot_cfg.actuators["gripper_drive"] = a.replace(
        effort_limit_sim=args.finger_effort if args.finger_effort is not None else a.effort_limit_sim,
        velocity_limit_sim=args.finger_vel if args.finger_vel is not None else a.velocity_limit_sim)

part_rigid = sim_utils.RigidBodyPropertiesCfg(
    solver_position_iteration_count=args.part_iters, solver_velocity_iteration_count=1,
    max_depenetration_velocity=1.0, linear_damping=0.0, angular_damping=0.05)
part_common = dict(
    rigid_props=part_rigid,
    mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.004, rest_offset=0.0),
    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=args.friction, dynamic_friction=args.friction,
                                                    restitution=0.0, friction_combine_mode="max"),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.55, 0.1), metallic=0.6, roughness=0.4),
)
if args.part == "square":
    part_spawn = sim_utils.CuboidCfg(size=(2 * PART_S, 2 * PART_S, PART_H), **part_common)
else:
    part_spawn = sim_utils.CylinderCfg(radius=PART_S, height=PART_H, axis="Z", **part_common)


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(),
                          init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.80)))
    dome = AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.9)))
    sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=2000.0, angle=1.0),
                       init_state=AssetBaseCfg.InitialStateCfg(rot=(0.9239, 0.0, 0.3827, 0.0)))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.4, 1.4, 0.05), collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.004),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.38, 0.3), roughness=0.8)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.45, 0.0, -0.025)))
    robot = robot_cfg
    part = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Part", spawn=part_spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.7, -0.2, PART_H / 2 + 0.001)))
    fixture = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Fixture",
        spawn=sim_utils.UsdFileCfg(
            usd_path=FIXTURE_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True,
                                                         solver_position_iteration_count=args.part_iters),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.004, rest_offset=0.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.7, 0.2, 0.0)))


cam_kw = dict(update_period=0.0, height=args.img, width=args.img, data_types=["rgb"])
if args.cameras:
    tilt = math.atan2(0.085, 0.30)
    SceneCfg.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/WristCam",
        spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955, clipping_range=(0.02, 3.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.085, 0.06), rot=(math.cos(tilt / 2), math.sin(tilt / 2), 0, 0),
                                        convention="ros"),
        **cam_kw)
    for _n, _eye in SIDE_CAMS.items():
        _R = mu.create_rotation_matrix_from_view(torch.tensor([_eye]), torch.tensor([CAM_TARGET]), "Z", device="cpu")
        _qq = tuple(mu.quat_from_matrix(_R)[0].tolist())
        setattr(SceneCfg, _n, TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/" + _n,
            spawn=sim_utils.PinholeCameraCfg(focal_length=21.0, horizontal_aperture=20.955,
                                             clipping_range=(0.05, 5.0)),
            offset=TiledCameraCfg.OffsetCfg(pos=_eye, rot=_qq, convention="opengl"),
            **cam_kw))

physx = PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2, friction_offset_threshold=0.01,
                 friction_correlation_distance=0.00625, gpu_max_rigid_contact_count=2**21,
                 gpu_max_rigid_patch_count=2**20)
sim = sim_utils.SimulationContext(SimulationCfg(dt=1.0 / args.physics_hz, render_interval=DECIM, physx=physx,
                                                device=args.device))
scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=2.5, replicate_physics=False))
if args.cameras:
    # Per-env camera pose jitter, authored in USD BEFORE sim.reset(). Runtime set_world_poses_from_view did not reach
    # the renderer in this setup (verified with --cam_test), so poses are fixed per env (different per env and seed).
    import omni.usd
    from pxr import Gf
    _st = omni.usd.get_context().get_stage()
    _g = torch.Generator().manual_seed(args.seed)
    for _i in range(args.num_envs):
        for _n, _eye in SIDE_CAMS.items():
            _e = torch.tensor([_eye]) + (torch.rand(1, 3, generator=_g) - 0.5) * 0.06
            _t = torch.tensor([CAM_TARGET]) + (torch.rand(1, 3, generator=_g) - 0.5) * 0.04
            _q = mu.quat_from_matrix(mu.create_rotation_matrix_from_view(_e, _t, "Z", device="cpu"))[0].tolist()
            _pr = _st.GetPrimAtPath(f"/World/envs/env_{_i}/{_n}")
            if _i == 0:
                print("[standin] cam xform ops", _pr.GetAttribute("xformOpOrder").Get(), flush=True)
            _pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*_e[0].tolist()))
            _pr.GetAttribute("xformOp:orient").Set(Gf.Quatd(_q[0], Gf.Vec3d(*_q[1:])))
        _pr = _st.GetPrimAtPath(f"/World/envs/env_{_i}/Robot/wrist_3_link/WristCam")
        _tr = _pr.GetAttribute("xformOp:translate").Get()
        _d = ((torch.rand(3, generator=_g) - 0.5) * 0.01).tolist()
        _pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(_tr[0] + _d[0], _tr[1] + _d[1], _tr[2] + _d[2]))
sim.reset()

if True:
    import omni.usd
    from pxr import Usd, UsdPhysics
    _st = omni.usd.get_context().get_stage()
    for _p in Usd.PrimRange(_st.GetPrimAtPath("/World/envs/env_0/Fixture")):
        print("[fixture prim]", _p.GetPath(), _p.GetTypeName(), "collision" if _p.HasAPI(UsdPhysics.CollisionAPI) else "",
              "rigid" if _p.HasAPI(UsdPhysics.RigidBodyAPI) else "", flush=True)
robot = scene["robot"]
part = scene["part"]
fixture = scene["fixture"]
N = scene.num_envs
dev = sim.device
origins = scene.env_origins
ARM = list(range(6))
FJ = robot.joint_names.index("finger_joint")
W3 = robot.body_names.index("wrist_3_link")
JAC_IDX = W3 - 1  # fixed base: root not in jacobian list
tcp_off = torch.tensor(TCP_OFFSET, device=dev).repeat(N, 1)
cams = {k: scene[k] for k in ("wrist_cam", "left_cam", "right_cam")} if args.cameras else {}

# friction on all robot shapes (finger pads included)
mat = robot.root_physx_view.get_material_properties()
mat[..., 0] = args.friction
mat[..., 1] = args.friction
robot.root_physx_view.set_material_properties(mat, torch.arange(N, dtype=torch.int32))

# gripper physics groups (runtime joint stiffness, no extra launches needed)
INNER_J = [robot.joint_names.index(n) for n in ("left_inner_finger_joint", "right_inner_finger_joint")]
PAD_J = [robot.joint_names.index(n) for n in ("left_inner_finger_pad_joint", "right_inner_finger_pad_joint")]
if args.sweep:
    GROUPS = [dict(kv.split("=") for kv in g.split(",")) for g in args.sweep.split(";")]
else:
    GROUPS = [{"inner": str(10.0 if args.gripper_profile == "gear" else 0.2), "pad": str(args.pad_stiffness)}]
GROUP = torch.arange(N, device=dev) % len(GROUPS)
k_in = torch.tensor([float(GROUPS[g]["inner"]) for g in GROUP.tolist()], device=dev).unsqueeze(-1).repeat(1, 2)
k_pad = torch.tensor([float(GROUPS[g]["pad"]) for g in GROUP.tolist()], device=dev).unsqueeze(-1).repeat(1, 2)
robot.write_joint_stiffness_to_sim(k_in, joint_ids=INNER_J)
robot.write_joint_damping_to_sim(torch.where(k_in > 1, 0.05, 0.001), joint_ids=INNER_J)
robot.write_joint_stiffness_to_sim(k_pad, joint_ids=PAD_J)
robot.write_joint_damping_to_sim(torch.where(k_pad > 0, 0.05 * k_pad.clamp_min(1e-3) ** 0.5, 0.0), joint_ids=PAD_J)
print("[standin] gripper groups", GROUPS, flush=True)
print(f"[standin] envs={N} physics={args.physics_hz}Hz decim={DECIM} cameras={args.cameras} "
      f"part={args.part} {2*PART_S*1000:.0f}x{PART_H*1000:.0f}mm clearance={args.clearance*1000:.1f}mm "
      f"part_iters={args.part_iters} robot_iters={args.robot_iters} gripper={args.gripper_profile} arm_gains={args.arm_gains}", flush=True)


# ---------------------------------------------------------------- kinematics helpers
def down_quat(yaw: torch.Tensor) -> torch.Tensor:
    """Gripper pointing down (w3 +z -> world -z), closing axis (w3 +x) at yaw in the world xy plane."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    z = torch.zeros_like(c)
    R = torch.stack([torch.stack([c, s, z], -1), torch.stack([s, -c, z], -1), torch.stack([z, z, -torch.ones_like(c)], -1)], -1)
    # columns: x=(c,s,0), y=(s,-c,0), z=(0,0,-1)
    return mu.quat_from_matrix(R)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def yaw_of(q):
    return mu.euler_xyz_from_quat(q)[2]


def tcp_pose():
    p = robot.data.body_pos_w[:, W3]
    q = robot.data.body_quat_w[:, W3]
    return p + mu.quat_apply(q, tcp_off), q


def gripper_yaw(q):
    x = mu.quat_apply(q, torch.tensor([1.0, 0, 0], device=dev).repeat(q.shape[0], 1))
    return torch.atan2(x[:, 1], x[:, 0])


def ik_step(tcp_des_p, tcp_des_q, lam=0.05):
    """One damped-least-squares step towards the TCP target. Returns dq (N,6) unclipped."""
    w3_des_p = tcp_des_p - mu.quat_apply(tcp_des_q, tcp_off)
    cur_p = robot.data.body_pos_w[:, W3]
    cur_q = robot.data.body_quat_w[:, W3]
    pe, re = mu.compute_pose_error(cur_p, cur_q, w3_des_p, tcp_des_q, rot_error_type="axis_angle")
    err = torch.cat([pe, re], -1).unsqueeze(-1)
    J = robot.root_physx_view.get_jacobians()[:, JAC_IDX, :, :6]
    JJt = J @ J.transpose(1, 2) + (lam ** 2) * torch.eye(6, device=dev)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, err)).squeeze(-1)


def limit_target(cur_p, cur_q, des_p, des_q, vmax, wmax=1.5, vxy_min=0.15):
    """Re-plan from the current pose: move at most vmax*DT vertically and max(vmax, vxy_min)*DT horizontally.

    Horizontal and vertical are limited separately so that lateral errors are corrected at full rate during slow
    vertical moves (a single 3D norm limit let the TCP drift ~10 mm sideways during the insert descent)."""
    v = vmax if torch.is_tensor(vmax) else torch.full((cur_p.shape[0],), float(vmax), device=cur_p.device)
    d = des_p - cur_p
    dxy = d[:, :2]
    nxy = dxy.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    lim_xy = (torch.clamp(v, min=vxy_min) * DT).unsqueeze(-1)
    lim_xy = torch.where(v.unsqueeze(-1) > 0, lim_xy, torch.zeros_like(lim_xy))
    p = cur_p.clone()
    p[:, :2] = cur_p[:, :2] + dxy / nxy * torch.minimum(nxy, lim_xy)
    p[:, 2] = cur_p[:, 2] + d[:, 2].clamp(-v * DT, v * DT)
    dq = mu.quat_mul(des_q, mu.quat_inv(cur_q))
    aa = mu.axis_angle_from_quat(dq)
    ang = aa.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    aa = aa / ang * ang.clamp_max(wmax * DT)
    q = mu.quat_mul(mu.quat_from_angle_axis(aa.norm(dim=-1), aa / aa.norm(dim=-1, keepdim=True).clamp_min(1e-9)), cur_q)
    return p, q


def physics_step(arm_target, finger_target, render):
    tgt = robot.data.joint_pos_target.clone()
    tgt[:, ARM] = arm_target
    tgt[:, FJ] = finger_target
    robot.set_joint_position_target(tgt[:, ARM + [FJ]], joint_ids=ARM + [FJ])
    for _ in range(DECIM):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(1.0 / args.physics_hz)
    if render:
        sim.render()


# ---------------------------------------------------------------- home configuration via IK teleport
q = robot.data.default_joint_pos.clone()
home_p = torch.tensor(HOME_TCP, device=dev).repeat(N, 1) + origins
home_q = down_quat(torch.full((N,), HOME_YAW, device=dev))
for _ in range(80):
    dq = ik_step(home_p, home_q)
    q[:, ARM] += dq.clamp(-0.3, 0.3)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.set_joint_position_target(q)
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(1.0 / args.physics_hz)
HOME_Q = robot.data.joint_pos[0].clone()
HOME_Q[6:] = 0.0
tp, tq = tcp_pose()
print("[standin] home q", [round(v, 3) for v in HOME_Q[:6].tolist()], "tcp err",
      (tp - home_p).norm(dim=-1).max().item(), flush=True)

# ---------------------------------------------------------------- state machine
S_APPROACH, S_LOOK, S_DESCEND, S_CLOSE, S_LIFT, S_TRANSIT, S_PAUSE, S_INSERT, S_RELEASE, S_RETREAT, S_HOME, \
    S_DONE, S_RETRY, S_FAIL = range(14)
NAMES = ["approach", "look", "descend", "close", "lift", "transit", "pause", "insert", "release", "retreat", "home",
         "done", "retry", "fail"]
MAX_RETRIES = 2


class SM:
    def __init__(self):
        self.state = torch.zeros(N, dtype=torch.long, device=dev)
        self.timer = torch.zeros(N, dtype=torch.long, device=dev)
        self.retries = torch.zeros(N, dtype=torch.long, device=dev)
        self.grasp_yaw = torch.zeros(N, device=dev)
        self.grasp_z = torch.zeros(N, device=dev)
        self.lifted = torch.zeros(N, dtype=torch.bool, device=dev)
        self.ever_grasped = torch.zeros(N, dtype=torch.bool, device=dev)
        self.empty_closes = torch.zeros(N, dtype=torch.long, device=dev)
        self.drops = torch.zeros(N, dtype=torch.long, device=dev)
        self.slips = torch.zeros(N, dtype=torch.long, device=dev)
        self.regrasps = torch.zeros(N, dtype=torch.long, device=dev)
        self.tilt_lift = torch.full((N,), float("nan"), device=dev)
        self.off_z_ref = torch.zeros(N, device=dev)

    def set(self, mask, s):
        self.state = torch.where(mask, torch.full_like(self.state, s), self.state)
        self.timer = torch.where(mask, torch.zeros_like(self.timer), self.timer)


def expert(sm: SM):
    """Compute (arm joint target, finger target in [0,1]) for every env from the CURRENT state, and advance the SM."""
    st = sm.state
    tcp_p, tcp_q = tcp_pose()
    part_p, part_q = part.data.root_pos_w, part.data.root_quat_w
    fix_p, fix_q = fixture.data.root_pos_w, fixture.data.root_quat_w
    qj = robot.data.joint_pos
    fj = qj[:, FJ]
    fjv = robot.data.joint_vel[:, FJ].abs()
    part_yaw, fix_yaw, g_yaw = yaw_of(part_q), yaw_of(fix_q), gripper_yaw(tcp_q)
    quarter = math.pi / 2

    # grasp yaw: part face-normal closest to home yaw (90 deg symmetry)
    k = torch.round(wrap(HOME_YAW - part_yaw) / quarter)
    yaw_grasp = part_yaw + k * quarter
    above_part = part_p + torch.tensor([0, 0, 0.10], device=dev)
    above_part[:, 2] = part_p[:, 2] + PART_H / 2 + 0.10
    grasp_pt = part_p.clone()
    # keep the fingertip ends (TCP - 11 mm) at least 4 mm above the surface the part stands on
    grasp_pt[:, 2] = torch.maximum(part_p[:, 2] + PART_H / 2 - GRASP_BELOW_TOP, part_p[:, 2] - PART_H / 2 + 0.011 + args.tip_clear)

    # place: in-hand offsets of the part's BOTTOM centre (robust to in-hand tilt), re-planned every step
    bottom = part_p + mu.quat_apply(part_q, torch.tensor([0, 0, -PART_H / 2], device=dev).repeat(N, 1))
    off_xy = tcp_p[:, :2] - bottom[:, :2]
    off_z = tcp_p[:, 2] - bottom[:, 2]
    rel_yaw = wrap(part_yaw - g_yaw)
    m = torch.round(wrap(g_yaw + rel_yaw - fix_yaw) / quarter)
    yaw_place = fix_yaw + m * quarter - rel_yaw  # gripper yaw such that part yaw = fix_yaw + m*90
    # correct xy offset for the yaw change still to come
    dyaw = wrap(yaw_place - g_yaw)
    c, s = torch.cos(dyaw), torch.sin(dyaw)
    off_xy_rot = torch.stack([c * off_xy[:, 0] - s * off_xy[:, 1], s * off_xy[:, 0] + c * off_xy[:, 1]], -1)
    pocket = fix_p.clone()
    pocket[:, 2] = fix_p[:, 2] + FLOOR_Z
    place_tcp = torch.zeros_like(tcp_p)
    place_tcp[:, :2] = pocket[:, :2] + off_xy_rot
    place_tcp[:, 2] = pocket[:, 2] + RELEASE_GAP + off_z
    above_place = place_tcp.clone()
    above_place[:, 2] += 0.10

    des_p = tcp_p.clone()
    des_yaw = g_yaw.clone()
    vmax = torch.full((N,), 0.5, device=dev)
    grip = torch.zeros(N, device=dev)

    def sel(mask, p=None, yaw=None, v=None, g=None):
        nonlocal des_p, des_yaw, vmax, grip
        mk = mask.unsqueeze(-1)
        if p is not None:
            des_p = torch.where(mk, p, des_p)
        if yaw is not None:
            des_yaw = torch.where(mask, yaw, des_yaw)
        if v is not None:
            vmax = torch.where(mask, torch.full_like(vmax, v), vmax)
        if g is not None:
            grip = torch.where(mask, torch.full_like(grip, g), grip)

    holding = (st >= S_CLOSE) & (st <= S_INSERT)
    pre = args.preshape / FINGER_MAX
    sel(st == S_APPROACH, above_part, yaw_grasp, 0.5, pre)
    sel(st == S_LOOK, above_part, yaw_grasp, 0.1, pre)
    # descend fast to 3 cm above grasp then slow
    near = (tcp_p[:, 2] - grasp_pt[:, 2]) < 0.03
    sel(st == S_DESCEND, grasp_pt, yaw_grasp, 0.25, pre)
    sel((st == S_DESCEND) & near, None, None, 0.08, None)
    sel(st == S_CLOSE, None, None, 0.0, 1.0)
    lift_p = tcp_p.clone()
    lift_p[:, 2] = sm.grasp_z + 0.12
    sel(st == S_LIFT, lift_p, None, 0.25, 1.0)
    sel(st == S_TRANSIT, above_place, yaw_place, 0.5, 1.0)
    sel(st == S_PAUSE, above_place, yaw_place, 0.05, 1.0)
    sel(st == S_INSERT, place_tcp, yaw_place, 0.08, 1.0)
    near_pocket = (bottom[:, 2] - pocket[:, 2]) < WALL_H + 0.01
    sel((st == S_INSERT) & near_pocket, None, None, 0.04, None)
    sel(st == S_RELEASE, None, None, 0.0, 0.0)
    up = tcp_p.clone()
    up[:, 2] = pocket[:, 2] + 0.25
    sel(st == S_RETREAT, up, None, 0.3, 0.0)
    retry_up = tcp_p.clone()
    retry_up[:, 2] = part_p[:, 2] + 0.12
    sel(st == S_RETRY, retry_up, None, 0.3, 0.0)
    sel((st == S_DONE) | (st == S_FAIL) | (st == S_HOME), None, None, 0.0, None)
    grip = torch.where((st == S_DONE) | (st == S_HOME) | (st == S_FAIL), torch.zeros_like(grip), grip)

    # cartesian target -> IK -> clipped joint delta
    des_q = down_quat(des_yaw)
    sp = args.speed_scale
    cmd_p, cmd_q = limit_target(tcp_p, tcp_q, des_p, des_q, vmax * sp, wmax=1.5 * sp, vxy_min=0.15 * sp)
    dq = ik_step(cmd_p, cmd_q)
    hold = (st == S_CLOSE) | (st == S_RELEASE) | (st == S_DONE) | (st == S_FAIL)
    dq = torch.where(hold.unsqueeze(-1), torch.zeros_like(dq), dq)
    home_dq = (HOME_Q[:6].unsqueeze(0) - qj[:, :6]).clamp(-MAX_DQ * sp, MAX_DQ * sp)
    dq = torch.where((st == S_HOME).unsqueeze(-1), home_dq, dq)
    dq = dq.clamp(-MAX_DQ, MAX_DQ)
    arm_clean = qj[:, :6] + dq

    # ---------------- transitions (evaluated on the current state, take effect next step)
    sm.timer += 1
    t = sm.timer
    pos_err = (des_p - tcp_p).norm(dim=-1)
    yaw_err = wrap(des_yaw - g_yaw).abs()
    reached = (pos_err < 0.006) & (yaw_err < 0.04)
    part_in_hand = (part_p - tcp_p).norm(dim=-1) < 0.04
    part_lifted = part_p[:, 2] - PART_H / 2 > 0.02
    sm.lifted |= holding & part_lifted & part_in_hand
    finger_still = fjv < 0.05

    m_ = (st == S_APPROACH) & (reached | (t > 120))
    sm.set(m_, S_LOOK)
    sm.set((st == S_LOOK) & (t >= 8), S_DESCEND)
    m_ = (st == S_DESCEND) & (((des_p - tcp_p).norm(dim=-1) < 0.004) | (t > 80))
    sm.grasp_z = torch.where(m_, tcp_p[:, 2], sm.grasp_z)
    sm.set(m_, S_CLOSE)
    closed = (st == S_CLOSE) & (t >= 8) & (finger_still | (t > 30))
    empty = closed & (fj > FINGER_MAX - 0.03)  # fully closed: nothing between the pads
    sm.empty_closes += empty.long()
    sm.set(closed & ~empty, S_LIFT)
    sm.set(empty, S_RETRY)
    m_ = (st == S_LIFT) & ((tcp_p[:, 2] > sm.grasp_z + 0.10) | (t > 60))
    ok = part_in_hand & part_lifted
    sm.ever_grasped |= m_ & ok
    tilt_now = torch.rad2deg(torch.acos(mu.quat_apply(part_q, torch.tensor([0, 0, 1.0], device=dev).repeat(N, 1))[:, 2].clamp(-1, 1)))
    sm.tilt_lift = torch.where(m_ & ok, tilt_now, sm.tilt_lift)
    sm.set(m_ & ok, S_TRANSIT)
    sm.set(m_ & ~ok, S_RETRY)
    # dropped while carrying -> retry from the current state
    drop = ((st == S_TRANSIT) | (st == S_PAUSE)) & ~part_in_hand
    sm.drops += drop.long()
    sm.set(drop, S_RETRY)
    sm.set((st == S_TRANSIT) & ~drop & (reached | (t > 120)), S_PAUSE)
    m_ = (st == S_PAUSE) & ~drop & (((t >= 6) & (pos_err < 0.003)) | (t >= 30))
    sm.off_z_ref = torch.where(m_, off_z, sm.off_z_ref)
    sm.set(m_, S_INSERT)
    slip = (st == S_INSERT) & ((sm.off_z_ref - off_z) > 0.004)  # part pushed up in the hand: blocked on the rim
    sm.slips += slip.long()
    m_ = (st == S_INSERT) & (((des_p - tcp_p).norm(dim=-1) < 0.003) | (t > 80) | slip)
    sm.set(m_, S_RELEASE)
    sm.set((st == S_RELEASE) & (t >= 6) & (fj < 0.15), S_RETREAT)
    m_ = (st == S_RETREAT) & ((tcp_p[:, 2] > pocket[:, 2] + 0.22) | (t > 60))
    # recovery: if the privileged check says the part is not seated, go back and re-grasp it from where it lies
    seated_now = seated()[0]
    redo = m_ & ~seated_now & (sm.retries < MAX_RETRIES)
    sm.regrasps += redo.long()
    sm.retries += redo.long()
    sm.set(redo, S_APPROACH)
    sm.set(m_ & ~redo, S_HOME)
    sm.set((st == S_HOME) & (((HOME_Q[:6] - qj[:, :6]).abs().max(dim=-1).values < 0.02) | (t > 80)), S_DONE)
    m_ = (st == S_RETRY) & ((tcp_p[:, 2] > part_p[:, 2] + 0.10) | (t > 40))
    sm.retries += m_.long()
    sm.set(m_ & (sm.retries > MAX_RETRIES), S_FAIL)
    sm.set(m_ & (sm.retries <= MAX_RETRIES), S_APPROACH)
    return arm_clean, grip, st


def seated(eps_xy=None):
    part_p, part_q = part.data.root_pos_w, part.data.root_quat_w
    fix_p, fix_q = fixture.data.root_pos_w, fixture.data.root_quat_w
    rel_p, rel_q = mu.subtract_frame_transforms(fix_p, fix_q, part_p, part_q)
    xy = rel_p[:, :2].norm(dim=-1)
    z_ok = (rel_p[:, 2] - (FLOOR_Z + PART_H / 2)).abs() < 0.004
    up = mu.quat_apply(rel_q, torch.tensor([0, 0, 1.0], device=dev).repeat(N, 1))[:, 2]
    tilt_ok = up > math.cos(math.radians(8))
    yaw = yaw_of(rel_q)
    yaw_err = (wrap(4 * yaw) / 4).abs() if args.part == "square" else torch.zeros_like(yaw)
    ok = (xy < (eps_xy or args.clearance + 0.002)) & z_ok & tilt_ok
    return ok, xy, yaw_err, rel_p[:, 2] - (FLOOR_Z + PART_H / 2)


# ---------------------------------------------------------------- randomisation / reset
def set_lights(L):
    import omni.usd
    from pxr import Gf
    stage = omni.usd.get_context().get_stage()
    dome = stage.GetPrimAtPath("/World/dome")
    sun = stage.GetPrimAtPath("/World/sun")
    dome.GetAttribute("inputs:intensity").Set(0.0 if args.cam_test else L["dome"])
    dome.GetAttribute("inputs:color").Set(Gf.Vec3f(*L["tint"]))
    sun.GetAttribute("inputs:intensity").Set(0.0 if args.cam_test else L["sun"])


def sample_init():
    """Sample one batch of initial states (env frame). Returns a JSON-able dict of per-env lists."""
    U = lambda lo, hi: torch.empty(N, device=dev).uniform_(lo, hi)
    dq0 = (torch.rand(N, 6, device=dev) - 0.5) * 0.06  # small start jitter
    part_xy = torch.stack([U(-0.82, -0.60), U(-0.32, -0.12)], -1)
    part_yaw = U(-math.pi, math.pi)
    fix_xy = torch.stack([U(-0.82, -0.60), U(0.12, 0.32)], -1)
    fix_yaw = U(-math.pi / 4, math.pi / 4)
    kind = ["nominal"] * N
    n_rec = int(round(args.recovery_frac * N))
    n_ood = int(round(args.ood_frac * N))
    perm = torch.randperm(N).tolist()
    for j, i in enumerate(perm[:n_rec]):
        dq0[i] = (torch.rand(6, device=dev) - 0.5) * 0.30  # arm displaced +-0.15 rad from home
        kind[i] = "recovery_arm"
        if j % 2 == 0:  # part lying next to the fixture, as after a missed insert
            r, th = float(np.random.uniform(0.10, 0.14)), float(np.random.uniform(-math.pi, math.pi))
            part_xy[i, 0] = fix_xy[i, 0] + r * math.cos(th)
            part_xy[i, 1] = fix_xy[i, 1] + r * math.sin(th)
            kind[i] = "recovery_part"
    for j, i in enumerate(perm[n_rec:n_rec + n_ood]):
        sgn = 1.0 if np.random.rand() < 0.5 else -1.0
        if j % 2 == 0:  # part outside the training box: 1 to 7 cm beyond the x range
            d = float(np.random.uniform(0.01, 0.07))
            part_xy[i, 0] = -0.60 + d if sgn > 0 else -0.82 - d
            kind[i] = "ood_part"
        else:  # fixture yaw 50 to 65 deg (train: +-45) and 1 to 5 cm beyond the y range
            fix_yaw[i] = sgn * math.radians(float(np.random.uniform(50, 65)))
            fix_xy[i, 1] = 0.32 + float(np.random.uniform(0.01, 0.05))
            kind[i] = "ood_fixture"
    lights = dict(dome=float(np.random.uniform(800, 2500)), tint=np.random.uniform(0.75, 1.0, 3).tolist(),
                  sun=float(np.random.uniform(500, 3000)))
    return dict(dq0=dq0.tolist(), part_xy=part_xy.tolist(), part_yaw=part_yaw.tolist(), fix_xy=fix_xy.tolist(),
                fix_yaw=fix_yaw.tolist(), kind=kind, lights=lights)


def reset_batch(init=None):
    init = init or sample_init()
    T = lambda k: torch.tensor(init[k], device=dev, dtype=torch.float32)
    ids = torch.arange(N, device=dev)
    q0 = robot.data.default_joint_pos.clone()
    q0[:] = HOME_Q
    q0[:, :6] += T("dq0")
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    robot.set_joint_position_target(q0)
    z = torch.zeros(N, device=dev)
    pp = torch.zeros(N, 7, device=dev)
    pp[:, :2] = T("part_xy")
    pp[:, 2] = PART_H / 2 + 0.002
    pp[:, 3:7] = mu.quat_from_euler_xyz(z, z, T("part_yaw"))
    pp[:, :3] += origins
    part.write_root_pose_to_sim(pp, ids)
    part.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    fp = torch.zeros(N, 7, device=dev)
    fp[:, :2] = T("fix_xy")
    fp[:, 3:7] = mu.quat_from_euler_xyz(z, z, T("fix_yaw"))
    fp[:, :3] += origins
    fixture.write_root_pose_to_sim(fp, ids)
    fixture.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    scene.reset()
    if cams:
        set_lights(init["lights"])
        tgt_c = torch.tensor(CAM_TARGET, device=dev)
        for name, eye in (SIDE_CAMS.items() if args.cam_test else []):
            e = torch.tensor(eye, device=dev) + (torch.rand(N, 3, device=dev) - 0.5) * 0.06 + origins
            tg = tgt_c + (torch.rand(N, 3, device=dev) - 0.5) * 0.04 + origins
            if args.cam_test and name == "left_cam":
                e = torch.tensor([-0.70, -0.01, 1.3], device=dev).repeat(N, 1) + origins  # top-down: obvious if applied
            cams[name].set_world_poses_from_view(e, tg)
    # settle
    for _ in range(3):
        physics_step(q0[:, :6], torch.zeros(N, device=dev), render=False)
    if cams:
        for _ in range(3):
            sim.render()
        scene.update(0.0)
    return init, q0


def grab_images():
    out = {}
    for k, c in cams.items():
        out[k] = c.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
    return out


# ---------------------------------------------------------------- writer thread
save_q = []
save_lock = threading.Lock()
n_saved = 0


def writer():
    while True:
        with save_lock:
            item = save_q.pop(0) if save_q else None
        if item is None:
            time.sleep(0.05)
            continue
        if item == "STOP":
            return
        path, data = item
        np.savez(path, **data)


if args.save_dir:
    os.makedirs(args.save_dir, exist_ok=True)
    wt = threading.Thread(target=writer, daemon=True)
    wt.start()

# ---------------------------------------------------------------- main loop
def policy_query(name, imgs, state):
    """POST one batch of observations to policy_batch_server.py; returns (actions (N,T,7) np, server ms)."""
    import io
    import urllib.request
    buf = io.BytesIO()
    np.savez(buf, wrist=imgs["wrist_cam"], left=imgs["left_cam"], right=imgs["right_cam"], state=state)
    req = urllib.request.Request(f"{args.policy_url}/predict?policy={name}", data=buf.getvalue(), method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = np.load(io.BytesIO(r.read()))
        return out["actions"], float(out["infer_ms"])


def run_eval():
    """Closed-loop evaluation of each named policy on the SAME logged initial states (bank)."""
    assert args.bank_in, "--policy_url needs --bank_in"
    names = [p for p in args.policies.split(",") if p]
    bank = _bank["batches"]
    out = dict(meta=dict(bank=args.bank_in, num_envs=N, max_steps=args.max_steps, exec_n=args.exec_n,
                         sparse_render=args.sparse_render, action_mode=args.action_mode,
                         success_def="part seated (seated(): xy < clearance+2 mm, z within 4 mm, tilt < 8 deg) AND "
                                     "finger_joint < 0.4 rad (released); time = first such step",
                         fail_types="never_started | grasp_fail | drop | insert_fail | timeout_holding"),
               episodes=[], timing=[])
    if args.eval_json and os.path.exists(args.eval_json):
        prev = json.load(open(args.eval_json))
        out["episodes"], out["timing"] = prev["episodes"], prev["timing"]
    for name in names:
        t_pol = time.time()
        n_query, ms_sum, steps_total = 0, 0.0, 0
        for b, init in enumerate(bank):
            _, q0 = reset_batch(init)
            q0a = q0[:, :6].clone()
            started = torch.full((N,), -1, dtype=torch.long, device=dev)
            lifted = torch.zeros(N, dtype=torch.bool, device=dev)
            t_succ = torch.full((N,), -1, dtype=torch.long, device=dev)
            done = torch.zeros(N, dtype=torch.bool, device=dev)
            min_d = torch.full((N,), 9.0, device=dev)
            max_fj = torch.zeros(N, device=dev)
            fp0 = torch.cat([part.data.root_pos_w[:, :2] - origins[:, :2], fixture.data.root_pos_w[:, :2] - origins[:, :2]], -1)
            chunk, k = None, 0
            t0 = time.time()
            for step in range(args.max_steps):
                qj = robot.data.joint_pos.clone()
                if chunk is None or k >= args.exec_n:
                    imgs = grab_images()
                    state = torch.cat([qj[:, :6], qj[:, FJ:FJ + 1] / FINGER_MAX], -1).cpu().numpy().astype(np.float32)
                    acts, ms = policy_query(name, imgs, state)
                    if args.dump_obs and b == 0 and step < 200:
                        os.makedirs(args.dump_obs, exist_ok=True)
                        np.savez_compressed(os.path.join(args.dump_obs, f"{name}_q{step:03d}.npz"), state=state,
                                            acts=acts, **{k: v[:4] for k, v in imgs.items()})
                    n_query += 1
                    ms_sum += ms
                    chunk, k = torch.from_numpy(acts).to(dev).float(), 0
                a = chunk[:, k]
                k += 1
                if args.action_mode == "delta":
                    arm = qj[:, :6] + a[:, :6].clamp(-MAX_DQ, MAX_DQ)
                else:
                    arm = qj[:, :6] + (a[:, :6] - qj[:, :6]).clamp(-MAX_DQ, MAX_DQ)
                fing = a[:, 6].clamp(0, 1) * FINGER_MAX
                arm = torch.where(done.unsqueeze(-1), qj[:, :6], arm)  # finished envs hold still, gripper open
                fing = torch.where(done, torch.zeros_like(fing), fing)
                rend = args.sparse_render <= 0 or k > args.exec_n - args.sparse_render
                physics_step(arm, fing, render=rend)
                qn = robot.data.joint_pos
                moved = (qn[:, :6] - q0a).abs().max(-1).values > 0.10
                started = torch.where((started < 0) & moved, torch.full_like(started, step + 1), started)
                tp, _ = tcp_pose()
                pp = part.data.root_pos_w
                in_hand = (pp - tp).norm(dim=-1) < 0.04
                min_d = torch.minimum(min_d, (pp - tp).norm(dim=-1))
                max_fj = torch.maximum(max_fj, qn[:, FJ])
                lifted |= in_hand & (pp[:, 2] - PART_H / 2 > 0.02)
                ok = seated()[0] & (qn[:, FJ] < 0.4)
                t_succ = torch.where(ok & ~done, torch.full_like(t_succ, step + 1), t_succ)
                done |= ok
                if bool(done.all()):
                    break
            steps_total += step + 1
            wall = time.time() - t0
            ok_end, xy, _, _ = seated()
            tp, _ = tcp_pose()
            pp = part.data.root_pos_w
            in_hand = ((pp - tp).norm(dim=-1) < 0.04) & (pp[:, 2] - PART_H / 2 > 0.005)
            near_fix = (pp[:, :2] - fixture.data.root_pos_w[:, :2]).norm(dim=-1) < 0.06
            for i in range(N):
                succ = bool(t_succ[i] >= 0)
                if succ:
                    fail = None
                elif started[i] < 0 or (started[i] > 60 and not lifted[i]):
                    fail = "never_started"
                elif not lifted[i]:
                    fail = "grasp_fail"
                elif in_hand[i]:
                    fail = "timeout_holding"
                elif near_fix[i]:
                    fail = "insert_fail"
                else:
                    fail = "drop"
                out["episodes"].append(dict(
                    policy=name, state_id=b * N + i, batch=b, env=i, kind=init["kind"][i], success=succ,
                    t_success_s=round(t_succ[i].item() * DT, 2) if succ else None, fail=fail,
                    started_s=round(started[i].item() * DT, 2) if started[i] >= 0 else None, lifted=bool(lifted[i]),
                    xy_err_mm=round(xy[i].item() * 1000, 1), min_tcp_part_mm=round(min_d[i].item() * 1000, 1),
                    max_finger=round(max_fj[i].item(), 3),
                    fingerprint=[round(v, 4) for v in fp0[i].tolist()]))
            n_ok = int((t_succ >= 0).sum())
            print(f"[eval] {name} batch {b}: {n_ok}/{N} success, {step + 1} steps, {wall:.1f}s wall", flush=True)
        tw = time.time() - t_pol
        out["timing"].append(dict(policy=name, wall_s=round(tw, 1), episodes=N * len(bank), sim_steps=steps_total,
                                  queries=n_query, server_ms_mean=round(ms_sum / max(1, n_query), 1)))
        print(f"[eval] {name}: {tw:.1f}s for {N * len(bank)} episodes, server {ms_sum / max(1, n_query):.1f} ms/query",
              flush=True)
        if args.eval_json:
            with open(args.eval_json, "w") as f:
                json.dump(out, f, indent=0)


if args.policy_url:
    t_e = time.time()
    run_eval()
    print(f"[eval] total {time.time() - t_e:.1f}s", flush=True)
    import sys
    sys.stdout.flush()
    os._exit(0)

stats = dict(episodes=0, success=0, grasp=0, first_try_grasp=0, empty_closes=0, drops=0, retries=0,
             fail_reasons={}, xy_err_mm=[], yaw_err_deg=[], z_err_mm=[], ep_len_s=[], batch_wall_s=[])
t_all = time.time()
bank_log = []
for b in range(args.num_batches):
    init, _ = reset_batch(_bank["batches"][b] if args.bank_in else None)
    bank_log.append(init)
    pause_left = torch.zeros(N, dtype=torch.long, device=dev)
    n_paused_steps = 0
    sm = SM()
    rec = [dict(q=[], qd=[], act=[], dact=[], exec=[], phase=[], img={k: [] for k in cams}) for _ in range(N)]
    recording = torch.ones(N, dtype=torch.bool, device=dev)
    ep_len = torch.zeros(N, dtype=torch.long, device=dev)
    prev_finger_cmd = torch.zeros(N, device=dev)
    t0 = time.time()
    for step in range(args.max_steps):
        imgs = grab_images() if cams else None
        qj = robot.data.joint_pos.clone()
        arm_clean, grip, st = expert(sm)
        fine = (st == S_LOOK) | (st == S_DESCEND) | (st == S_LIFT) | (st == S_PAUSE) | (st == S_INSERT)
        noise = torch.randn(N, 6, device=dev) * torch.where(fine, args.noise_fine, args.noise).unsqueeze(-1)
        active = (st != S_DONE) & (st != S_FAIL) & (st != S_CLOSE) & (st != S_RELEASE)
        arm_exec = qj[:, :6] + ((arm_clean - qj[:, :6]) + noise * active.unsqueeze(-1)).clamp(-MAX_DQ, MAX_DQ)
        if args.pause_prob > 0:  # emulated tele-op hesitation: hold the arm still for a few steps
            can_pause = (st == S_APPROACH) | (st == S_TRANSIT) | (st == S_DESCEND) | (st == S_INSERT) | \
                (st == S_LIFT) | (st == S_RETREAT) | (st == S_PAUSE)
            start_p = (pause_left == 0) & can_pause & (torch.rand(N, device=dev) < args.pause_prob)
            pause_left = torch.where(start_p, torch.randint(PAUSE_MIN, PAUSE_MAX + 1, (N,), device=dev), pause_left)
            paused = pause_left > 0
            n_paused_steps += int((paused & recording).sum())
            arm_exec = torch.where(paused.unsqueeze(-1), qj[:, :6], arm_exec)
            pause_left = (pause_left - 1).clamp_min(0)
        finger_cmd = grip * FINGER_MAX
        if args.debug_env >= 0 and st[args.debug_env] in (S_PAUSE, S_INSERT, S_RELEASE):
            e = args.debug_env
            bt = part.data.root_pos_w + mu.quat_apply(part.data.root_quat_w, torch.tensor([0, 0, -PART_H / 2], device=dev).repeat(N, 1))
            rp, _ = mu.subtract_frame_transforms(fixture.data.root_pos_w, fixture.data.root_quat_w, bt)
            tp, tq = tcp_pose()
            rt, _ = mu.subtract_frame_transforms(fixture.data.root_pos_w, fixture.data.root_quat_w, tp)
            print(f"  [ins] step {step} {NAMES[st[e]]} bottom_in_fix {[round(v*1000,1) for v in rp[e].tolist()]}mm "
                  f"tcp_in_fix {[round(v*1000,1) for v in rt[e].tolist()]}mm fj {qj[e,FJ]:.3f} "
                  f"g_yaw {math.degrees(gripper_yaw(tq)[e].item()):.1f} fix_yaw {math.degrees(yaw_of(fixture.data.root_quat_w)[e].item()):.1f} "
                  f"part_yaw {math.degrees(yaw_of(part.data.root_quat_w)[e].item()):.1f}", flush=True)
        if args.debug_env >= 0 and step % 5 == 0:
            e = args.debug_env
            tp, _ = tcp_pose()
            print(f"  step {step:3d} env{e} {NAMES[st[e]]:9s} tcp {[round(v,3) for v in (tp[e]-origins[e]).tolist()]} "
                  f"part {[round(v,3) for v in (part.data.root_pos_w[e]-origins[e]).tolist()]} fj {qj[e,FJ]:.3f} "
                  f"fix {[round(v,3) for v in (fixture.data.root_pos_w[e]-origins[e]).tolist()]} "
                  f"tilt {math.degrees(math.acos(max(-1.0, min(1.0, mu.quat_apply(part.data.root_quat_w[e:e+1], torch.tensor([[0, 0, 1.0]], device=dev))[0, 2].item())))):.1f}",
                  flush=True)
        # record (obs_t, action_t) for envs still recording
        rec_np = recording.cpu().numpy()
        qn, an, en = qj.cpu().numpy(), arm_clean.cpu().numpy(), arm_exec.cpu().numpy()
        gn, stn = grip.cpu().numpy(), st.cpu().numpy()
        for i in np.nonzero(rec_np)[0]:
            r = rec[i]
            state = np.concatenate([qn[i, :6], [qn[i, FJ] / FINGER_MAX]]).astype(np.float32)
            act = np.concatenate([an[i], [gn[i]]]).astype(np.float32)
            r["q"].append(state)
            r["act"].append(act)
            r["dact"].append(act - np.concatenate([qn[i, :6], [prev_finger_cmd[i].item() / FINGER_MAX]]).astype(np.float32))
            r["exec"].append(np.concatenate([en[i], [gn[i]]]).astype(np.float32))
            r["phase"].append(int(stn[i]))
            if imgs:
                for k in cams:
                    r["img"][k].append(imgs[k][i])
        ep_len += recording.long()
        # the first frame in DONE is the goal frame (arm home, part seated): stop recording after it
        recording &= ~((st == S_DONE) | (st == S_FAIL))
        prev_finger_cmd = finger_cmd
        physics_step(arm_exec, finger_cmd, render=bool(cams))
        if not recording.any():
            break
    wall = time.time() - t0
    ok, xy, yaw_e, z_e = seated()
    done = sm.state == S_DONE
    succ = ok & done
    stats["batch_wall_s"].append(wall)
    stats["episodes"] += N
    stats["success"] += int(succ.sum())
    stats["grasp"] += int(sm.ever_grasped.sum())
    stats["first_try_grasp"] += int((sm.ever_grasped & (sm.retries == 0)).sum())
    stats["empty_closes"] += int(sm.empty_closes.sum())
    stats["drops"] += int(sm.drops.sum())
    stats["insert_blocked"] = stats.get("insert_blocked", 0) + int((sm.slips > 0).sum())
    stats["regrasp_after_failed_seat"] = stats.get("regrasp_after_failed_seat", 0) + int(sm.regrasps.sum())
    stats["success_first_attempt"] = stats.get("success_first_attempt", 0) + int((succ & (sm.retries == 0)).sum())
    stats["retries"] += int(sm.retries.sum())
    gstats = stats.setdefault("groups", {str(g): dict(cfg=GROUPS[g], n=0, success=0, grasp=0, tilt=[]) for g in range(len(GROUPS))})
    for i in range(N):
        gs = gstats[str(GROUP[i].item())]
        gs["n"] += 1
        gs["success"] += int(succ[i])
        gs["grasp"] += int(sm.ever_grasped[i])
        if not math.isnan(sm.tilt_lift[i].item()):
            gs["tilt"].append(round(sm.tilt_lift[i].item(), 1))
    for i in range(N):
        if succ[i]:
            stats["xy_err_mm"].append(round(xy[i].item() * 1000, 2))
            stats["yaw_err_deg"].append(round(math.degrees(yaw_e[i].item()), 2))
            stats["z_err_mm"].append(round(z_e[i].item() * 1000, 2))
            stats["ep_len_s"].append(round(ep_len[i].item() * DT, 2))
        else:
            if sm.state[i] == S_FAIL:
                reason = "fail_after_retries"
            elif not done[i]:
                reason = f"timeout_in_{NAMES[sm.state[i]]}"
            else:
                reason = "not_seated"
            stats["fail_reasons"][reason] = stats["fail_reasons"].get(reason, 0) + 1
            if reason == "not_seated":
                print(f"    env{i} not seated: xy {xy[i]*1000:.1f}mm z {z_e[i]*1000:.1f}mm yaw {math.degrees(yaw_e[i]):.1f}",
                      flush=True)
    if args.save_dir:
        for i in range(N):
            if (not succ[i] and not args.save_failures) or n_saved >= args.save_max:
                continue
            r = rec[i]
            data = dict(state=np.stack(r["q"]), action=np.stack(r["act"]), action_delta=np.stack(r["dact"]),
                        action_exec=np.stack(r["exec"]), phase=np.array(r["phase"], np.int16),
                        xy_err=np.float32(xy[i].item()), yaw_err=np.float32(yaw_e[i].item()),
                        fps=np.int16(POLICY_HZ), success=np.bool_(succ[i].item()),
                        style=np.str_(args.style), kind=np.str_(init["kind"][i]),
                        init_part_xy=np.array(init["part_xy"][i], np.float32),
                        init_fix_xy=np.array(init["fix_xy"][i], np.float32),
                        init_fix_yaw=np.float32(init["fix_yaw"][i]))
            for k in cams:
                data[f"img_{k}"] = np.stack(r["img"][k])
            path = os.path.join(args.save_dir, f"ep_s{args.seed}_b{b:03d}_e{i:03d}.npz")
            with save_lock:
                save_q.append((path, data))
            n_saved += 1
    stats["paused_steps"] = stats.get("paused_steps", 0) + n_paused_steps
    kinds = stats.setdefault("by_kind", {})
    for i in range(N):
        kd = kinds.setdefault(init["kind"][i], dict(n=0, success=0))
        kd["n"] += 1
        kd["success"] += int(succ[i])
    print(f"[batch {b}] wall {wall:.1f}s steps {step+1} success {int(succ.sum())}/{N} grasped {int(sm.ever_grasped.sum())} "
          f"states {[NAMES[s] for s in sm.state.tolist()]}", flush=True)

total = time.time() - t_all
if args.save_dir:
    with save_lock:
        save_q.append("STOP")
    wt.join()
total_w = time.time() - t_all
s = stats
s["total_wall_s"] = round(total_w, 1)
s["episodes_per_hour"] = round(s["episodes"] / total_w * 3600, 1)
s["successes_per_hour"] = round(s["success"] / total_w * 3600, 1)
s["sim_wall_only_eps_per_hour"] = round(s["episodes"] / sum(s["batch_wall_s"]) * 3600, 1)
s["args"] = vars(args)
summary = {k: v for k, v in s.items() if k not in ("xy_err_mm", "yaw_err_deg", "z_err_mm", "ep_len_s", "args")}
summary["groups"] = {g: dict(cfg=v["cfg"], n=v["n"], success=v["success"], grasp=v["grasp"],
                             tilt_at_lift_mean=round(float(np.mean(v["tilt"])), 1) if v["tilt"] else None,
                             tilt_at_lift_max=round(float(np.max(v["tilt"])), 1) if v["tilt"] else None)
                      for g, v in s.get("groups", {}).items()}
for k in ("xy_err_mm", "yaw_err_deg", "z_err_mm", "ep_len_s"):
    if s[k]:
        summary[k + "_mean"] = round(float(np.mean(s[k])), 2)
        summary[k + "_max"] = round(float(np.max(s[k])), 2)
print("[standin] SUMMARY", json.dumps(summary), flush=True)
if args.bank_out:
    with open(args.bank_out, "w") as f:
        json.dump(dict(seed=args.seed, num_envs=N, ood_frac=args.ood_frac, recovery_frac=args.recovery_frac,
                       batches=bank_log), f)
    print("[standin] bank written:", args.bank_out, flush=True)
if args.stats_json:
    with open(args.stats_json, "w") as f:
        json.dump(s, f, indent=1, default=str)
# app.close() hangs for many minutes on this machine (Isaac Sim 5.1 headless); exit hard after flushing.
import sys
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
