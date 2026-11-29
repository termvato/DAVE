"""Code-as-policy rehearsal on the Isaac stand-in (27 Nov 2026, night).

A hand-written controller that sees only the WRIST camera + joint state (TCP pose by forward kinematics) picks the
square part and seats it in the pocket. A small learned net (cap_net.py) turns each wrist image into part / pocket
pose estimates in the gripper frame; the controller fuses them in the world frame and runs scripted skills.
Scene, physics and the privileged expert are copied from ../standin_gen.py (not imported: that script runs at import).

Modes
  --mode gen   : drive the SAME controller with privileged estimates + injected errors (so the camera visits the
                 states the controller will visit, incl. offsets and failed inserts) and save labelled wrist images.
  --mode eval  : closed loop on a logged bank of initial states. --ctrl expert (privileged expert, no noise),
                 cap_priv (this controller with perfect estimates = controller ceiling), cap (perception net).

Run from the project root, e.g.
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/cap/cap_standin.py --headless --mode gen \
      --num_envs 64 --num_batches 3 --seed 101 --cam_rot_jitter_deg 1.0 --out_dir data/cap/percep
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/cap/cap_standin.py --headless --mode eval --ctrl cap \
      --weights data/cap/capnet.pt --bank_in isaac_standin/cap/bank_eval160.json --eval_json X.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["gen", "eval"], required=True)
parser.add_argument("--ctrl", choices=["expert", "cap", "cap_priv"], default="cap")
parser.add_argument("--weights", default=None)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--num_batches", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=500)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--bank_in", default=None)
parser.add_argument("--out_dir", default=None, help="gen: write perception shards here")
parser.add_argument("--save_every", type=int, default=2)
parser.add_argument("--jpeg_q", type=int, default=90)
parser.add_argument("--jpeg_eval", type=int, default=1, help="eval: JPEG round trip before the net (as in training)")
parser.add_argument("--cam_rot_jitter_deg", type=float, default=0.0, help="per-env wrist camera rotation jitter")
parser.add_argument("--cam_trans_scale", type=float, default=1.0, help="x the stand-in's +-5 mm wrist cam jitter")
parser.add_argument("--bad_insert_frac", type=float, default=0.15, help="gen: share of episodes with a 5-9 mm insert error")
parser.add_argument("--inhand", choices=["nominal", "perceived"], default="perceived",
                    help="in-hand part offset: perceived (net; truth in gen/cap_priv) or nominal (centred under the TCP)")
parser.add_argument("--pocket_refine", type=int, default=0, help="cap: also fuse pocket estimates while holding (PAUSE)")
parser.add_argument("--max_retries", type=int, default=3)
parser.add_argument("--z_prior", type=int, default=1,
                    help="v2: use the known table plane: part on the table -> centre at PART_H/2, fixture floor at its "
                         "known height (snap estimates within 12 / 8 mm); grasp never below the table clearance")
parser.add_argument("--release_gap", type=float, default=0.007, help="v2: controller releases this high above the "
                    "pocket floor (v1 and the expert: 0.004; fingers met the walls when the pocket z was 3 mm low)")
parser.add_argument("--eval_json", default=None)
parser.add_argument("--tag", default="")
parser.add_argument("--debug_env", type=int, default=-1)
parser.add_argument("--sheet", default=None, help="save a PNG contact sheet of env 0's wrist view at phase changes")
parser.add_argument("--ood_frac", type=float, default=0.0)
# physics / geometry: standin_gen.py defaults
parser.add_argument("--physics_hz", type=int, default=120)
parser.add_argument("--part_iters", type=int, default=16)
parser.add_argument("--robot_iters", type=int, default=16)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--preshape", type=float, default=0.5)
parser.add_argument("--tip_clear", type=float, default=0.008)
parser.add_argument("--part", choices=["square", "cylinder"], default="square")
parser.add_argument("--part_half", type=float, default=0.015)
parser.add_argument("--part_height", type=float, default=0.05)
parser.add_argument("--wall_h", type=float, default=0.014)
parser.add_argument("--clearance", type=float, default=0.003)
parser.add_argument("--img", type=int, default=224)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.bank_in:
    _bank = json.load(open(args.bank_in))
    assert _bank["num_envs"] == args.num_envs, "use the bank's num_envs (camera jitter is per env slot)"
    args.seed = _bank["seed"]
    args.num_batches = len(_bank["batches"])
NEED_CAM = args.mode == "gen" or args.ctrl == "cap" or args.sheet is not None
args.enable_cameras = NEED_CAM
app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.sim.simulation_cfg import PhysxCfg, SimulationCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG  # noqa: E402

torch.manual_seed(args.seed)
np.random.seed(args.seed)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- geometry constants (as standin_gen.py)
POLICY_HZ = 20
DECIM = args.physics_hz // POLICY_HZ
DT = 1.0 / POLICY_HZ
MAX_DQ = 0.05
FINGER_MAX = 0.785
TCP_OFFSET = (0.0, 0.0, 0.200)
PART_H = args.part_height
PART_S = args.part_half
INNER = PART_S + args.clearance
WALL_T, WALL_H, BASE_T, BASE_HALF = 0.015, args.wall_h, 0.01, 0.06
FLOOR_Z = BASE_T
GRASP_BELOW_TOP = 0.021
RELEASE_GAP = 0.004
HOME_TCP = (-0.70, 0.0, 0.38)
SIDE_CAMS = {"left_cam": (-1.25, -0.55, 0.55), "right_cam": (-1.25, 0.55, 0.55)}
HOME_YAW = math.pi / 2
EMPTY_FJ = FINGER_MAX - 0.03  # finger_joint above this = nothing between the pads
PART_REGION = (-0.71, -0.22)
FIX_REGION = (-0.71, 0.22)
FIXTURE_USD = os.path.join(HERE, "..", "assets", f"fixture_{int(INNER * 1e4)}.usda")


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


if not os.path.exists(FIXTURE_USD):
    build_fixture_usd(FIXTURE_USD)

# ---------------------------------------------------------------- scene (as standin_gen.py, wrist camera only)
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
for name, (k, d) in {"shoulder": (10000.0, 300.0), "elbow": (6000.0, 180.0), "wrist": (2500.0, 75.0)}.items():
    robot_cfg.actuators[name] = robot_cfg.actuators[name].replace(stiffness=k, damping=d)
robot_cfg.actuators["gripper_finger"] = ImplicitActuatorCfg(
    joint_names_expr=[".*_inner_finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=10.0,
    stiffness=10.0, damping=0.05, friction=0.0, armature=0.0)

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


if NEED_CAM:
    tilt = math.atan2(0.085, 0.30)
    SceneCfg.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/WristCam",
        spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955, clipping_range=(0.02, 3.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.085, 0.06), rot=(math.cos(tilt / 2), math.sin(tilt / 2), 0, 0),
                                        convention="ros"),
        update_period=0.0, height=args.img, width=args.img, data_types=["rgb"], update_latest_camera_pose=True)

physx = PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2, friction_offset_threshold=0.01,
                 friction_correlation_distance=0.00625, gpu_max_rigid_contact_count=2**21,
                 gpu_max_rigid_patch_count=2**20)
sim = sim_utils.SimulationContext(SimulationCfg(dt=1.0 / args.physics_hz, render_interval=DECIM, physx=physx,
                                                device=args.device))
scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=2.5, replicate_physics=False))
CAM_JITTER = []
if NEED_CAM:
    # Same random draws as standin_gen.py (side cams drawn and discarded) so env slot i gets the same +-5 mm wrist
    # translation jitter for the same seed; optional extra rotation jitter from a separate generator.
    import omni.usd
    from pxr import Gf
    _st = omni.usd.get_context().get_stage()
    _g = torch.Generator().manual_seed(args.seed)
    _gr = torch.Generator().manual_seed(args.seed + 4242)
    for _i in range(args.num_envs):
        for _n in SIDE_CAMS:
            torch.rand(1, 3, generator=_g)
            torch.rand(1, 3, generator=_g)
        _pr = _st.GetPrimAtPath(f"/World/envs/env_{_i}/Robot/wrist_3_link/WristCam")
        _tr = _pr.GetAttribute("xformOp:translate").Get()
        _d = ((torch.rand(3, generator=_g) - 0.5) * 0.01 * args.cam_trans_scale).tolist()
        _pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(_tr[0] + _d[0], _tr[1] + _d[1], _tr[2] + _d[2]))
        _r = ((torch.rand(3, generator=_gr) * 2 - 1) * args.cam_rot_jitter_deg).tolist()
        if args.cam_rot_jitter_deg > 0:
            _o = _pr.GetAttribute("xformOp:orient").Get()
            _rot = (Gf.Rotation(Gf.Vec3d(1, 0, 0), _r[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), _r[1])
                    * Gf.Rotation(Gf.Vec3d(0, 0, 1), _r[2]))
            _qn = Gf.Quatd(_o.GetReal(), Gf.Vec3d(*_o.GetImaginary())) * _rot.GetQuat()
            _pr.GetAttribute("xformOp:orient").Set(type(_o)(_qn.GetReal(), *_qn.GetImaginary()))
        CAM_JITTER.append(dict(trans_mm=[round(v * 1000, 2) for v in _d], rot_deg=[round(v, 2) for v in _r]
                               if args.cam_rot_jitter_deg > 0 else [0, 0, 0]))
sim.reset()

robot = scene["robot"]
part = scene["part"]
fixture = scene["fixture"]
N = scene.num_envs
dev = sim.device
origins = scene.env_origins
ARM = list(range(6))
FJ = robot.joint_names.index("finger_joint")
W3 = robot.body_names.index("wrist_3_link")
JAC_IDX = W3 - 1
tcp_off = torch.tensor(TCP_OFFSET, device=dev).repeat(N, 1)
cam = scene["wrist_cam"] if NEED_CAM else None

mat = robot.root_physx_view.get_material_properties()
mat[..., 0] = args.friction
mat[..., 1] = args.friction
robot.root_physx_view.set_material_properties(mat, torch.arange(N, dtype=torch.int32))
INNER_J = [robot.joint_names.index(n) for n in ("left_inner_finger_joint", "right_inner_finger_joint")]
PAD_J = [robot.joint_names.index(n) for n in ("left_inner_finger_pad_joint", "right_inner_finger_pad_joint")]
k_in = torch.full((N, 2), 10.0, device=dev)
robot.write_joint_stiffness_to_sim(k_in, joint_ids=INNER_J)
robot.write_joint_damping_to_sim(torch.full((N, 2), 0.05, device=dev), joint_ids=INNER_J)
robot.write_joint_stiffness_to_sim(torch.zeros(N, 2, device=dev), joint_ids=PAD_J)
robot.write_joint_damping_to_sim(torch.zeros(N, 2, device=dev), joint_ids=PAD_J)
print(f"[cap] mode={args.mode} ctrl={args.ctrl} envs={N} cam={NEED_CAM} part={args.part} seed={args.seed}", flush=True)


# ---------------------------------------------------------------- kinematics helpers (as standin_gen.py)
def down_quat(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    z = torch.zeros_like(c)
    R = torch.stack([torch.stack([c, s, z], -1), torch.stack([s, -c, z], -1),
                     torch.stack([z, z, -torch.ones_like(c)], -1)], -1)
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
    w3_des_p = tcp_des_p - mu.quat_apply(tcp_des_q, tcp_off)
    cur_p = robot.data.body_pos_w[:, W3]
    cur_q = robot.data.body_quat_w[:, W3]
    pe, re = mu.compute_pose_error(cur_p, cur_q, w3_des_p, tcp_des_q, rot_error_type="axis_angle")
    err = torch.cat([pe, re], -1).unsqueeze(-1)
    J = robot.root_physx_view.get_jacobians()[:, JAC_IDX, :, :6]
    JJt = J @ J.transpose(1, 2) + (lam ** 2) * torch.eye(6, device=dev)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, err)).squeeze(-1)


def limit_target(cur_p, cur_q, des_p, des_q, vmax, wmax=1.5, vxy_min=0.15):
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
    q = mu.quat_mul(mu.quat_from_angle_axis(aa.norm(dim=-1), aa / aa.norm(dim=-1, keepdim=True).clamp_min(1e-9)),
                    cur_q)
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


# ---------------------------------------------------------------- privileged expert (copied from standin_gen.py)
S_APPROACH, S_LOOK, S_DESCEND, S_CLOSE, S_LIFT, S_TRANSIT, S_PAUSE, S_INSERT, S_RELEASE, S_RETREAT, S_HOME, \
    S_DONE, S_RETRY, S_FAIL = range(14)
MAX_RETRIES_EXPERT = 2


class SM:
    def __init__(self):
        self.state = torch.zeros(N, dtype=torch.long, device=dev)
        self.timer = torch.zeros(N, dtype=torch.long, device=dev)
        self.retries = torch.zeros(N, dtype=torch.long, device=dev)
        self.grasp_z = torch.zeros(N, device=dev)
        self.off_z_ref = torch.zeros(N, device=dev)
        self.empty_closes = torch.zeros(N, dtype=torch.long, device=dev)
        self.drops = torch.zeros(N, dtype=torch.long, device=dev)

    def set(self, mask, s):
        self.state = torch.where(mask, torch.full_like(self.state, s), self.state)
        self.timer = torch.where(mask, torch.zeros_like(self.timer), self.timer)


def expert(sm: SM):
    st = sm.state
    tcp_p, tcp_q = tcp_pose()
    part_p, part_q = part.data.root_pos_w, part.data.root_quat_w
    fix_p, fix_q = fixture.data.root_pos_w, fixture.data.root_quat_w
    qj = robot.data.joint_pos
    fj = qj[:, FJ]
    fjv = robot.data.joint_vel[:, FJ].abs()
    part_yaw, fix_yaw, g_yaw = yaw_of(part_q), yaw_of(fix_q), gripper_yaw(tcp_q)
    quarter = math.pi / 2
    k = torch.round(wrap(HOME_YAW - part_yaw) / quarter)
    yaw_grasp = part_yaw + k * quarter
    above_part = part_p.clone()
    above_part[:, 2] = part_p[:, 2] + PART_H / 2 + 0.10
    grasp_pt = part_p.clone()
    grasp_pt[:, 2] = torch.maximum(part_p[:, 2] + PART_H / 2 - GRASP_BELOW_TOP,
                                   part_p[:, 2] - PART_H / 2 + 0.011 + args.tip_clear)
    bottom = part_p + mu.quat_apply(part_q, torch.tensor([0, 0, -PART_H / 2], device=dev).repeat(N, 1))
    off_xy = tcp_p[:, :2] - bottom[:, :2]
    off_z = tcp_p[:, 2] - bottom[:, 2]
    rel_yaw = wrap(part_yaw - g_yaw)
    m = torch.round(wrap(g_yaw + rel_yaw - fix_yaw) / quarter)
    yaw_place = fix_yaw + m * quarter - rel_yaw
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

    pre = args.preshape / FINGER_MAX
    sel(st == S_APPROACH, above_part, yaw_grasp, 0.5, pre)
    sel(st == S_LOOK, above_part, yaw_grasp, 0.1, pre)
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
    des_q = down_quat(des_yaw)
    cmd_p, cmd_q = limit_target(tcp_p, tcp_q, des_p, des_q, vmax)
    dq = ik_step(cmd_p, cmd_q)
    hold = (st == S_CLOSE) | (st == S_RELEASE) | (st == S_DONE) | (st == S_FAIL)
    dq = torch.where(hold.unsqueeze(-1), torch.zeros_like(dq), dq)
    home_dq = (HOME_Q[:6].unsqueeze(0) - qj[:, :6]).clamp(-MAX_DQ, MAX_DQ)
    dq = torch.where((st == S_HOME).unsqueeze(-1), home_dq, dq)
    dq = dq.clamp(-MAX_DQ, MAX_DQ)
    arm = qj[:, :6] + dq
    sm.timer += 1
    t = sm.timer
    pos_err = (des_p - tcp_p).norm(dim=-1)
    yaw_err = wrap(des_yaw - g_yaw).abs()
    reached = (pos_err < 0.006) & (yaw_err < 0.04)
    part_in_hand = (part_p - tcp_p).norm(dim=-1) < 0.04
    part_lifted = part_p[:, 2] - PART_H / 2 > 0.02
    finger_still = fjv < 0.05
    sm.set((st == S_APPROACH) & (reached | (t > 120)), S_LOOK)
    sm.set((st == S_LOOK) & (t >= 8), S_DESCEND)
    m_ = (st == S_DESCEND) & (((des_p - tcp_p).norm(dim=-1) < 0.004) | (t > 80))
    sm.grasp_z = torch.where(m_, tcp_p[:, 2], sm.grasp_z)
    sm.set(m_, S_CLOSE)
    closed = (st == S_CLOSE) & (t >= 8) & (finger_still | (t > 30))
    empty = closed & (fj > EMPTY_FJ)
    sm.empty_closes += empty.long()
    sm.set(closed & ~empty, S_LIFT)
    sm.set(empty, S_RETRY)
    m_ = (st == S_LIFT) & ((tcp_p[:, 2] > sm.grasp_z + 0.10) | (t > 60))
    ok = part_in_hand & part_lifted
    sm.set(m_ & ok, S_TRANSIT)
    sm.set(m_ & ~ok, S_RETRY)
    drop = ((st == S_TRANSIT) | (st == S_PAUSE)) & ~part_in_hand
    sm.drops += drop.long()
    sm.set(drop, S_RETRY)
    sm.set((st == S_TRANSIT) & ~drop & (reached | (t > 120)), S_PAUSE)
    m_ = (st == S_PAUSE) & ~drop & (((t >= 6) & (pos_err < 0.003)) | (t >= 30))
    sm.off_z_ref = torch.where(m_, off_z, sm.off_z_ref)
    sm.set(m_, S_INSERT)
    slip = (st == S_INSERT) & ((sm.off_z_ref - off_z) > 0.004)
    m_ = (st == S_INSERT) & (((des_p - tcp_p).norm(dim=-1) < 0.003) | (t > 80) | slip)
    sm.set(m_, S_RELEASE)
    sm.set((st == S_RELEASE) & (t >= 6) & (fj < 0.15), S_RETREAT)
    m_ = (st == S_RETREAT) & ((tcp_p[:, 2] > pocket[:, 2] + 0.22) | (t > 60))
    redo = m_ & ~seated()[0] & (sm.retries < MAX_RETRIES_EXPERT)
    sm.retries += redo.long()
    sm.set(redo, S_APPROACH)
    sm.set(m_ & ~redo, S_HOME)
    sm.set((st == S_HOME) & (((HOME_Q[:6] - qj[:, :6]).abs().max(dim=-1).values < 0.02) | (t > 80)), S_DONE)
    m_ = (st == S_RETRY) & ((tcp_p[:, 2] > part_p[:, 2] + 0.10) | (t > 40))
    sm.retries += m_.long()
    sm.set(m_ & (sm.retries > MAX_RETRIES_EXPERT), S_FAIL)
    sm.set(m_ & (sm.retries <= MAX_RETRIES_EXPERT), S_APPROACH)
    return arm, grip


# ---------------------------------------------------------------- ground truth labels (training / diagnostics only)
def rot_to_G(v, gy):
    c, s = torch.cos(gy), torch.sin(gy)
    return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)


def rot_from_G(v, gy):
    c, s = torch.cos(gy), torch.sin(gy)
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)


def truth():
    part_p, part_q = part.data.root_pos_w, part.data.root_quat_w
    fix_p, fix_q = fixture.data.root_pos_w, fixture.data.root_quat_w
    pocket = fix_p.clone()
    pocket[:, 2] += FLOOR_Z
    tcp_p, tcp_q = tcp_pose()
    return dict(part_p=part_p, part_yaw=yaw_of(part_q), pocket_p=pocket, pocket_yaw=yaw_of(fix_q), tcp_p=tcp_p,
                gy=gripper_yaw(tcp_q))


def project(p):
    pc = mu.quat_apply(mu.quat_inv(cam.data.quat_w_ros), p - cam.data.pos_w)
    K = cam.data.intrinsic_matrices
    z = pc[:, 2].clamp_min(1e-4)
    u = K[:, 0, 0] * pc[:, 0] / z + K[:, 0, 2]
    v = K[:, 1, 1] * pc[:, 1] / z + K[:, 1, 2]
    W = args.img
    vis = (pc[:, 2] > 0.03) & (u > 2) & (u < W - 2) & (v > 2) & (v < W - 2)
    return vis, (p - cam.data.pos_w).norm(dim=-1), u, v


def labels():
    T = truth()
    gy, tcp = T["gy"], T["tcp_p"]
    part_rel = rot_to_G(T["part_p"] - tcp, gy)
    pocket_rel = rot_to_G(T["pocket_p"] - tcp, gy)
    pv, pd, pu, pvv = project(T["part_p"])
    kv, kd, ku, kvv = project(T["pocket_p"])
    in_hand = ((T["part_p"] - tcp).norm(dim=-1) < 0.04) & (T["part_p"][:, 2] - PART_H / 2 > 0.01)
    return dict(part_rel=part_rel, part_psi=wrap(T["part_yaw"] - gy), part_vis=pv, part_dist=pd,
                pocket_rel=pocket_rel, pocket_psi=wrap(T["pocket_yaw"] - gy), pocket_vis=kv, pocket_dist=kd,
                seated=seated()[0], in_hand=in_hand, tcp_z=tcp[:, 2], gy=gy, part_uv=torch.stack([pu, pvv], -1),
                pocket_uv=torch.stack([ku, kvv], -1))


# ---------------------------------------------------------------- perception net
net = None
if args.mode == "eval" and args.ctrl == "cap":
    from cap_net import CapNet, decode
    net = CapNet(pretrained=False, img=args.img).to(dev)
    sd = torch.load(args.weights, map_location=dev)
    net.load_state_dict(sd["model"] if "model" in sd else sd)
    net.eval()
    net = net.to(memory_format=torch.channels_last)
POOL = ThreadPoolExecutor(16)


def jpeg_roundtrip(imgs_np):
    def f(im):
        ok, buf = cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.stack(list(POOL.map(f, imgs_np)))


def grab_wrist():
    return cam.data.output["rgb"][..., :3].to(torch.uint8)


PERC_MS = []


@torch.no_grad()
def perceive():
    """Run the net on the current wrist image of every env. Returns world-frame observations."""
    t0 = time.time()
    img = grab_wrist()
    if args.jpeg_eval:
        img = torch.from_numpy(jpeg_roundtrip(img.cpu().numpy())).to(dev)
    tcp_p, tcp_q = tcp_pose()
    gy = gripper_yaw(tcp_q)
    closure = robot.data.joint_pos[:, FJ] / FINGER_MAX
    out = decode(net(img, torch.stack([tcp_p[:, 2], closure], -1)))
    torch.cuda.synchronize()
    PERC_MS.append((time.time() - t0) * 1000)
    return dict(part_p=tcp_p + rot_from_G(out["part_p"], gy), part_y4=4 * (out["part_psi"] + gy),
                part_vis=out["part_vis"] > 0.5, pocket_p=tcp_p + rot_from_G(out["pocket_p"], gy),
                pocket_y4=4 * (out["pocket_psi"] + gy), pocket_vis=out["pocket_vis"] > 0.5,
                seated=out["seated"], in_hand=out["in_hand"], part_rel=out["part_p"], part_psi=out["part_psi"])


# ---------------------------------------------------------------- the code-as-policy controller
(C_VIEW0, C_GO_POCKET, C_LOOK_POCKET, C_GO_PART, C_LOOK_PART, C_DESCEND, C_CLOSE, C_LIFT, C_TRANSIT, C_PAUSE,
 C_INSERT, C_RELEASE, C_RETREAT, C_VERIFY, C_HOME, C_DONE, C_RETRY_UP, C_SEARCH, C_FAIL) = range(19)
CNAMES = ["view0", "go_pocket", "look_pocket", "go_part", "look_part", "descend", "close", "lift", "transit", "pause",
          "insert", "release", "retreat", "verify", "home", "done", "retry_up", "search", "fail"]
PART_OBS = (C_VIEW0, C_GO_PART, C_LOOK_PART, C_VERIFY)
POCKET_OBS = (C_VIEW0, C_GO_POCKET, C_LOOK_POCKET)
COARSE = (C_VIEW0, C_GO_POCKET, C_GO_PART, C_SEARCH, C_RETRY_UP, C_HOME)


def isin(st, phases):
    m = torch.zeros_like(st, dtype=torch.bool)
    for p in phases:
        m |= st == p
    return m


def unit(a):
    return torch.stack([torch.cos(a), torch.sin(a)], -1)


class Ctrl:
    def __init__(self):
        z = lambda: torch.zeros(N, device=dev)  # noqa: E731
        zl = lambda: torch.zeros(N, dtype=torch.long, device=dev)  # noqa: E731
        self.state, self.timer, self.prev = zl(), zl(), zl() - 1
        self.retries, self.empty_closes, self.drops, self.verify_fail = zl(), zl(), zl(), zl()
        self.part_est = torch.tensor([*PART_REGION, PART_H / 2], device=dev).repeat(N, 1) + origins
        self.pocket_est = torch.tensor([*FIX_REGION, FLOOR_Z], device=dev).repeat(N, 1) + origins
        self.part_y4 = unit(z())
        self.pocket_y4 = unit(z())
        self.part_n, self.pocket_n = zl(), zl()
        self.pocket_frozen = torch.zeros(N, dtype=torch.bool, device=dev)
        self.grasp_z, self.grasp_part_z, self.retry_z = z(), z(), z()
        self.inhand_off = torch.zeros(N, 3, device=dev)  # G frame: TCP minus part bottom centre
        self.inhand_psi, self.inhand_n = z(), zl()
        self.seat_acc, self.seat_n = z(), zl()
        self.q_hold = robot.data.joint_pos[:, :6].clone()
        gen = args.mode == "gen"
        U = lambda lo, hi: torch.empty(N, device=dev).uniform_(lo, hi)  # noqa: E731
        self.hover_part = U(0.07, 0.14) if gen else torch.full((N,), 0.10, device=dev)
        self.hover_pocket = U(0.11, 0.18) if gen else torch.full((N,), 0.14, device=dev)
        self.part_bias = torch.zeros(N, 4, device=dev)
        self.pocket_bias = torch.zeros(N, 4, device=dev)
        self.bad = torch.rand(N, device=dev) < args.bad_insert_frac if gen else torch.zeros(N, dtype=torch.bool,
                                                                                             device=dev)
        # diagnostics: estimate errors at the moment each estimate is frozen (first attempt)
        self.diag_pocket = torch.full((N, 3), float("nan"), device=dev)  # xy mm, z mm, yaw deg
        self.diag_part = torch.full((N, 3), float("nan"), device=dev)
        self.verify_fp = zl()
        self.verify_fn = zl()

    def set(self, mask, s):
        self.state = torch.where(mask, torch.full_like(self.state, s), self.state)
        self.timer = torch.where(mask, torch.zeros_like(self.timer), self.timer)


def draw_bias(n, sxy, sz, syaw_deg):
    b = torch.randn(n, 4, device=dev)
    return b * torch.tensor([sxy, sxy, sz, math.radians(syaw_deg)], device=dev)


def ctrl_step(c: Ctrl):
    st = c.state
    T = truth()
    tcp_p, tcp_q = tcp_pose()
    gy = gripper_yaw(tcp_q)
    qj = robot.data.joint_pos
    fj = qj[:, FJ]
    fjv = robot.data.joint_vel[:, FJ].abs()
    quarter = math.pi / 2
    entered = st != c.prev

    # ---- estimates
    if args.mode == "gen":
        changed = entered
        coarse = isin(st, COARSE)
        nb = torch.where(coarse.unsqueeze(-1), draw_bias(N, 0.015, 0.004, 8), draw_bias(N, 0.0015, 0.0015, 2))
        c.part_bias = torch.where(changed.unsqueeze(-1), nb, c.part_bias)
        c.pocket_bias = torch.where((changed & isin(st, POCKET_OBS)).unsqueeze(-1), nb, c.pocket_bias)
    if args.mode == "gen" or args.ctrl == "cap_priv":
        obs = dict(part_p=T["part_p"] + c.part_bias[:, :3], part_y4=4 * (T["part_yaw"] + c.part_bias[:, 3]),
                   part_vis=torch.ones(N, dtype=torch.bool, device=dev),
                   pocket_p=T["pocket_p"] + c.pocket_bias[:, :3],
                   pocket_y4=4 * (T["pocket_yaw"] + c.pocket_bias[:, 3]),
                   pocket_vis=torch.ones(N, dtype=torch.bool, device=dev), seated=seated()[0].float(),
                   part_rel=rot_to_G(T["part_p"] - T["tcp_p"], T["gy"]), part_psi=wrap(T["part_yaw"] - T["gy"]),
                   in_hand=(((T["part_p"] - T["tcp_p"]).norm(dim=-1) < 0.04)
                            & (T["part_p"][:, 2] - PART_H / 2 > 0.01)).float())
        alpha_min = 1.0
    else:
        obs = perceive()
        alpha_min = 0.25
    upd = isin(st, PART_OBS + ((C_DESCEND,) if args.mode == "gen" else ())) & obs["part_vis"]
    a = torch.where(c.part_n == 0, torch.ones(N, device=dev), (1.0 / (c.part_n + 1).float()).clamp_min(alpha_min))
    a = torch.where(upd, a, torch.zeros_like(a)).unsqueeze(-1)
    c.part_est = c.part_est + a * (obs["part_p"] - c.part_est)
    c.part_y4 = F.normalize(c.part_y4 + a * (unit(obs["part_y4"]) - c.part_y4))
    c.part_n += upd.long()
    pocket_phases = POCKET_OBS + ((C_PAUSE,) if args.pocket_refine else ())
    upd = isin(st, pocket_phases) & obs["pocket_vis"] & (~c.pocket_frozen | (st == C_PAUSE))
    a = torch.where(c.pocket_n == 0, torch.ones(N, device=dev),
                    (1.0 / (c.pocket_n + 1).float()).clamp_min(alpha_min))
    a = torch.where(upd, a, torch.zeros_like(a)).unsqueeze(-1)
    c.pocket_est = c.pocket_est + a * (obs["pocket_p"] - c.pocket_est)
    c.pocket_y4 = F.normalize(c.pocket_y4 + a * (unit(obs["pocket_y4"]) - c.pocket_y4))
    c.pocket_n += upd.long()
    if args.inhand == "perceived":
        upd = isin(st, (C_TRANSIT, C_PAUSE)) & obs["part_vis"] & (obs["in_hand"] > 0.5)
        off = -obs["part_rel"]
        off[:, 2] += PART_H / 2
        a = torch.where(c.inhand_n == 0, torch.ones(N, device=dev), (1.0 / (c.inhand_n + 1).float()).clamp_min(0.2))
        a = torch.where(upd, a, torch.zeros_like(a))
        c.inhand_off = c.inhand_off + a.unsqueeze(-1) * (off - c.inhand_off)
        c.inhand_psi = c.inhand_psi + a * wrap(obs["part_psi"] - c.inhand_psi)
        c.inhand_n += upd.long()
    upd = (st == C_VERIFY)
    c.seat_acc += torch.where(upd, obs["seated"].float(), torch.zeros(N, device=dev))
    c.seat_n += upd.long()
    c.prev = st.clone()

    # ---- targets
    if args.z_prior:
        pz = c.part_est[:, 2] - origins[:, 2]
        c.part_est[:, 2] = torch.where((pz - PART_H / 2).abs() < 0.012, origins[:, 2] + PART_H / 2, c.part_est[:, 2])
        kz = c.pocket_est[:, 2] - origins[:, 2]
        c.pocket_est[:, 2] = torch.where((kz - FLOOR_Z).abs() < 0.008, origins[:, 2] + FLOOR_Z, c.pocket_est[:, 2])
    part_yaw = torch.atan2(c.part_y4[:, 1], c.part_y4[:, 0]) / 4
    pocket_yaw = torch.atan2(c.pocket_y4[:, 1], c.pocket_y4[:, 0]) / 4
    if args.part == "square":
        yaw_grasp = part_yaw + torch.round(wrap(HOME_YAW - part_yaw) / quarter) * quarter
    else:
        yaw_grasp = torch.full((N,), HOME_YAW, device=dev)
    above_part = c.part_est.clone()
    above_part[:, 2] += PART_H / 2 + c.hover_part
    grasp_pt = c.part_est.clone()
    grasp_pt[:, 2] = torch.maximum(c.part_est[:, 2] + PART_H / 2 - GRASP_BELOW_TOP,
                                   c.part_est[:, 2] - PART_H / 2 + 0.011 + args.tip_clear)
    if args.z_prior:
        grasp_pt[:, 2] = torch.maximum(grasp_pt[:, 2], origins[:, 2] + 0.011 + args.tip_clear)
    if args.inhand == "perceived":
        use = c.inhand_n > 0
        off_w = rot_from_G(c.inhand_off, gy)
        nominal_z = c.grasp_z - (c.grasp_part_z - PART_H / 2)
        off_xy = torch.where(use.unsqueeze(-1), off_w[:, :2], torch.zeros(N, 2, device=dev))
        off_z = torch.where(use, off_w[:, 2], nominal_z)
        rel_yaw = torch.where(use, c.inhand_psi, torch.zeros(N, device=dev)) if args.part == "square" else \
            torch.zeros(N, device=dev)
    else:
        off_xy = torch.zeros(N, 2, device=dev)
        off_z = c.grasp_z - (c.grasp_part_z - PART_H / 2)
        rel_yaw = torch.zeros(N, device=dev)
    m = torch.round(wrap(gy + rel_yaw - pocket_yaw) / quarter)
    yaw_place = pocket_yaw + m * quarter - rel_yaw
    # hover above the pocket with the gripper already at the yaw it will place with (nominal grasp: rel_yaw 0)
    yaw_hover = pocket_yaw + torch.round(wrap(HOME_YAW - pocket_yaw) / quarter) * quarter
    dyaw = wrap(yaw_place - gy)
    cs, sn = torch.cos(dyaw), torch.sin(dyaw)
    off_rot = torch.stack([cs * off_xy[:, 0] - sn * off_xy[:, 1], sn * off_xy[:, 0] + cs * off_xy[:, 1]], -1)
    place_tcp = torch.zeros_like(tcp_p)
    place_tcp[:, :2] = c.pocket_est[:, :2] + off_rot
    place_tcp[:, 2] = c.pocket_est[:, 2] + args.release_gap + off_z
    above_place = place_tcp.clone()
    above_place[:, 2] += 0.10
    pocket_hover = c.pocket_est.clone()
    pocket_hover[:, 2] += c.hover_pocket

    des_p = tcp_p.clone()
    des_yaw = gy.clone()
    vmax = torch.zeros(N, device=dev)
    pre = args.preshape / FINGER_MAX
    grip = torch.full((N,), pre, device=dev)

    def sel(mask, p=None, yaw=None, v=None, g=None):
        nonlocal des_p, des_yaw, vmax, grip
        if p is not None:
            des_p = torch.where(mask.unsqueeze(-1), p, des_p)
        if yaw is not None:
            des_yaw = torch.where(mask, yaw, des_yaw)
        if v is not None:
            vmax = torch.where(mask, torch.full_like(vmax, v), vmax)
        if g is not None:
            grip = torch.where(mask, torch.full_like(grip, g), grip)

    sel(st == C_GO_POCKET, pocket_hover, yaw_hover, 0.5)
    sel(st == C_LOOK_POCKET, pocket_hover, yaw_hover, 0.1)
    sel(st == C_GO_PART, above_part, yaw_grasp, 0.5)
    sel(st == C_LOOK_PART, above_part, yaw_grasp, 0.1)
    near = (tcp_p[:, 2] - grasp_pt[:, 2]) < 0.03
    sel(st == C_DESCEND, grasp_pt, yaw_grasp, 0.25)
    sel((st == C_DESCEND) & near, v=0.08)
    sel(st == C_CLOSE, g=1.0)
    lift_p = tcp_p.clone()
    lift_p[:, 2] = c.grasp_z + 0.12
    sel(st == C_LIFT, lift_p, None, 0.25, 1.0)
    sel(st == C_TRANSIT, above_place, yaw_place, 0.5, 1.0)
    sel(st == C_PAUSE, above_place, yaw_place, 0.05, 1.0)
    sel(st == C_INSERT, place_tcp, yaw_place, 0.08, 1.0)
    bottom_z = tcp_p[:, 2] - off_z
    sel((st == C_INSERT) & ((bottom_z - c.pocket_est[:, 2]) < WALL_H + 0.01), v=0.04)
    sel(st == C_RELEASE, g=0.0)
    up = tcp_p.clone()
    up[:, 2] = c.pocket_est[:, 2] + c.hover_pocket
    sel(st == C_RETREAT, up, None, 0.3, 0.0)
    sel(st == C_VERIFY, g=0.0)
    rz = tcp_p.clone()
    rz[:, 2] = c.retry_z
    sel(st == C_RETRY_UP, rz, None, 0.3, 0.0)
    sel(isin(st, (C_HOME, C_DONE, C_FAIL, C_SEARCH)), g=0.0)

    des_q = down_quat(des_yaw)
    cmd_p, cmd_q = limit_target(tcp_p, tcp_q, des_p, des_q, vmax)
    dq = ik_step(cmd_p, cmd_q)
    hold = isin(st, (C_VIEW0, C_CLOSE, C_RELEASE, C_VERIFY, C_DONE))
    home_dq = (HOME_Q[:6].unsqueeze(0) - qj[:, :6]).clamp(-MAX_DQ, MAX_DQ)
    dq = torch.where(isin(st, (C_HOME, C_SEARCH, C_FAIL)).unsqueeze(-1), home_dq, dq)
    arm = qj[:, :6] + dq.clamp(-MAX_DQ, MAX_DQ)
    # holds keep the joint COMMAND latched (as on the real arm, where a zero delta leaves the command unchanged);
    # re-targeting the measured joints let the arm drift ~3 cm while the fingers closed
    c.q_hold = torch.where((entered & hold).unsqueeze(-1), qj[:, :6], c.q_hold)
    arm = torch.where(hold.unsqueeze(-1), qj[:, :6] + (c.q_hold - qj[:, :6]).clamp(-MAX_DQ, MAX_DQ), arm)

    # ---- transitions
    c.timer += 1
    t = c.timer
    pos_err = (des_p - tcp_p).norm(dim=-1)
    reached = (pos_err < 0.006) & (wrap(des_yaw - gy).abs() < 0.04)
    near_go = (pos_err < 0.012) & (wrap(des_yaw - gy).abs() < 0.08)  # GO targets move with the estimates
    home_reached = (HOME_Q[:6] - qj[:, :6]).abs().max(dim=-1).values < 0.02
    lost = fj > EMPTY_FJ
    m_ = (st == C_VIEW0) & (t >= 3)
    c.set(m_ & ~c.pocket_frozen, C_GO_POCKET)
    c.set(m_ & c.pocket_frozen, C_GO_PART)
    m_ = (st == C_GO_POCKET) & (near_go | (t > 120))
    c.pocket_n = torch.where(m_ & (c.pocket_n > 0) & (args.ctrl == "cap"), torch.zeros_like(c.pocket_n), c.pocket_n)
    c.set(m_, C_LOOK_POCKET)
    m_ = (st == C_LOOK_POCKET) & ((((t >= 6) & (pos_err < 0.004))) | (t >= 30))
    perr = torch.stack([(c.pocket_est[:, :2] - T["pocket_p"][:, :2]).norm(dim=-1) * 1000,
                        (c.pocket_est[:, 2] - T["pocket_p"][:, 2]) * 1000,
                        torch.rad2deg((wrap(4 * (pocket_yaw - T["pocket_yaw"])) / 4).abs())], -1)
    c.diag_pocket = torch.where((m_ & torch.isnan(c.diag_pocket[:, 0])).unsqueeze(-1), perr, c.diag_pocket)
    c.pocket_frozen |= m_
    c.set(m_, C_GO_PART)
    m_ = (st == C_GO_PART) & (near_go | (t > 120))
    c.part_n = torch.where(m_ & (args.ctrl == "cap"), torch.zeros_like(c.part_n), c.part_n)
    c.set(m_, C_LOOK_PART)
    m_ = (st == C_LOOK_PART) & ((((t >= 6) & (pos_err < 0.004))) | (t >= 30))
    perr = torch.stack([(c.part_est[:, :2] - T["part_p"][:, :2]).norm(dim=-1) * 1000,
                        (c.part_est[:, 2] - T["part_p"][:, 2]) * 1000,
                        torch.rad2deg((wrap(4 * (part_yaw - T["part_yaw"])) / 4).abs())], -1)
    c.diag_part = torch.where((m_ & torch.isnan(c.diag_part[:, 0])).unsqueeze(-1), perr, c.diag_part)
    unseen = m_ & (c.part_n == 0) & (args.ctrl == "cap")
    c.set(unseen, C_SEARCH)
    c.set(m_ & ~unseen, C_DESCEND)
    m_ = (st == C_DESCEND) & (((grasp_pt - tcp_p).norm(dim=-1) < 0.004) | (t > 80))
    c.grasp_z = torch.where(m_, tcp_p[:, 2], c.grasp_z)
    c.grasp_part_z = torch.where(m_, c.part_est[:, 2], c.grasp_part_z)
    c.set(m_, C_CLOSE)
    closed = (st == C_CLOSE) & (t >= 8) & ((fjv < 0.05) | (t > 30))
    empty = closed & lost
    c.empty_closes += empty.long()
    c.retry_z = torch.where(empty, tcp_p[:, 2] + 0.10, c.retry_z)
    c.set(empty, C_RETRY_UP)
    c.inhand_n = torch.where(closed & ~empty, torch.zeros_like(c.inhand_n), c.inhand_n)  # new grasp
    c.set(closed & ~empty, C_LIFT)
    m_ = (st == C_LIFT) & ((tcp_p[:, 2] > c.grasp_z + 0.10) | (t > 60))
    gone = (isin(st, (C_LIFT, C_TRANSIT, C_PAUSE)) & lost & (t > 3)) | (m_ & lost)
    c.drops += gone.long()
    c.retry_z = torch.where(gone, tcp_p[:, 2] + 0.05, c.retry_z)
    c.set(gone, C_RETRY_UP)
    if args.mode == "gen":  # insert error for this attempt: 1 mm normally, 5 to 9 mm in "bad" episodes
        ok_ = m_ & ~gone
        ang = torch.rand(N, device=dev) * 2 * math.pi
        mag = torch.where(c.bad, torch.empty(N, device=dev).uniform_(0.005, 0.009), torch.zeros(N, device=dev))
        b = torch.randn(N, 2, device=dev) * 0.001 + torch.stack([torch.cos(ang), torch.sin(ang)], -1) * mag.unsqueeze(-1)
        newp = T["pocket_p"].clone()
        newp[:, :2] += b
        c.pocket_est = torch.where(ok_.unsqueeze(-1), newp, c.pocket_est)
        c.bad &= ~ok_  # only the first attempt is spoiled
    c.set(m_ & ~gone, C_TRANSIT)
    c.set((st == C_TRANSIT) & ~gone & (reached | (t > 120)), C_PAUSE)
    c.set((st == C_PAUSE) & ~gone & (((t >= 6) & (pos_err < 0.003)) | (t >= 30)), C_INSERT)
    c.set((st == C_INSERT) & (((place_tcp - tcp_p).norm(dim=-1) < 0.003) | (t > 80)), C_RELEASE)
    c.set((st == C_RELEASE) & (((t >= 6) & (fj < 0.15)) | (t >= 25)), C_RETREAT)  # v2: timeout if blocked
    m_ = (st == C_RETREAT) & ((tcp_p[:, 2] > c.pocket_est[:, 2] + c.hover_pocket - 0.01) | (t > 60))
    c.part_n = torch.where(m_, torch.zeros_like(c.part_n), c.part_n)
    c.seat_acc = torch.where(m_, torch.zeros_like(c.seat_acc), c.seat_acc)
    c.seat_n = torch.where(m_, torch.zeros_like(c.seat_n), c.seat_n)
    c.set(m_, C_VERIFY)
    m_ = (st == C_VERIFY) & (t >= 4)
    said = c.seat_acc / c.seat_n.clamp_min(1) > 0.5
    true_seat = seated()[0]
    c.verify_fp += (m_ & said & ~true_seat).long()
    c.verify_fn += (m_ & ~said & true_seat).long()
    c.set(m_ & said, C_HOME)
    redo = m_ & ~said
    c.verify_fail += redo.long()
    c.retries += redo.long()
    give_up = redo & (c.retries > args.max_retries)
    c.set(give_up, C_FAIL)
    c.set(redo & ~give_up & (c.part_n > 0), C_GO_PART)
    c.set(redo & ~give_up & (c.part_n == 0), C_SEARCH)
    m_ = (st == C_RETRY_UP) & ((tcp_p[:, 2] > c.retry_z - 0.01) | (t > 40))
    c.retries += m_.long()
    give_up = m_ & (c.retries > args.max_retries)
    c.set(give_up, C_FAIL)
    c.part_n = torch.where(m_ & ~give_up & (args.ctrl == "cap"), torch.zeros_like(c.part_n), c.part_n)
    c.set(m_ & ~give_up, C_GO_PART)
    m_ = (st == C_SEARCH) & (home_reached | (t > 80))
    c.part_n = torch.where(m_, torch.zeros_like(c.part_n), c.part_n)
    c.set(m_, C_VIEW0)
    c.set((st == C_HOME) & (home_reached | (t > 80)), C_DONE)
    if args.debug_env >= 0 and int(st[args.debug_env]) != int(c.state[args.debug_env]):
        e = args.debug_env
        print(f"  env{e} {CNAMES[int(st[e])]} -> {CNAMES[int(c.state[e])]} tcp "
              f"{[round(v, 3) for v in (tcp_p[e] - origins[e]).tolist()]} part_est "
              f"{[round(v, 3) for v in (c.part_est[e] - origins[e]).tolist()]} part "
              f"{[round(v, 3) for v in (T['part_p'][e] - origins[e]).tolist()]} pocket_est "
              f"{[round(v, 3) for v in (c.pocket_est[e] - origins[e]).tolist()]} pocket "
              f"{[round(v, 3) for v in (T['pocket_p'][e] - origins[e]).tolist()]} fj {fj[e]:.3f}", flush=True)
    return arm, grip * FINGER_MAX


class F:  # tiny helpers
    @staticmethod
    def pad(x):
        return x

    @staticmethod
    def normalize(v):
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


# ---------------------------------------------------------------- randomisation / reset (as standin_gen.py)
def set_lights(L):
    import omni.usd
    from pxr import Gf
    stage = omni.usd.get_context().get_stage()
    stage.GetPrimAtPath("/World/dome").GetAttribute("inputs:intensity").Set(L["dome"])
    stage.GetPrimAtPath("/World/dome").GetAttribute("inputs:color").Set(Gf.Vec3f(*L["tint"]))
    stage.GetPrimAtPath("/World/sun").GetAttribute("inputs:intensity").Set(L["sun"])


def sample_init():
    U = lambda lo, hi: torch.empty(N, device=dev).uniform_(lo, hi)  # noqa: E731
    dq0 = (torch.rand(N, 6, device=dev) - 0.5) * 0.06
    part_xy = torch.stack([U(-0.82, -0.60), U(-0.32, -0.12)], -1)
    part_yaw = U(-math.pi, math.pi)
    fix_xy = torch.stack([U(-0.82, -0.60), U(0.12, 0.32)], -1)
    fix_yaw = U(-math.pi / 4, math.pi / 4)
    kind = ["nominal"] * N
    lights = dict(dome=float(np.random.uniform(800, 2500)), tint=np.random.uniform(0.75, 1.0, 3).tolist(),
                  sun=float(np.random.uniform(500, 3000)))
    return dict(dq0=dq0.tolist(), part_xy=part_xy.tolist(), part_yaw=part_yaw.tolist(), fix_xy=fix_xy.tolist(),
                fix_yaw=fix_yaw.tolist(), kind=kind, lights=lights)


def reset_batch(init=None):
    init = init or sample_init()
    Tt = lambda k: torch.tensor(init[k], device=dev, dtype=torch.float32)  # noqa: E731
    ids = torch.arange(N, device=dev)
    q0 = robot.data.default_joint_pos.clone()
    q0[:] = HOME_Q
    q0[:, :6] += Tt("dq0")
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    robot.set_joint_position_target(q0)
    z = torch.zeros(N, device=dev)
    pp = torch.zeros(N, 7, device=dev)
    pp[:, :2] = Tt("part_xy")
    pp[:, 2] = PART_H / 2 + 0.002
    pp[:, 3:7] = mu.quat_from_euler_xyz(z, z, Tt("part_yaw"))
    pp[:, :3] += origins
    part.write_root_pose_to_sim(pp, ids)
    part.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    fp = torch.zeros(N, 7, device=dev)
    fp[:, :2] = Tt("fix_xy")
    fp[:, 3:7] = mu.quat_from_euler_xyz(z, z, Tt("fix_yaw"))
    fp[:, :3] += origins
    fixture.write_root_pose_to_sim(fp, ids)
    fixture.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    scene.reset()
    if NEED_CAM:
        set_lights(init["lights"])
    for _ in range(3):
        physics_step(q0[:, :6], torch.zeros(N, device=dev), render=False)
    if NEED_CAM:
        for _ in range(3):
            sim.render()
        scene.update(0.0)
    return init, q0


# ---------------------------------------------------------------- main loop
def run():
    out = dict(meta=dict(mode=args.mode, ctrl=args.ctrl, tag=args.tag, bank=args.bank_in, num_envs=N,
                         max_steps=args.max_steps, weights=args.weights, inhand=args.inhand,
                         pocket_refine=args.pocket_refine, cam_rot_jitter_deg=args.cam_rot_jitter_deg,
                         z_prior=args.z_prior, release_gap=args.release_gap,
                         cam_trans_scale=args.cam_trans_scale, part=args.part, jpeg_eval=args.jpeg_eval,
                         success_def="part seated (xy < clearance+2 mm, z within 4 mm, tilt < 8 deg) AND finger_joint "
                                     "< 0.4 rad; time = first such step (same as standin_gen.py run_eval)"),
               episodes=[], batches=[])
    sheet = []
    n_img = 0
    for b in range(args.num_batches):
        init, q0 = reset_batch(_bank["batches"][b] if args.bank_in else None)
        q0a = q0[:, :6].clone()
        c = Ctrl() if args.ctrl != "expert" or args.mode == "gen" else None
        sm = SM() if c is None else None
        started = torch.full((N,), -1, dtype=torch.long, device=dev)
        lifted = torch.zeros(N, dtype=torch.bool, device=dev)
        t_succ = torch.full((N,), -1, dtype=torch.long, device=dev)
        fp0 = torch.cat([part.data.root_pos_w[:, :2] - origins[:, :2],
                         fixture.data.root_pos_w[:, :2] - origins[:, :2]], -1)
        recs = []  # gen: (futures, label rows)
        t0 = time.time()
        for step in range(args.max_steps):
            if c is not None:
                if args.mode == "gen" and (step % args.save_every == 0 or bool((c.state == C_VIEW0).any())):
                    active = ~isin(c.state, (C_DONE, C_FAIL))
                    if step % args.save_every != 0:
                        active &= c.state == C_VIEW0
                    idx = torch.nonzero(active).squeeze(-1)
                    if len(idx):
                        L = labels()
                        imgs = grab_wrist()[idx].cpu().numpy()
                        futs = [POOL.submit(lambda im: cv2.imencode(".jpg", im[..., ::-1], [
                            cv2.IMWRITE_JPEG_QUALITY, args.jpeg_q])[1].tobytes(), im) for im in imgs]
                        rows = {k: v[idx].float().cpu().numpy() for k, v in L.items()}
                        rows["phase"] = c.state[idx].cpu().numpy()
                        rows["env"] = idx.cpu().numpy()
                        rows["step"] = np.full(len(idx), step)
                        rows["closure"] = (robot.data.joint_pos[idx, FJ] / FINGER_MAX).cpu().numpy()
                        recs.append((futs, rows))
                if args.sheet and b == 0 and (step == 0 or int(c.state[0]) != int(c.prev[0])):
                    sheet.append((CNAMES[int(c.state[0])], grab_wrist()[0].cpu().numpy()))
                arm, fing = ctrl_step(c)
                fin = isin(c.state, (C_DONE, C_FAIL))
            else:
                arm, grip = expert(sm)
                fing = grip * FINGER_MAX
                fin = (sm.state == S_DONE) | (sm.state == S_FAIL)
            physics_step(arm, fing, render=NEED_CAM)
            qn = robot.data.joint_pos
            moved = (qn[:, :6] - q0a).abs().max(-1).values > 0.10
            started = torch.where((started < 0) & moved, torch.full_like(started, step + 1), started)
            tp, _ = tcp_pose()
            pp = part.data.root_pos_w
            lifted |= ((pp - tp).norm(dim=-1) < 0.04) & (pp[:, 2] - PART_H / 2 > 0.02)
            ok = seated()[0] & (qn[:, FJ] < 0.4)
            t_succ = torch.where(ok & (t_succ < 0), torch.full_like(t_succ, step + 1), t_succ)
            if bool(fin.all()):
                break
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
            elif started[i] < 0:
                fail = "never_started"
            elif not lifted[i]:
                fail = "grasp_fail"
            elif in_hand[i]:
                fail = "timeout_holding"
            elif near_fix[i]:
                fail = "insert_fail"
            else:
                fail = "drop"
            ep = dict(ctrl=args.ctrl, tag=args.tag, state_id=b * N + i, batch=b, env=i, kind=init["kind"][i],
                      success=succ, t_success_s=round(t_succ[i].item() * DT, 2) if succ else None, fail=fail,
                      seated_at_end=bool(ok_end[i]), xy_err_mm=round(xy[i].item() * 1000, 1), lifted=bool(lifted[i]),
                      fingerprint=[round(v, 4) for v in fp0[i].tolist()])
            if c is not None:
                ep.update(final_phase=CNAMES[int(c.state[i])], retries=int(c.retries[i]),
                          empty_closes=int(c.empty_closes[i]), drops=int(c.drops[i]),
                          verify_fail=int(c.verify_fail[i]), verify_fp=int(c.verify_fp[i]),
                          verify_fn=int(c.verify_fn[i]),
                          pocket_err_at_freeze=[round(v, 2) for v in c.diag_pocket[i].tolist()],
                          part_err_at_look=[round(v, 2) for v in c.diag_part[i].tolist()])
            else:
                ep.update(retries=int(sm.retries[i]), empty_closes=int(sm.empty_closes[i]), drops=int(sm.drops[i]))
            if CAM_JITTER:
                ep["cam_jitter"] = CAM_JITTER[i]
            out["episodes"].append(ep)
        n_ok = int((t_succ >= 0).sum())
        out["batches"].append(dict(batch=b, steps=step + 1, wall_s=round(wall, 1), success=n_ok))
        print(f"[cap] {args.ctrl} batch {b}: {n_ok}/{N} success, {step + 1} steps, {wall:.1f}s wall"
              + (f", perception {np.mean(PERC_MS):.1f} ms/step" if PERC_MS else ""), flush=True)
        if c is not None:
            from collections import Counter
            print("   final phases", dict(Counter(CNAMES[s] for s in c.state.tolist())), flush=True)
        if args.mode == "gen" and recs:
            jp, offs = [], [0]
            cols = {}
            for futs, rows in recs:
                for f_ in futs:
                    bts = f_.result()
                    jp.append(np.frombuffer(bts, np.uint8))
                    offs.append(offs[-1] + len(bts))
                for k, v in rows.items():
                    cols.setdefault(k, []).append(v)
            cols = {k: np.concatenate(v) for k, v in cols.items()}
            os.makedirs(args.out_dir, exist_ok=True)
            path = os.path.join(args.out_dir, f"shard_s{args.seed}_b{b:02d}.npz")
            np.savez(path, jpeg=np.concatenate(jp), offs=np.array(offs, np.int64), batch=np.full(len(jp), b),
                     seed=np.full(len(jp), args.seed), **cols)
            n_img += len(jp)
            print(f"[cap] wrote {len(jp)} images to {path} ({offs[-1] / 1e6:.0f} MB)", flush=True)
    if args.sheet and sheet:
        tiles = []
        for name, im in sheet[:24]:
            im = np.ascontiguousarray(im[..., ::-1])
            cv2.putText(im, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows_ = [np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)]
        cv2.imwrite(args.sheet, np.concatenate(rows_, 0))
    out["meta"]["images_written"] = n_img
    out["meta"]["perception_ms_mean"] = round(float(np.mean(PERC_MS)), 2) if PERC_MS else None
    if args.eval_json:
        with open(args.eval_json, "w") as f:
            json.dump(out, f, indent=0)
    s = [e for e in out["episodes"]]
    print(f"[cap] TOTAL {sum(e['success'] for e in s)}/{len(s)} success", flush=True)


t_all = time.time()
try:
    run()
except Exception:  # never hang in app.close() after an error: exit hard
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
print(f"[cap] total wall {time.time() - t_all:.1f}s", flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
