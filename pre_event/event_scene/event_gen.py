"""Event-like scene on local Isaac Lab 2.3.2: UR10e + Robotiq 2F-140 (no UR12e in the Isaac 5.1 library) with the
event asset pack parts (ISO 4032 nuts, ISO 4017 bolts, ISO 7089 washers; 4 materials), a parametric fixture
(peg or hex pocket), optional room backgrounds from the pack and 3 cameras (wrist, left, right).

Scripted expert = isaac_standin/standin_gen.py's vectorised state machine (privileged poses, joint-space actions
clipped to 0.05 rad per 50 ms step, 20 Hz), generalised to per-env part geometry and grasp type, with latched holds
(report 17: a hold keeps the last joint COMMAND, it does not re-target the measured joints).

Tasks
  lift : grasp, lift 10 cm, carry 20 cm sideways, hold 1 s. Success = part >= 9 cm above its start, in the hand.
  place: grasp, carry to the fixture, seat on a peg (nut/washer bore over a pin) or in a hex pocket (nut), release,
         retreat, home. Success = seated (xy, z, tilt) and gripper open.
Scenarios (part pose at reset; grasp follows from it), chosen at random per env and episode from --scenarios:
  nut_flat (axis up, grasp across flats), nut_side (lying on a flat, grasp across the two faces),
  bolt_lying (grasp the shank, closing across it), bolt_head_down (standing on its head, grasp the shank top),
  washer_flat (grasp across the OD).
Run from pre_event/:
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p event_scene/event_gen.py --headless --kind nut \
      --scenarios nut_flat,nut_side --task lift --num_envs 32 --num_batches 2 --stats_json event_scene/results/X.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--num_batches", type=int, default=2)
parser.add_argument("--max_steps", type=int, default=500, help="policy steps (20 Hz) per episode")
parser.add_argument("--physics_hz", type=int, default=120)
parser.add_argument("--part_iters", type=int, default=16)
parser.add_argument("--robot_iters", type=int, default=16)
parser.add_argument("--pad_friction", type=float, default=1.0, help="friction on all robot shapes (pads)")
parser.add_argument("--kind", choices=["nut", "bolt", "washer"], default="nut")
parser.add_argument("--sizes", type=str, default="M16,M20,M24")
parser.add_argument("--materials", type=str, default="nylon,aluminum,brass,stainless_steel")
parser.add_argument("--washer_std", type=str, default="ISO7089")
parser.add_argument("--scenarios", type=str, default="nut_flat")
parser.add_argument("--task", choices=["lift", "place"], default="lift")
parser.add_argument("--fixture", choices=["peg", "hex"], default="peg")
parser.add_argument("--clearance", type=float, default=0.0015, help="fixture clearance per side [m]")
parser.add_argument("--wall_h", type=float, default=0.006, help="hex pocket depth [m]")
parser.add_argument("--peg_h", type=float, default=0.025, help="peg height above the base plate [m]")
parser.add_argument("--tip_clear", type=float, default=0.004,
                    help="fingertip end height above the support once closed on the part (nuts) [m]")
parser.add_argument("--washer_tip", type=float, default=0.0015, help="fingertip height above the table for washers")
parser.add_argument("--descend_tol", type=float, default=0.004, help="z tolerance to end the descent [m]")
parser.add_argument("--preshape_margin", type=float, default=0.03, help="pre-shape gap = part width + this [m]")
parser.add_argument("--inner_mimic", type=float, default=-1.0,
                    help="inner_finger_joint target = this x finger_joint (0 = stand-in: hold at 0; -1/+1 = mimic so the "
                         "pads stay parallel, as the real 2F-140 linkage does)")
parser.add_argument("--finger_stiffness", type=float, default=None, help="override finger_joint drive stiffness")
parser.add_argument("--noise", type=float, default=0.003)
parser.add_argument("--noise_fine", type=float, default=0.0005)
parser.add_argument("--cameras", action="store_true")
parser.add_argument("--img", type=int, default=224)
parser.add_argument("--rooms", type=str, default="none", help="none | comma list of workshop,office,bay (cycled per env)")
parser.add_argument("--sheet", type=str, default=None, help="contact sheet PNG (needs --cameras)")
parser.add_argument("--sheet_envs", type=int, default=6)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--stats_json", type=str, default=None)
parser.add_argument("--debug_env", type=int, default=-1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.sheet:
    args.cameras = True
if args.cameras:
    args.enable_cameras = True
app = AppLauncher(args).app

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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parts as P  # noqa: E402

torch.manual_seed(args.seed)
np.random.seed(args.seed)

# ---------------------------------------------------------------- constants (same as the stand-in)
POLICY_HZ = 20
DECIM = args.physics_hz // POLICY_HZ
DT = 1.0 / POLICY_HZ
MAX_DQ = 0.05
FINGER_MAX = 0.785
TCP_OFFSET = (0.0, 0.0, 0.200)  # wrist_3_link -> 11 mm above the fingertip ends
TIP_BELOW_TCP = 0.011
GRASP_BELOW_TOP = 0.021
RELEASE_GAP = 0.003
HOME_TCP = (-0.70, 0.0, 0.38)
SIDE_CAMS = {"left_cam": (-1.25, -0.55, 0.55), "right_cam": (-1.25, 0.55, 0.55)}
CAM_TARGET = (-0.70, 0.0, 0.05)
HOME_YAW = math.pi / 2
WALL_T, BASE_T = 0.012, 0.010
SCEN_NAMES = ["nut_flat", "nut_side", "bolt_lying", "bolt_head_down", "washer_flat"]
SCEN_LIST = [SCEN_NAMES.index(s) for s in args.scenarios.split(",")]
for s in SCEN_LIST:
    assert SCEN_NAMES[s].startswith(args.kind), f"scenario {SCEN_NAMES[s]} does not match --kind {args.kind}"
if args.task == "place":
    assert all(SCEN_NAMES[s] in ("nut_flat", "washer_flat") for s in SCEN_LIST), "place: nut_flat / washer_flat only"
    assert not (args.fixture == "hex" and args.kind != "nut"), "hex pocket is for nuts"

# ---------------------------------------------------------------- parts and fixtures (env i -> combo i % len)
COMBOS = [P.find(args.kind, s, m, args.washer_std if args.kind == "washer" else None)
          for s in args.sizes.split(",") for m in args.materials.split(",")]
ASSET_DIR = os.path.join(HERE, "assets")
os.makedirs(ASSET_DIR, exist_ok=True)


def build_fixture_usd(g: dict, kind: str, path: str):
    """Kinematic fixture: base plate + peg (cylinder through the bore) or hex pocket (6 walls, across flats + 2 clr).

    The hex walls use the pack's nut convention: flat normals along local +-y and every 60 deg from there."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    clr = args.clearance
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Fixture")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(1.0)
    col_b, col_w = (0.22, 0.24, 0.28), (0.62, 0.64, 0.68)
    outer = (g.get("flats", g.get("od", 0.03)) / 2 + clr) / math.cos(math.radians(30)) + WALL_T
    half = max(0.05, outer + 0.012)

    def box(name, center, size, rot_deg, color):
        c = UsdGeom.Cube.Define(stage, f"/Fixture/{name}")
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*center))
        xf.AddRotateZOp().Set(float(rot_deg))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    box("base", (0, 0, BASE_T / 2), (2 * half, 2 * half, BASE_T), 0, col_b)
    if kind == "peg":
        r = g["bore"] / 2 - clr if "bore" in g else g["id_"] / 2 - clr
        cyl = UsdGeom.Cylinder.Define(stage, "/Fixture/peg")
        cyl.CreateRadiusAttr(r)
        cyl.CreateHeightAttr(args.peg_h)
        cyl.CreateAxisAttr("Z")
        UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(0, 0, BASE_T + args.peg_h / 2))
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        cyl.CreateDisplayColorAttr([Gf.Vec3f(*col_w)])
    else:
        r_in = g["flats"] / 2 + clr
        length = 2 * (r_in + WALL_T) * math.tan(math.radians(30))
        for i in range(6):
            th = math.pi / 2 + i * math.pi / 3
            rc = r_in + WALL_T / 2
            box(f"wall{i}", (rc * math.cos(th), rc * math.sin(th), BASE_T + args.wall_h / 2),
                (WALL_T, length, args.wall_h), math.degrees(th), col_w)
    stage.GetRootLayer().Save()


FIX_USDS = []
if args.task == "place":
    for g in COMBOS:
        fp = os.path.join(ASSET_DIR, f"fixture_{args.fixture}_{g['kind']}_{g['size']}_c{int(args.clearance * 1e4)}.usda")
        build_fixture_usd(g, args.fixture, fp)
        FIX_USDS.append(fp)

# ---------------------------------------------------------------- rooms (visual only)
ROOM_SRC = {
    # name: (scene file in the pack, room point under the robot base, yaw of the room in the env frame [deg])
    "workshop": ("scenes/workshop/workshop.usda", (-0.6, -0.5), 180.0),
    "office": ("scenes/carpeted_office_furnished/CarpetedOfficeFurnished.usdc", (-1.0, -1.4), 0.0),
    "bay": ("scenes/industrial_bay_walkaround/IndustrialBayWalkaround.usdc", (0.6, -0.4), 180.0),
}
ROOMS = [] if args.rooms == "none" else args.rooms.split(",")
FLOOR_Z = -0.80  # room floor in the env frame (table top at 0)


def build_room_usd(name: str) -> str:
    """Wrapper layer: references a pack scene, places it around the robot cell, strips physics and dome lights."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

    rel, p0, yaw = ROOM_SRC[name]
    src = os.path.join(P.PACK, rel)
    out = os.path.join(ASSET_DIR, f"room_{name}.usda")
    sst = Usd.Stage.Open(src)
    dp = sst.GetDefaultPrim().GetPath()
    st = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Room")
    st.SetDefaultPrim(root.GetPrim())
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    t = (-(c * p0[0] - s * p0[1]), -(s * p0[0] + c * p0[1]), FLOOR_Z)
    # the placement lives on a child: Isaac Lab authors its own xformOp:translate on the spawned (referencing) prim,
    # which would override ops authored on /Room itself
    xf = UsdGeom.Xformable(UsdGeom.Xform.Define(st, "/Room/Placed"))
    xf.AddTranslateOp().Set(Gf.Vec3d(*t))
    xf.AddRotateZOp().Set(yaw)
    inner = st.DefinePrim("/Room/Placed/Src", "Xform")
    inner.GetReferences().AddReference(src)
    n_dome = n_phys = 0
    for p in sst.Traverse():
        if not p.GetPath().HasPrefix(dp):
            continue
        tgt = Sdf.Path("/Room/Placed/Src").AppendPath(p.GetPath().MakeRelativePath(dp))
        if p.IsA(UsdLux.DomeLight) or p.IsA(UsdPhysics.Joint):
            st.OverridePrim(tgt).SetActive(False)
            n_dome += p.IsA(UsdLux.DomeLight)
            continue
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.ArticulationRootAPI,
                    UsdPhysics.MassAPI):
            if p.HasAPI(api):
                st.OverridePrim(tgt).RemoveAPI(api)
                n_phys += 1
    st.GetRootLayer().Save()
    print(f"[event] room {name}: {out} (dome lights off: {n_dome}, physics APIs removed: {n_phys})", flush=True)
    return out


ROOM_USDS = [build_room_usd(r) for r in ROOMS]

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
for name, (k, d) in {"shoulder": (10000.0, 300.0), "elbow": (6000.0, 180.0), "wrist": (2500.0, 75.0)}.items():
    robot_cfg.actuators[name] = robot_cfg.actuators[name].replace(stiffness=k, damping=d)
if args.finger_stiffness is not None:
    robot_cfg.actuators["gripper_drive"] = robot_cfg.actuators["gripper_drive"].replace(stiffness=args.finger_stiffness)
robot_cfg.actuators["gripper_finger"] = ImplicitActuatorCfg(
    joint_names_expr=[".*_inner_finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=10.0,
    stiffness=10.0, damping=0.05, friction=0.0, armature=0.0)

part_rigid = sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=args.part_iters,
                                              solver_velocity_iteration_count=1, max_depenetration_velocity=1.0)
TABLE_TOP_SIZE = (1.4, 1.4, 0.80)
dome_kw = dict(intensity=1500.0, color=(0.9, 0.9, 0.9))
if ROOMS:
    dome_kw = dict(intensity=1000.0, texture_file=os.path.join(
        P.PACK, "scenes/workshop/textures/hdri/tears_of_steel_bridge_4k.hdr"))


@configclass
class SceneCfg(InteractiveSceneCfg):
    dome = AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(**dome_kw))
    sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=2000.0, angle=1.0),
                       init_state=AssetBaseCfg.InitialStateCfg(rot=(0.9239, 0.0, 0.3827, 0.0)))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_TOP_SIZE, collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.004),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.38, 0.3), roughness=0.8)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.45, 0.0, -TABLE_TOP_SIZE[2] / 2)))
    robot = robot_cfg
    part = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Part", spawn=P.spawn_cfg(COMBOS, rigid_props=part_rigid),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.7, -0.2, 0.05)))


if not ROOMS:
    SceneCfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(),
                                   init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, FLOOR_Z)))
else:
    SceneCfg.room = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Room",
                                 spawn=sim_utils.MultiUsdFileCfg(usd_path=ROOM_USDS, random_choice=False))
if FIX_USDS:
    SceneCfg.fixture = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Fixture",
        spawn=sim_utils.MultiUsdFileCfg(
            usd_path=FIX_USDS, random_choice=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True,
                                                         solver_position_iteration_count=args.part_iters),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.004, rest_offset=0.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.7, 0.2, 0.0)))

cam_kw = dict(update_period=0.0, height=args.img, width=args.img, data_types=["rgb"])
if args.cameras:
    tilt = math.atan2(0.085, 0.30)
    SceneCfg.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link/WristCam",
        spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955, clipping_range=(0.02, 20.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.085, 0.06), rot=(math.cos(tilt / 2), math.sin(tilt / 2), 0, 0),
                                        convention="ros"),
        **cam_kw)
    for _n, _eye in SIDE_CAMS.items():
        _R = mu.create_rotation_matrix_from_view(torch.tensor([_eye]), torch.tensor([CAM_TARGET]), "Z", device="cpu")
        _qq = tuple(mu.quat_from_matrix(_R)[0].tolist())
        setattr(SceneCfg, _n, TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/" + _n,
            spawn=sim_utils.PinholeCameraCfg(focal_length=21.0, horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
            offset=TiledCameraCfg.OffsetCfg(pos=_eye, rot=_qq, convention="opengl"), **cam_kw))

physx = PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2, friction_offset_threshold=0.01,
                 friction_correlation_distance=0.00625, gpu_max_rigid_contact_count=2**21,
                 gpu_max_rigid_patch_count=2**20)
sim = sim_utils.SimulationContext(SimulationCfg(dt=1.0 / args.physics_hz, render_interval=DECIM, physx=physx,
                                                device=args.device))
t_build = time.time()
scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=16.0 if ROOMS else 2.5, replicate_physics=False))
if args.cameras:  # per-env side camera jitter, authored before sim.reset() (runtime set_world_poses does not render)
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
            _pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*_e[0].tolist()))
            _pr.GetAttribute("xformOp:orient").Set(Gf.Quatd(_q[0], Gf.Vec3d(*_q[1:])))
sim.reset()
print(f"[event] scene built + reset in {time.time() - t_build:.1f}s", flush=True)
robot = scene["robot"]
part = scene["part"]
fixture = scene["fixture"] if FIX_USDS else None
N = scene.num_envs
dev = sim.device
origins = scene.env_origins
ARM = list(range(6))
FJ = robot.joint_names.index("finger_joint")
INNER_J = [robot.joint_names.index(n) for n in ("left_inner_finger_joint", "right_inner_finger_joint")]
W3 = robot.body_names.index("wrist_3_link")
JAC_IDX = W3 - 1
tcp_off = torch.tensor(TCP_OFFSET, device=dev).repeat(N, 1)
cams = {k: scene[k] for k in ("wrist_cam", "left_cam", "right_cam")} if args.cameras else {}

mat = robot.root_physx_view.get_material_properties()
mat[..., 0] = args.pad_friction
mat[..., 1] = args.pad_friction
robot.root_physx_view.set_material_properties(mat, torch.arange(N, dtype=torch.int32))

# per-env geometry tensors
E = [COMBOS[i % len(COMBOS)] for i in range(N)]
T_ = lambda key, default=0.0: torch.tensor([e.get(key, default) for e in E], device=dev, dtype=torch.float32)
G_H, G_FLATS, G_L, G_D, G_HH, G_OD = T_("height"), T_("flats"), T_("length"), T_("shank_d"), T_("head_h"), T_("od")
G_COMZ = T_("com_z")
print("[event] masses g", [round(m * 1000, 1) for m in part.root_physx_view.get_masses()[:len(COMBOS), 0].tolist()],
      "parts", [e["id"] for e in E[:len(COMBOS)]], flush=True)


# ---------------------------------------------------------------- kinematics helpers (from the stand-in)
def down_quat(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    z = torch.zeros_like(c)
    R = torch.stack([torch.stack([c, s, z], -1), torch.stack([s, -c, z], -1),
                     torch.stack([z, z, -torch.ones_like(c)], -1)], -1)
    return mu.quat_from_matrix(R)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def snap(angle, period, ref):
    """angle + k*period closest to ref."""
    return angle + torch.round(wrap(ref - angle) / period) * period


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
    pe, re = mu.compute_pose_error(robot.data.body_pos_w[:, W3], robot.data.body_quat_w[:, W3], w3_des_p, tcp_des_q,
                                   rot_error_type="axis_angle")
    err = torch.cat([pe, re], -1).unsqueeze(-1)
    J = robot.root_physx_view.get_jacobians()[:, JAC_IDX, :, :6]
    JJt = J @ J.transpose(1, 2) + (lam ** 2) * torch.eye(6, device=dev)
    return (J.transpose(1, 2) @ torch.linalg.solve(JJt, err)).squeeze(-1)


def limit_target(cur_p, cur_q, des_p, des_q, vmax, wmax=1.5, vxy_min=0.15):
    v = vmax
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
        if args.inner_mimic != 0.0:
            robot.set_joint_position_target(
                (args.inner_mimic * robot.data.joint_pos[:, FJ]).unsqueeze(-1).repeat(1, 2), joint_ids=INNER_J)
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


# ---------------------------------------------------------------- finger gap calibration (pad gap vs finger_joint)
def pad_gap_calibration():
    """Pad gap vs finger_joint at the fingertip ENDS and at the pad roots, from the physics poses of the inner finger
    bodies and the fixed USD bounding box of each Fingertip_01 mesh in its body frame (mesh, not collider)."""
    import itertools

    import omni.usd
    from pxr import Usd, UsdGeom
    st = omni.usd.get_context().get_stage()
    corners = {}
    for pr in Usd.PrimRange(st.GetPrimAtPath("/World/envs/env_0/Robot")):
        if pr.GetName() == "Fingertip_01":
            side = "left" if "left_inner_finger" in str(pr.GetPath()) else "right"
            body = pr.GetParent()
            while body and body.GetName() != f"{side}_inner_finger":
                body = body.GetParent()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], useExtentsHint=False)
            r = cache.ComputeRelativeBound(pr, body).ComputeAlignedRange()
            mn, mx = r.GetMin(), r.GetMax()
            corners[side] = torch.tensor([[c[0], c[1], c[2]] for c in itertools.product(*zip(mn, mx))], device=dev,
                                         dtype=torch.float32)
    bl, br = robot.body_names.index("left_inner_finger"), robot.body_names.index("right_inner_finger")
    q_now = robot.data.joint_pos.clone()
    rows = []
    for qf in np.linspace(0.0, FINGER_MAX, 17):
        for _ in range(40):
            physics_step(q_now[:, :6], torch.full((N,), float(qf), device=dev), render=False)
        w3q = robot.data.body_quat_w[0:1, W3].repeat(8, 1)
        w3p = robot.data.body_pos_w[0, W3]
        out = {}
        for side, bi in (("left", bl), ("right", br)):
            cw = robot.data.body_pos_w[0, bi] + mu.quat_apply(robot.data.body_quat_w[0:1, bi].repeat(8, 1), corners[side])
            loc = mu.quat_apply(mu.quat_inv(w3q), cw - w3p)  # corners in the wrist_3 frame (x closing, z along fingers)
            out[side] = loc
        lx, rx = out["left"], out["right"]
        sgn = 1.0 if lx[:, 0].mean() < rx[:, 0].mean() else -1.0
        il, ir = lx[:, 2].argsort(), rx[:, 2].argsort()  # 4 corners furthest along w3 z = fingertip end
        tip_l, tip_r, root_l, root_r = lx[il[4:]], rx[ir[4:]], lx[il[:4]], rx[ir[:4]]
        gap_tip = (sgn * tip_r[:, 0]).min() - (sgn * tip_l[:, 0]).max()
        gap_root = (sgn * root_r[:, 0]).min() - (sgn * root_l[:, 0]).max()
        rows.append((robot.data.joint_pos[0, FJ].item(), gap_tip.item(), gap_root.item(),
                     torch.cat([lx[:, 2], rx[:, 2]]).max().item()))
    for _ in range(40):
        physics_step(q_now[:, :6], torch.zeros(N, device=dev), render=False)
    a = np.array(rows)
    return a[:, 0], a[:, 1], a


CAL_Q, CAL_GAP, CAL_ALL = pad_gap_calibration()
print("[event] pad gap calibration (finger_joint rad, gap at fingertip end mm, gap at pad root mm, tip end along w3 z mm):",
      [(round(r[0], 3), round(r[1] * 1000, 1), round(r[2] * 1000, 1), round(r[3] * 1000, 1)) for r in CAL_ALL], flush=True)
_gq = CAL_GAP[::-1].copy()
_qq = CAL_Q[::-1].copy()
_tz = CAL_ALL[:, 3].copy()  # fingertip end along wrist_3 z vs finger_joint (the tips sweep down as they close)


def tip_below_tcp(qf: torch.Tensor) -> torch.Tensor:
    """How far the fingertip ends sit below the TCP at finger angle qf."""
    return torch.from_numpy(np.interp(qf.cpu().numpy(), CAL_Q, _tz)).to(dev).float() - TCP_OFFSET[2]


def q_of_gap(gap_m: torch.Tensor) -> torch.Tensor:
    """finger_joint that gives this pad gap (monotone interpolation of the calibration)."""
    return torch.from_numpy(np.interp(gap_m.cpu().numpy(), _gq, _qq)).to(dev).float()


# ---------------------------------------------------------------- state machine
S_APPROACH, S_LOOK, S_DESCEND, S_CLOSE, S_LIFT, S_TRANSIT, S_PAUSE, S_INSERT, S_RELEASE, S_RETREAT, S_HOME, \
    S_DONE, S_RETRY, S_FAIL = range(14)
NAMES = ["approach", "look", "descend", "close", "lift", "transit", "pause", "insert", "release", "retreat", "home",
         "done", "retry", "fail"]
MAX_RETRIES = 2


class SM:
    def __init__(self):
        z = lambda dt=torch.long: torch.zeros(N, dtype=dt, device=dev)
        self.state, self.timer, self.retries = z(), z(), z()
        self.grasp_z = z(torch.float)
        self.ever_grasped = z(torch.bool)
        self.empty_closes, self.drops, self.slips, self.regrasps = z(), z(), z(), z()
        self.off_z_ref = z(torch.float)
        self.cmd = robot.data.joint_pos[:, :6].clone()  # latched arm command
        self.lift_ok = z(torch.bool)
        self.lift_rise = torch.full((N,), float("nan"), device=dev)
        self.t_grasp = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.t_done = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.carry_p = torch.zeros(N, 3, device=dev)
        self.close_q = torch.full((N,), -1.0, device=dev)

    def set(self, mask, s):
        self.state = torch.where(mask, torch.full_like(self.state, s), self.state)
        self.timer = torch.where(mask, torch.zeros_like(self.timer), self.timer)


SCEN = torch.zeros(N, dtype=torch.long, device=dev)
START_Z = torch.zeros(N, device=dev)
EZ = torch.tensor([0, 0, 1.0], device=dev)


def _width_guess():
    """Width across the pads per env from the scenario (pose independent)."""
    return torch.where(SCEN == 0, G_FLATS, torch.where(SCEN == 1, G_H, torch.where(SCEN == 4, G_OD, G_D)))


def grasp_spec():
    """Per env from the CURRENT part pose: TCP grasp point (N,3), closing yaw (N), part width across the pads (N),
    part top z (N), part 'bottom' reference point for placing (N,3)."""
    p, qp = part.data.root_pos_w, part.data.root_quat_w
    ez = mu.quat_apply(qp, EZ.repeat(N, 1))
    yaw = yaw_of(qp)
    axis_yaw = torch.atan2(ez[:, 1], ez[:, 0])
    home = torch.full((N,), HOME_YAW, device=dev)
    c = p.clone()
    psi = home.clone()
    width = torch.zeros(N, device=dev)
    top = p[:, 2].clone()
    tcp_z = p[:, 2].clone()
    sup = origins[:, 2]  # table top
    TB = tip_below_tcp(q_of_gap(_width_guess()))  # fingertip ends below the TCP once closed on this part
    # nut_flat: axis up, pads on two opposite flats
    m = SCEN == 0
    cc = p + ez * (G_H / 2).unsqueeze(-1)
    c = torch.where(m.unsqueeze(-1), cc, c)
    psi = torch.where(m, snap(yaw + math.pi / 2, math.pi / 3, home), psi)
    width = torch.where(m, G_FLATS, width)
    tp = p[:, 2] + G_H
    top = torch.where(m, tp, top)
    sup_m = torch.minimum(p[:, 2], tp)  # bottom face (also on a fixture or peg top)
    tcp_z = torch.where(m, torch.maximum(tp - GRASP_BELOW_TOP, sup_m + TB + args.tip_clear), tcp_z)
    # nut_side: lying on a flat, pads on the two end faces (closing along the nut axis)
    m = SCEN == 1
    c = torch.where(m.unsqueeze(-1), cc, c)
    psi = torch.where(m, snap(axis_yaw, math.pi, home), psi)
    width = torch.where(m, G_H, width)
    tp = cc[:, 2] + G_FLATS / 2
    top = torch.where(m, tp, top)
    tcp_z = torch.where(m, torch.maximum(tp - GRASP_BELOW_TOP, cc[:, 2] - G_FLATS / 2 + TB + args.tip_clear), tcp_z)
    # bolt_lying: pads across the shank at the centre of mass (kept 12 mm clear of the head and the tip)
    m = SCEN == 2
    along = torch.minimum(torch.maximum(G_COMZ, -G_L + 0.012), torch.full_like(G_COMZ, -0.012))
    cs = p + ez * along.unsqueeze(-1)
    c = torch.where(m.unsqueeze(-1), cs, c)
    psi = torch.where(m, snap(axis_yaw + math.pi / 2, math.pi, home), psi)
    width = torch.where(m, G_D, width)
    top = torch.where(m, cs[:, 2] + G_D / 2, top)
    tip = torch.maximum(cs[:, 2] - 0.35 * G_D, sup + 0.002)
    tcp_z = torch.where(m, tip + TB, tcp_z)
    # bolt_head_down: standing on the head, shank up; pads on the upper shank
    m = SCEN == 3
    tp = p[:, 2] - ez[:, 2] * G_L  # ez points down here
    c = torch.where(m.unsqueeze(-1), p - ez * (G_L * 0.7).unsqueeze(-1), c)
    width = torch.where(m, G_D, width)
    top = torch.where(m, tp, top)
    tcp_z = torch.where(m, tp - GRASP_BELOW_TOP, tcp_z)
    # washer_flat: pads across the OD, fingertips just above the support
    m = SCEN == 4
    c = torch.where(m.unsqueeze(-1), p + ez * (G_H / 2).unsqueeze(-1), c)
    width = torch.where(m, G_OD, width)
    top = torch.where(m, p[:, 2] + G_H, top)
    tcp_z = torch.where(m, p[:, 2] + TB + args.washer_tip, tcp_z)
    gp = c.clone()
    gp[:, 2] = tcp_z
    return gp, psi, width, top, p


def seated():
    if fixture is None:
        z = torch.zeros(N, dtype=torch.bool, device=dev)
        return z, torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    rel_p, rel_q = mu.subtract_frame_transforms(fixture.data.root_pos_w, fixture.data.root_quat_w,
                                                part.data.root_pos_w, part.data.root_quat_w)
    xy = rel_p[:, :2].norm(dim=-1)
    dz = rel_p[:, 2] - BASE_T
    up = mu.quat_apply(rel_q, EZ.repeat(N, 1))[:, 2]
    ok = (xy < args.clearance + 0.0015) & (dz.abs() < 0.003) & (up > math.cos(math.radians(8)))
    return ok, xy, dz


def expert(sm: SM):
    st = sm.state
    tcp_p, tcp_q = tcp_pose()
    qj = robot.data.joint_pos
    fj = qj[:, FJ]
    fjv = robot.data.joint_vel[:, FJ].abs()
    g_yaw = gripper_yaw(tcp_q)
    part_p, part_q = part.data.root_pos_w, part.data.root_quat_w
    part_yaw = yaw_of(part_q)
    gp, psi, width, top, bottom = grasp_spec()
    pre = (q_of_gap(width + args.preshape_margin)).clamp(0.0, 0.62)
    q_empty = q_of_gap((width * 0.5).clamp_min(0.003))

    above_part = gp.clone()
    above_part[:, 2] = top + 0.10

    # place target: part bottom centre (origin) onto the fixture floor centre, in-hand offset re-measured every step
    if fixture is not None:
        fix_p, fix_q = fixture.data.root_pos_w, fixture.data.root_quat_w
        fix_yaw = yaw_of(fix_q)
        off_xy = tcp_p[:, :2] - bottom[:, :2]
        off_z = tcp_p[:, 2] - bottom[:, 2]
        if args.fixture == "hex":
            rel_yaw = wrap(part_yaw - g_yaw)
            sym = math.pi / 3
            mm = torch.round(wrap(g_yaw + rel_yaw - fix_yaw) / sym)
            yaw_place = fix_yaw + mm * sym - rel_yaw
            yaw_place = snap(yaw_place, sym, g_yaw)  # same part alignment, least wrist rotation
            obst = args.wall_h
        else:
            yaw_place = g_yaw.clone()
            obst = args.peg_h
        dyaw = wrap(yaw_place - g_yaw)
        c_, s_ = torch.cos(dyaw), torch.sin(dyaw)
        off_xy_rot = torch.stack([c_ * off_xy[:, 0] - s_ * off_xy[:, 1], s_ * off_xy[:, 0] + c_ * off_xy[:, 1]], -1)
        pocket = fix_p.clone()
        pocket[:, 2] = fix_p[:, 2] + BASE_T
        place_tcp = torch.zeros_like(tcp_p)
        place_tcp[:, :2] = pocket[:, :2] + off_xy_rot
        place_tcp[:, 2] = pocket[:, 2] + RELEASE_GAP + off_z
        above_place = place_tcp.clone()
        above_place[:, 2] = pocket[:, 2] + obst + off_z + 0.06
    else:
        yaw_place = g_yaw.clone()
        above_place = sm.carry_p
        place_tcp = sm.carry_p
        off_z = tcp_p[:, 2] - bottom[:, 2]
        pocket = tcp_p
        obst = 0.0

    des_p = tcp_p.clone()
    des_yaw = g_yaw.clone()
    vmax = torch.full((N,), 0.5, device=dev)
    grip = torch.zeros(N, device=dev)

    def sel(mask, p=None, yaw=None, v=None, g=None):
        nonlocal des_p, des_yaw, vmax, grip
        if p is not None:
            des_p = torch.where(mask.unsqueeze(-1), p, des_p)
        if yaw is not None:
            des_yaw = torch.where(mask, yaw, des_yaw)
        if v is not None:
            vmax = torch.where(mask, torch.full_like(vmax, v), vmax)
        if g is not None:
            grip = torch.where(mask, g if torch.is_tensor(g) else torch.full_like(grip, g), grip)

    pre01 = pre / FINGER_MAX
    sel(st == S_APPROACH, above_part, psi, 0.5, pre01)
    sel(st == S_LOOK, above_part, psi, 0.1, pre01)
    near = (tcp_p[:, 2] - gp[:, 2]) < 0.03
    sel(st == S_DESCEND, gp, psi, 0.25, pre01)
    sel((st == S_DESCEND) & near, None, None, 0.08, None)
    sel(st == S_CLOSE, None, None, 0.0, 1.0)
    lift_p = tcp_p.clone()
    lift_p[:, 2] = sm.grasp_z + 0.12
    sel(st == S_LIFT, lift_p, None, 0.25, 1.0)
    sel(st == S_TRANSIT, above_place, yaw_place, 0.5, 1.0)
    sel(st == S_PAUSE, above_place, yaw_place, 0.05, 1.0)
    sel(st == S_INSERT, place_tcp, yaw_place, 0.08, 1.0)
    near_pocket = (bottom[:, 2] - pocket[:, 2]) < obst + 0.012
    sel((st == S_INSERT) & near_pocket, None, None, 0.03, None)
    sel(st == S_RELEASE, None, None, 0.0, 0.0)
    up = tcp_p.clone()
    up[:, 2] = pocket[:, 2] + 0.25 if fixture is not None else tcp_p[:, 2] + 0.1
    sel(st == S_RETREAT, up, None, 0.3, 0.0)
    retry_up = tcp_p.clone()
    retry_up[:, 2] = part_p[:, 2] + 0.12
    sel(st == S_RETRY, retry_up, None, 0.3, 0.0)
    sel((st == S_DONE) | (st == S_FAIL) | (st == S_HOME), None, None, 0.0, None)
    sel((st == S_DONE) & (args.task == "lift"), None, None, None, 1.0)  # lift test: keep holding at the end
    end_open = (st == S_HOME) | (st == S_FAIL) | ((st == S_DONE) & (args.task == "place"))
    grip = torch.where(end_open, torch.zeros_like(grip), grip)

    des_q = down_quat(des_yaw)
    cmd_p, cmd_q = limit_target(tcp_p, tcp_q, des_p, des_q, vmax)
    dq = ik_step(cmd_p, cmd_q).clamp(-MAX_DQ, MAX_DQ)
    home_dq = (HOME_Q[:6].unsqueeze(0) - qj[:, :6]).clamp(-MAX_DQ, MAX_DQ)
    dq = torch.where((st == S_HOME).unsqueeze(-1), home_dq, dq)
    arm = qj[:, :6] + dq
    hold = (st == S_CLOSE) | (st == S_RELEASE) | (st == S_DONE) | (st == S_FAIL)
    arm = torch.where(hold.unsqueeze(-1), sm.cmd, arm)  # latched hold
    sm.cmd = arm.clone()

    # ---------------- transitions
    sm.timer += 1
    t = sm.timer
    pos_err = (des_p - tcp_p).norm(dim=-1)
    yaw_err = wrap(des_yaw - g_yaw).abs()
    reached = (pos_err < 0.006) & (yaw_err < 0.04)
    part_in_hand = (part_p - tcp_p).norm(dim=-1) < 0.06 + 0.5 * G_L
    part_lifted = (part_p[:, 2] - START_Z) > 0.02

    m_ = (st == S_APPROACH) & (reached | (t > 120))
    sm.set(m_, S_LOOK)
    sm.set((st == S_LOOK) & (t >= 8), S_DESCEND)
    dz_ = (des_p[:, 2] - tcp_p[:, 2]).abs()
    m_ = (st == S_DESCEND) & ((((des_p[:, :2] - tcp_p[:, :2]).norm(dim=-1) < 0.004) & (dz_ < args.descend_tol)) | (t > 80))
    sm.grasp_z = torch.where(m_, tcp_p[:, 2], sm.grasp_z)
    sm.set(m_, S_CLOSE)
    closed = (st == S_CLOSE) & (t >= 8) & ((fjv < 0.05) | (t > 30))
    empty = closed & (fj > q_empty)
    sm.empty_closes += empty.long()
    sm.close_q = torch.where(closed & ~empty & (sm.close_q < 0), fj, sm.close_q)
    sm.set(closed & ~empty, S_LIFT)
    sm.set(empty, S_RETRY)
    m_ = (st == S_LIFT) & ((tcp_p[:, 2] > sm.grasp_z + 0.10) | (t > 60))
    ok = part_in_hand & part_lifted
    sm.ever_grasped |= m_ & ok
    sm.t_grasp = torch.where(m_ & ok & (sm.t_grasp < 0), STEP_T.clone(), sm.t_grasp)
    carry = tcp_p.clone()
    carry[:, 1] += torch.where(tcp_p[:, 1] - origins[:, 1] < 0, 0.2, -0.2)
    sm.carry_p = torch.where((m_ & ok).unsqueeze(-1), carry, sm.carry_p)
    sm.set(m_ & ok, S_TRANSIT)
    sm.set(m_ & ~ok, S_RETRY)
    drop = ((st == S_TRANSIT) | (st == S_PAUSE)) & ~part_in_hand
    sm.drops += drop.long()
    sm.set(drop, S_RETRY)
    sm.set((st == S_TRANSIT) & ~drop & (reached | (t > 120)), S_PAUSE)
    if args.task == "lift":
        m_ = (st == S_PAUSE) & ~drop & (t >= 20)  # 1 s hold after the carry
        rise = part_p[:, 2] - START_Z
        sm.lift_rise = torch.where(m_, rise, sm.lift_rise)
        sm.lift_ok |= m_ & (rise > 0.09) & part_in_hand
        sm.t_done = torch.where(m_ & (sm.t_done < 0), STEP_T.clone(), sm.t_done)
        sm.set(m_, S_DONE)
    else:
        m_ = (st == S_PAUSE) & ~drop & (((t >= 6) & (pos_err < 0.003)) | (t >= 30))
        sm.off_z_ref = torch.where(m_, off_z, sm.off_z_ref)
        sm.set(m_, S_INSERT)
        slip = (st == S_INSERT) & ((sm.off_z_ref - off_z) > 0.004)
        sm.slips += slip.long()
        m_ = (st == S_INSERT) & (((des_p - tcp_p).norm(dim=-1) < 0.003) | (t > 100) | slip)
        sm.set(m_, S_RELEASE)
        sm.set((st == S_RELEASE) & (((t >= 6) & (fj < 0.15)) | (t >= 25)), S_RETREAT)
        m_ = (st == S_RETREAT) & ((tcp_p[:, 2] > pocket[:, 2] + 0.22) | (t > 60))
        seated_now = seated()[0]
        redo = m_ & ~seated_now & (sm.retries < MAX_RETRIES)
        sm.regrasps += redo.long()
        sm.retries += redo.long()
        sm.set(redo, S_APPROACH)
        sm.set(m_ & ~redo, S_HOME)
        m_ = (st == S_HOME) & (((HOME_Q[:6] - qj[:, :6]).abs().max(dim=-1).values < 0.02) | (t > 80))
        sm.t_done = torch.where(m_ & (sm.t_done < 0), STEP_T.clone(), sm.t_done)
        sm.set(m_, S_DONE)
    m_ = (st == S_RETRY) & ((tcp_p[:, 2] > part_p[:, 2] + 0.10) | (t > 40))
    sm.retries += m_.long()
    sm.set(m_ & (sm.retries > MAX_RETRIES), S_FAIL)
    sm.set(m_ & (sm.retries <= MAX_RETRIES), S_APPROACH)
    return arm, grip, st


STEP_T = torch.zeros(N, dtype=torch.long, device=dev)


# ---------------------------------------------------------------- reset
def set_lights(L):
    import omni.usd
    from pxr import Gf
    stage = omni.usd.get_context().get_stage()
    dome = stage.GetPrimAtPath("/World/dome")
    dome.GetAttribute("inputs:intensity").Set(L["dome"])
    dome.GetAttribute("inputs:color").Set(Gf.Vec3f(*L["tint"]))
    stage.GetPrimAtPath("/World/sun").GetAttribute("inputs:intensity").Set(L["sun"])


def reset_batch():
    global SCEN, START_Z
    ids = torch.arange(N, device=dev)
    U = lambda lo, hi: torch.empty(N, device=dev).uniform_(lo, hi)
    q0 = robot.data.default_joint_pos.clone()
    q0[:] = HOME_Q
    q0[:, :6] += (torch.rand(N, 6, device=dev) - 0.5) * 0.06
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    robot.set_joint_position_target(q0)
    SCEN = torch.tensor(SCEN_LIST, device=dev)[torch.randint(len(SCEN_LIST), (N,), device=dev)]
    yaw = U(-math.pi, math.pi)
    z0 = torch.zeros(N, device=dev)
    pp = torch.zeros(N, 7, device=dev)
    pp[:, 0], pp[:, 1] = U(-0.80, -0.62), U(-0.30, -0.12)
    q_flat = mu.quat_from_euler_xyz(z0, z0, yaw)
    q_side = mu.quat_mul(q_flat, mu.quat_from_euler_xyz(torch.full((N,), math.pi / 2, device=dev), z0, z0))
    q_flip = mu.quat_mul(q_flat, mu.quat_from_euler_xyz(torch.full((N,), math.pi, device=dev), z0, z0))
    sc = SCEN.unsqueeze(-1)
    pp[:, 3:] = torch.where((sc == 1) | (sc == 2), q_side, torch.where(sc == 3, q_flip, q_flat))
    zc = torch.where(SCEN == 1, G_FLATS / 2, torch.where(SCEN == 2, G_FLATS * 0.58, torch.where(SCEN == 3, G_HH, z0)))
    pp[:, 2] = zc + 0.002
    pp[:, :3] += origins
    part.write_root_pose_to_sim(pp, ids)
    part.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    if fixture is not None:
        fp = torch.zeros(N, 7, device=dev)
        fp[:, 0], fp[:, 1] = U(-0.80, -0.62), U(0.14, 0.30)
        fp[:, 3:] = mu.quat_from_euler_xyz(z0, z0, U(-math.pi / 4, math.pi / 4))
        fp[:, :3] += origins
        fixture.write_root_pose_to_sim(fp, ids)
        fixture.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    scene.reset()
    if cams:
        set_lights(dict(dome=float(np.random.uniform(600, 2500)), tint=np.random.uniform(0.75, 1.0, 3).tolist(),
                        sun=float(np.random.uniform(500, 3000))))
    for _ in range(12):  # 0.6 s settle so that lying bolts come to rest before the expert looks
        physics_step(q0[:, :6], torch.zeros(N, device=dev), render=False)
    START_Z = part.data.root_pos_w[:, 2].clone()
    if cams:
        for _ in range(3):
            sim.render()
        scene.update(0.0)
    return q0


def grab_images():
    return {k: c.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy() for k, c in cams.items()}


def gpu_mem_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        return int(out[0]), int(out[1])
    except Exception:
        return -1, -1


# ---------------------------------------------------------------- main loop
stats = dict(episodes=0, success=0, success_first_try=0, grasped=0, empty_closes=0, drops=0, insert_blocked=0,
             regrasps=0, fails={}, t_success_s=[], t_grasp_s=[], xy_err_mm=[], by_scenario={}, by_size={},
             by_material={}, batch_wall_s=[], lift_rise_mm=[])
sheet_frames = {}  # env -> list of (label, {cam: img})
SHEET_AT = {S_LOOK: "look", S_CLOSE: "grasp", S_PAUSE: "carry", S_DONE: "end"}
t_all = time.time()
TOTAL_STEPS = 0
for b in range(args.num_batches):
    q0 = reset_batch()
    sm = SM()
    sm.cmd = q0[:, :6].clone()
    t0 = time.time()
    prev_st = torch.full((N,), -1, dtype=torch.long, device=dev)
    for step in range(args.max_steps):
        STEP_T.fill_(step)
        st_before = sm.state.clone()
        arm, grip, st = expert(sm)
        fine = (st == S_LOOK) | (st == S_DESCEND) | (st == S_LIFT) | (st == S_PAUSE) | (st == S_INSERT)
        noise = torch.randn(N, 6, device=dev) * torch.where(fine, args.noise_fine, args.noise).unsqueeze(-1)
        active = (st != S_DONE) & (st != S_FAIL) & (st != S_CLOSE) & (st != S_RELEASE)
        qj = robot.data.joint_pos
        arm_exec = torch.where(active.unsqueeze(-1), qj[:, :6] + ((arm - qj[:, :6]) + noise).clamp(-MAX_DQ, MAX_DQ), arm)
        if args.debug_env >= 0 and step % 5 == 0:
            e = args.debug_env
            tp, _ = tcp_pose()
            print(f"  step {step:3d} {NAMES[st[e]]:9s} tcp {[round(v, 3) for v in (tp[e] - origins[e]).tolist()]} "
                  f"part {[round(v, 3) for v in (part.data.root_pos_w[e] - origins[e]).tolist()]} "
                  f"fj {robot.data.joint_pos[e, FJ]:.3f} scen {SCEN_NAMES[SCEN[e]]}", flush=True)
        if args.sheet and b == 0:
            changed = (st != prev_st).cpu().tolist()
            stl = st.cpu().tolist()
            imgs = None
            for e in range(min(args.sheet_envs, N)):
                if changed[e] and stl[e] in SHEET_AT and stl[e] not in [x[2] for x in sheet_frames.get(e, [])]:
                    imgs = imgs or grab_images()
                    sheet_frames.setdefault(e, []).append((SHEET_AT[stl[e]], {k: v[e] for k, v in imgs.items()}, stl[e]))
            if step == 0:
                imgs = grab_images()
                for e in range(min(args.sheet_envs, N)):
                    sheet_frames.setdefault(e, []).insert(0, ("start", {k: v[e] for k, v in imgs.items()}, -1))
        prev_st = st.clone()
        physics_step(arm_exec, grip * FINGER_MAX, render=bool(cams))
        if bool(((sm.state == S_DONE) | (sm.state == S_FAIL)).all()):
            # one more step so that DONE frames are captured for the sheet
            if args.sheet and b == 0:
                imgs = grab_images()
                for e in range(min(args.sheet_envs, N)):
                    if S_DONE not in [x[2] for x in sheet_frames.get(e, [])]:
                        sheet_frames.setdefault(e, []).append(("end", {k: v[e] for k, v in imgs.items()}, S_DONE))
            break
    wall = time.time() - t0
    TOTAL_STEPS += step + 1
    stats["batch_wall_s"].append(round(wall, 2))
    ok_seat, xy, dz = seated()
    if args.task == "lift":
        succ = sm.lift_ok
    else:
        succ = ok_seat & (sm.state == S_DONE)
    for i in range(N):
        e = E[i]
        s = bool(succ[i])
        for key, val in (("by_scenario", SCEN_NAMES[SCEN[i]]), ("by_size", e["size"]), ("by_material", e["material"])):
            d = stats[key].setdefault(val, dict(n=0, success=0))
            d["n"] += 1
            d["success"] += int(s)
        if s:
            if sm.t_done[i] >= 0:
                stats["t_success_s"].append(round(sm.t_done[i].item() * DT, 2))
            if args.task == "place":
                stats["xy_err_mm"].append(round(xy[i].item() * 1000, 2))
        else:
            st_i = NAMES[sm.state[i]]
            reason = "fail_after_retries" if st_i == "fail" else (f"timeout_in_{st_i}" if st_i != "done" else
                                                                   ("not_seated" if args.task == "place" else "lift_low"))
            stats["fails"][reason] = stats["fails"].get(reason, 0) + 1
            if args.debug_env < 0:
                print(f"    env{i} {e['id']} {SCEN_NAMES[SCEN[i]]}: {reason} retries {sm.retries[i].item()} "
                      f"empty {sm.empty_closes[i].item()} drops {sm.drops[i].item()} rise "
                      f"{sm.lift_rise[i].item() * 1000:.0f}mm xy {xy[i].item() * 1000:.1f} dz {dz[i].item() * 1000:.1f}",
                      flush=True)
        if sm.close_q[i] >= 0:
            stats.setdefault("close_q_vs_width", []).append(
                (round(_width_guess()[i].item() * 1000, 1), round(sm.close_q[i].item(), 4)))
        if sm.t_grasp[i] >= 0:
            stats["t_grasp_s"].append(round(sm.t_grasp[i].item() * DT, 2))
        if not math.isnan(sm.lift_rise[i].item()):
            stats["lift_rise_mm"].append(round(sm.lift_rise[i].item() * 1000, 1))
    stats["episodes"] += N
    stats["success"] += int(succ.sum())
    stats["success_first_try"] += int((succ & (sm.retries == 0)).sum())
    stats["grasped"] += int(sm.ever_grasped.sum())
    stats["empty_closes"] += int(sm.empty_closes.sum())
    stats["drops"] += int(sm.drops.sum())
    stats["insert_blocked"] += int((sm.slips > 0).sum())
    stats["regrasps"] += int(sm.regrasps.sum())
    mem, temp = gpu_mem_mb()
    print(f"[batch {b}] wall {wall:.1f}s steps {step + 1} success {int(succ.sum())}/{N} grasped "
          f"{int(sm.ever_grasped.sum())} gpu {mem} MB {temp} C", flush=True)

total = time.time() - t_all
s = stats
s["total_wall_s"] = round(total, 1)
s["episodes_per_hour"] = round(s["episodes"] / total * 3600, 1)
s["policy_steps"] = TOTAL_STEPS
s["policy_steps_per_s_wall"] = round(TOTAL_STEPS / sum(s["batch_wall_s"]), 1)
s["env_steps_x_realtime"] = round(TOTAL_STEPS * N * DT / sum(s["batch_wall_s"]), 1)
for k in ("t_success_s", "t_grasp_s", "xy_err_mm", "lift_rise_mm"):
    if s[k]:
        s[k + "_median"] = round(float(np.median(s[k])), 2)
        s[k + "_p90"] = round(float(np.percentile(s[k], 90)), 2)
s["gpu_mem_mb_end"], s["gpu_temp_end"] = gpu_mem_mb()
s["args"] = vars(args)
s["parts"] = [e["id"] for e in COMBOS]
summary = {k: v for k, v in s.items() if k not in ("t_success_s", "t_grasp_s", "xy_err_mm", "lift_rise_mm", "args")}
print("[event] SUMMARY", json.dumps(summary), flush=True)
if args.stats_json:
    os.makedirs(os.path.dirname(os.path.abspath(args.stats_json)), exist_ok=True)
    json.dump(s, open(args.stats_json, "w"), indent=1, default=str)

if args.sheet and sheet_frames:
    from PIL import Image, ImageDraw
    order = ["start", "look", "grasp", "carry", "end"]
    rows = []
    for e in sorted(sheet_frames):
        fr = {lab: im for lab, im, _ in sheet_frames[e]}
        tiles = []
        for lab in order:
            for cam in ("wrist_cam", "left_cam", "right_cam"):
                im = fr.get(lab, {}).get(cam)
                tiles.append(im if im is not None else np.zeros((args.img, args.img, 3), np.uint8))
        row = Image.fromarray(np.concatenate(tiles, axis=1))
        d = ImageDraw.Draw(row)
        room = ROOMS[e % len(ROOMS)] if ROOMS else "no room"
        d.text((4, 4), f"env {e}: {E[e]['id']} | {SCEN_NAMES[SCEN[e]]} | {room}", fill=(255, 255, 0))
        for j, lab in enumerate(order):
            d.text((j * 3 * args.img + 4, args.img - 14), f"{lab}: wrist | left | right", fill=(255, 255, 0))
        rows.append(np.asarray(row))
    os.makedirs(os.path.dirname(os.path.abspath(args.sheet)), exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(args.sheet)
    print("[event] contact sheet:", args.sheet, flush=True)
sys.stdout.flush()
os._exit(0)
