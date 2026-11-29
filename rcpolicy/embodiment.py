from __future__ import annotations
import math
import os
from pathlib import Path
import mujoco
WRIST_FOVY = 61.1
NUM_JOINTS = 6
DEFAULT = 'ur12e_robotiq_2f140'
REGISTERED = frozenset({DEFAULT})
_c = Path(os.environ.get('RCP_ASSETS', str(Path(__file__).resolve().parent / 'assets')))

def set_assets(path) -> None:
    global _c, _q, _l, _u
    _c = Path(path)
    _q = _c / 'ur12e' / 'ur12e.xml'
    _l = _c / 'robotiq_2f140' / '2f140.xml'
    _u = _c / 'wrist_mount' / 'Bracket_G336_M3.stl'
_q = _c / 'ur12e' / 'ur12e.xml'
_l = _c / 'robotiq_2f140' / '2f140.xml'
ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
_a = ('base_link', 'base_link_inertia', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'flange', 'tool0')
_b = _a[1:8]
_h = 'flange'
_m = 'tool0'
_n = 'tool_mount'
_p = 7 * math.pi / 8
_o = (math.cos(_p / 2), 0.0, 0.0, math.sin(_p / 2))
GRIPPER_PREFIX = 'gripper/'
GRIPPER_ACTUATOR = 'gripper/fingers_actuator'
GRIPPER_JOINT = 'gripper/right_driver_joint'
GRIPPERFRAME = 'gripperframe'
_i = (0.0, 0.0, 0.1)
_j = (0.7071, 0.0, 0.0, -0.7071)
_u = _c / 'wrist_mount' / 'Bracket_G336_M3.stl'
_d = 6.4
_k = 0.0244
WRIST_CAMERA = 'wrist'
_s = (0.014, 0.1103, 0.0649)
_t = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
_r = WRIST_FOVY
WRIST_CAMERA_WIDTH = 640
WRIST_CAMERA_HEIGHT = 360
_x = (0.0, -0.38268, 0.92388)
_w = (0.00027, 0.12209, 0.04292 - _d / 1000)
_e = (0.04475, 0.0125, 0.01535)
_f = tuple((c + n * _e[2] for c, n in zip(_w, _x)))
_g = (0.9807853, 0.1950903, 0.0, 0.0)
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
assert len(HOME_Q) == NUM_JOINTS
CUP_R = (0.75, 0.92)
TARGET_R = (0.75, 0.92)
TOP_CAMERA_POS = (0.85, 0.0, 1.25)
TOP_CAMERA_XYAXES = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0)
TOP_CAMERA_FOVY = 55.0
ARM_KP = (2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0)
ARM_KV = (237.0, 232.0, 105.0, 13.0, 11.0, 10.0)
assert len(ARM_KP) == NUM_JOINTS and len(ARM_KV) == NUM_JOINTS
PHYSICS_DT = 0.005
SERVOJ_LOOKAHEAD = 0.1

def resolve(name: str | None=None) -> str:
    raw = (name if name is not None else os.environ.get('RC_EMBODIMENT', '')).strip() or DEFAULT
    if raw not in REGISTERED:
        raise ValueError(f'unknown RC_EMBODIMENT={raw!r}; registered: {', '.join(sorted(REGISTERED))}')
    os.environ['RC_EMBODIMENT'] = raw
    return raw

def robot_spec(*, legacy_cup_visuals: bool=False) -> mujoco.MjSpec:
    resolve()
    spec = mujoco.MjSpec.from_file(str(_q))
    if legacy_cup_visuals:
        _1(spec)
    gripper = mujoco.MjSpec.from_file(str(_l))
    _2 = float(os.environ.get('RC_GRIPPER_SPACER_M', str(_k)))
    if not 0 <= _2 <= 0.2:
        raise ValueError('RC_GRIPPER_SPACER_M must be between 0 and 0.2')
    mount = spec.body(_m).add_frame(name=_n, quat=list(_o))
    if _2 > 0:
        mount.add_geom(name='spacer_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), pos=[0, 0, _2 / 2], size=[0.0315, _2 / 2, 0], **_v)
    frame = mount.add_frame(name='gripper_mount', pos=[0, 0, _2])
    spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = 10
    spec.attach(gripper, prefix=GRIPPER_PREFIX, frame=frame)
    spec.body(f'{GRIPPER_PREFIX}base_mount').add_site(name=GRIPPERFRAME, pos=list(_i), quat=list(_j))
    _y(spec, mount)
    spec.option.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = 10
    spec.option.timestep = PHYSICS_DT
    _0(spec)
    _z(spec)
    return spec
_v = dict(contype=1, conaffinity=1, condim=3, density=0, group=3, friction=[0.5, 0.005, 0.0001])

def _y(spec: mujoco.MjSpec, mount: mujoco.MjsFrame) -> None:
    spec.add_mesh(name='wrist_mount', file=str(_u), scale=[0.001, 0.001, 0.001])
    mount.add_geom(name='wrist_mount_visual', type=int(mujoco.mjtGeom.mjGEOM_MESH), meshname='wrist_mount', pos=[0, 0, -_d / 1000], rgba=[0.15, 0.15, 0.17, 1.0], contype=0, conaffinity=0, density=0, group=1)
    mount.add_geom(name='wrist_camera_visual', type=int(mujoco.mjtGeom.mjGEOM_BOX), pos=list(_f), quat=list(_g), size=list(_e), rgba=[0.08, 0.08, 0.09, 1.0], contype=0, conaffinity=0, density=0, group=1)
    mount.add_geom(name='wrist_mount_puck_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), pos=[0, 0, 0.0058], size=[0.045, 0.0122, 0], **_v)
    mount.add_geom(name='wrist_mount_tube_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), fromto=[0, 0.045, 0.0056, 0, 0.113, 0.0056], size=[0.011, 0, 0], **_v)
    mount.add_geom(name='wrist_mount_plate_collision', type=int(mujoco.mjtGeom.mjGEOM_BOX), pos=[0, 0.12465, 0.0136], size=[0.045, 0.01175, 0.019], **_v)
    mount.add_geom(name='wrist_camera_collision', type=int(mujoco.mjtGeom.mjGEOM_BOX), pos=list(_f), quat=list(_g), size=list(_e), **_v)
    mount.add_camera(name=WRIST_CAMERA, pos=list(_s), xyaxes=list(_t), fovy=_r)
    for other in (*_a[:6], *(b.name for b in spec.bodies if b.name.startswith(GRIPPER_PREFIX))):
        spec.add_exclude(bodyname1=_m, bodyname2=other)

def _1(spec: mujoco.MjSpec) -> None:
    for _3 in _b:
        body = spec.body(_3)
        geoms = list(body.geoms)
        _5 = next((geom for geom in geoms if geom.group == 3 and geom.meshname))
        visuals = [geom for geom in geoms if geom.group == 1 and geom.meshname]
        first, *_4 = visuals
        first.meshname = _5.meshname
        first.rgba = [0.5, 0.5, 0.5, 1.0]
        for geom in _4:
            spec.delete(geom)
        _5.group = 0
    for mesh in list(spec.meshes):
        if '_visual_' in mesh.name:
            spec.delete(mesh)

def _0(spec: mujoco.MjSpec) -> None:
    for name in _a:
        spec.body(name).gravcomp = 1.0
    _6 = dict(zip(ARM_JOINTS, zip(ARM_KP, ARM_KV)))
    for joint in spec.joints:
        if joint.name in _6:
            joint.damping = [0.0, 0.0, 0.0]
            joint.armature = 0.1
    for act in spec.actuators:
        pair = _6.get(act.target)
        if pair is None:
            continue
        _7, kv = pair
        act.gainprm[0] = _7
        act.biasprm[1] = -_7
        act.biasprm[2] = -kv

def _z(spec: mujoco.MjSpec) -> None:
    for _8 in _b:
        for geom in spec.body(_8).geoms:
            geom.contype = 0
            geom.conaffinity = 0
            geom.density = 0
    capsule = dict(type=int(mujoco.mjtGeom.mjGEOM_CAPSULE), contype=1, conaffinity=1, condim=3, density=0, group=3, friction=[0.5, 0.005, 0.0001])
    spec.body('shoulder_link').add_geom(name='shoulder_collision', pos=[0.0, 0.0, 0.0], size=[0.078, 0.07, 0.0], **capsule)
    spec.body('upper_arm_link').add_geom(name='upper_arm_joint_collision', pos=[0.0, 0.0, 0.08], size=[0.075, 0.07, 0.0], **capsule)
    spec.body('upper_arm_link').add_geom(name='upper_arm_collision', fromto=[-0.08, 0.0, 0.1762, -0.54, 0.0, 0.1762], size=[0.065, 0.0, 0.0], **capsule)
    spec.body('forearm_link').add_geom(name='forearm_collision', fromto=[-0.08, 0.0, 0.04, -0.48, 0.0, 0.04], size=[0.048, 0.0, 0.0], **capsule)
    spec.body('wrist_1_link').add_geom(name='wrist_1_collision', fromto=[0.0, -0.02, 0.0, 0.0, -0.1, 0.0], size=[0.045, 0.0, 0.0], **capsule)
    spec.body('wrist_2_link').add_geom(name='wrist_2_collision', fromto=[0.0, 0.02, 0.0, 0.0, 0.08, 0.0], size=[0.042, 0.0, 0.0], **capsule)
    spec.body('wrist_3_link').add_geom(name='wrist_3_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), pos=[0, 0, -0.025], size=[0.045, 0.025, 0], contype=1, conaffinity=1, condim=3, density=0, group=3, friction=[0.5, 0.005, 0.0001])
