"""Task 2: load and drop test of the event asset pack parts in Isaac Lab (headless).

Every env gets one part (8 part types x 4 materials = 32 envs per contact group). Each trial drops all parts onto a
table and checks they settle: no fall-through, no jitter, a sensible rest pose. Physics as in the stand-in
(120 Hz, TGS, 16 position iterations on the part).

Groups (env g*32 .. g*32+31), set with --groups:
  pack : the pack's PhysX variant contact offsets (0.064-0.08 mm), table contact offset 4 mm
  tiny : pack offsets and table 0.2 mm (both sides tiny)
  co2  : part contact offset overridden to 2 mm, table 4 mm
Run (from pre_event/):
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p event_scene/drop_test.py --headless --groups pack,tiny,co2 \
      --json event_scene/results/drop.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--groups", type=str, default="pack")
parser.add_argument("--physics_hz", type=int, default=120)
parser.add_argument("--part_iters", type=int, default=16)
parser.add_argument("--settle_s", type=float, default=2.5)
parser.add_argument("--speed_steps", type=int, default=600, help="extra physics steps timed for the speed number")
parser.add_argument("--json", type=str, default=None)
parser.add_argument("--repeats", type=int, default=1, help="repeat the 4 trials (new random poses each time)")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as mu
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim.simulation_cfg import PhysxCfg, SimulationCfg
from isaaclab.sim import schemas
from isaaclab.utils import configclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts as P  # noqa: E402

torch.manual_seed(args.seed)
PART_SET = [("nut", "M16", None), ("nut", "M24", None), ("nut", "M36", None), ("bolt", "M16", None),
            ("bolt", "M24", None), ("washer", "M20", "ISO7089"), ("washer", "M30", "ISO7089"),
            ("washer", "M39", "DIN125A")]
PARTS = [P.find(k, s, m, std) for (k, s, std) in PART_SET for m in P.MATERIALS]  # 32
GROUPS = args.groups.split(",")
N = 32 * len(GROUPS)
TABLE_CO = {"pack": 0.004, "tiny": 0.0002, "co2": 0.004}
PART_CO = {"pack": None, "tiny": None, "co2": 0.002}

part_rigid = sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=args.part_iters,
                                              solver_velocity_iteration_count=1, max_depenetration_velocity=1.0)


@configclass
class SceneCfg(InteractiveSceneCfg):
    dome = AssetBaseCfg(prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=1500.0))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(size=(0.5, 0.5, 0.05), collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.004, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.6)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.025)))
    part = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Part", spawn=P.spawn_cfg(PARTS, rigid_props=part_rigid),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.05)))


physx = PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2, friction_offset_threshold=0.01,
                 friction_correlation_distance=0.00625)
sim = sim_utils.SimulationContext(SimulationCfg(dt=1.0 / args.physics_hz, physx=physx, device=args.device))
scene = InteractiveScene(SceneCfg(num_envs=N, env_spacing=0.6, replicate_physics=False))

# per-group contact offsets, authored before sim.reset()
import omni.usd  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

stage = omni.usd.get_context().get_stage()
n_coll = 0
for i in range(N):
    g = GROUPS[i // 32]
    schemas.modify_collision_properties(
        f"/World/envs/env_{i}/Table", sim_utils.CollisionPropertiesCfg(contact_offset=TABLE_CO[g], rest_offset=0.0))
    if PART_CO[g] is not None:
        schemas.modify_collision_properties(
            f"/World/envs/env_{i}/Part", sim_utils.CollisionPropertiesCfg(contact_offset=PART_CO[g], rest_offset=0.0))
for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Part")):
    if pr.HasAPI(UsdPhysics.CollisionAPI):
        n_coll += 1
        if n_coll <= 2:
            print("[drop] env0 collider", pr.GetPath(), pr.GetAttribute("physxCollision:contactOffset").Get(),
                  pr.GetAttribute("physics:approximation").Get(), flush=True)
print(f"[drop] env0 part {PARTS[0]['id']} colliders {n_coll}; variant",
      stage.GetPrimAtPath("/World/envs/env_0/Part").GetVariantSets().GetVariantSelection("PhysX"), flush=True)
sim.reset()
part = scene["part"]
dev = sim.device
origins = scene.env_origins
ids = torch.arange(N, device=dev)
print("[drop] masses (g) env0..7", [round(m * 1000, 1) for m in part.root_physx_view.get_masses()[:8, 0].tolist()],
      flush=True)


def geom(i):
    return PARTS[i % 32]


def trial_pose(kind, i, trial):
    """Initial pose (pos in env frame, quat wxyz) per trial.
    0: natural pose 3 cm up (nut/washer flat, bolt lying on its side); 1: random orientation 10 cm up;
    2: random orientation 20 cm up; 3: nut/washer upside down, bolt standing on its head, 1 cm up."""
    g = geom(i)
    yaw = torch.rand(1).item() * 2 * math.pi
    if trial == 0:
        if g["kind"] == "bolt":
            q = mu.quat_from_euler_xyz(torch.tensor([math.pi / 2]), torch.tensor([0.0]), torch.tensor([yaw]))[0]
            z = g["corners"] / 2 + 0.03
        else:
            q = mu.quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([yaw]))[0]
            z = 0.03
    elif trial in (1, 2):
        q = mu.random_orientation(1, device="cpu")[0]
        z = (0.10 if trial == 1 else 0.20) + g["height"]
    else:
        q = mu.quat_from_euler_xyz(torch.tensor([math.pi]), torch.tensor([0.0]), torch.tensor([yaw]))[0]
        z = (g["head_h"] if g["kind"] == "bolt" else g["height"]) + 0.01
    return torch.tensor([0.0, 0.0, z]), q


def expected_z(i, trial, q_up_z):
    """Expected rest z of the origin for the canonical poses (None if pose not canonical)."""
    g = geom(i)
    if trial == 0 and g["kind"] != "bolt":
        return 0.0
    if trial == 3:
        return g["head_h"] if g["kind"] == "bolt" else g["height"]
    return None


results = []
TRIALS = [0, 1, 2, 3] * args.repeats
settle = int(args.settle_s * args.physics_hz)
tail = int(0.5 * args.physics_hz)
for trial in TRIALS:
    pose = torch.zeros(N, 7, device=dev)
    for i in range(N):
        p, q = trial_pose(geom(i)["kind"], i, trial)
        pose[i, :3] = p.to(dev) + origins[i]
        pose[i, 3:] = q.to(dev)
    part.write_root_pose_to_sim(pose, ids)
    part.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), ids)
    scene.reset()
    vmax = torch.zeros(N, device=dev)
    wmax = torch.zeros(N, device=dev)
    zmin = torch.full((N,), 9.0, device=dev)
    p_tail0 = None
    t0 = time.time()
    for s in range(settle):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(1.0 / args.physics_hz)
        rp = part.data.root_pos_w
        zmin = torch.minimum(zmin, rp[:, 2] - origins[:, 2])
        if s == settle - tail:
            p_tail0 = rp.clone()
            q_tail0 = part.data.root_quat_w.clone()
        if s >= settle - tail:
            vmax = torch.maximum(vmax, part.data.root_lin_vel_w.norm(dim=-1))
            wmax = torch.maximum(wmax, part.data.root_ang_vel_w.norm(dim=-1))
    wall = time.time() - t0
    rp = part.data.root_pos_w - origins
    rq = part.data.root_quat_w
    drift = (part.data.root_pos_w - p_tail0).norm(dim=-1)
    rot_drift = mu.quat_error_magnitude(part.data.root_quat_w, q_tail0)
    up_z = mu.quat_apply(rq, torch.tensor([0, 0, 1.0], device=dev).repeat(N, 1))[:, 2]
    for i in range(N):
        g = geom(i)
        ez = expected_z(i, trial, up_z[i].item())
        upright_ok = None
        if ez is not None:
            upright_ok = abs(up_z[i].item()) > math.cos(math.radians(5))
        results.append(dict(
            trial=trial, env=i, group=GROUPS[i // 32], id=g["id"], kind=g["kind"], size=g["size"], material=g["material"],
            z_mm=round(rp[i, 2].item() * 1000, 2), z_err_mm=round((rp[i, 2].item() - ez) * 1000, 2) if ez is not None else None,
            min_z_mm=round(zmin[i].item() * 1000, 1), up_z=round(up_z[i].item(), 3), canonical_kept=upright_ok,
            v_tail_mm_s=round(vmax[i].item() * 1000, 2), w_tail_deg_s=round(math.degrees(wmax[i].item()), 2),
            drift_tail_mm=round(drift[i].item() * 1000, 3), rot_drift_tail_deg=round(math.degrees(rot_drift[i].item()), 3),
            on_edge=bool(g["kind"] == "washer" and abs(up_z[i].item()) < 0.3), xy_off_mm=round(rp[i, :2].norm().item() * 1000, 1),
            fell=bool(rp[i, 2].item() < -0.02 or abs(rp[i, 0].item()) > 0.25 or abs(rp[i, 1].item()) > 0.25)))
    print(f"[drop] trial {trial}: {settle} steps x {N} envs in {wall:.2f}s "
          f"({settle / wall:.0f} steps/s, {settle / wall / args.physics_hz:.1f}x realtime)", flush=True)

# speed: free-running physics with all parts resting (32-env slices are what we compare)
t0 = time.time()
for _ in range(args.speed_steps):
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(1.0 / args.physics_hz)
torch.cuda.synchronize()
sp = args.speed_steps / (time.time() - t0)

# summary per group x kind x trial
summ = {}
for r in results:
    k = f"{r['group']}|t{r['trial']}|{r['kind']}"
    s = summ.setdefault(k, dict(n=0, fell=0, jitter=0, canonical_lost=0, z_err_abs_max=0.0, v_tail_max=0.0,
                                w_tail_max=0.0, drift_max=0.0))
    s["n"] += 1
    s["fell"] += int(r["fell"])
    jit = r["drift_tail_mm"] > 0.5 or r["rot_drift_tail_deg"] > 1.0  # actually moved in the last 0.5 s
    s["rocking"] = s.get("rocking", 0) + int(not jit and (r["v_tail_mm_s"] > 5 or r["w_tail_deg_s"] > 5))
    s["washer_on_edge"] = s.get("washer_on_edge", 0) + int(r["on_edge"])
    s["jitter"] += int(jit)
    s["canonical_lost"] += int(r["canonical_kept"] is False)
    if r["z_err_mm"] is not None:
        s["z_err_abs_max"] = max(s["z_err_abs_max"], abs(r["z_err_mm"]))
    s["v_tail_max"] = max(s["v_tail_max"], r["v_tail_mm_s"])
    s["w_tail_max"] = max(s["w_tail_max"], r["w_tail_deg_s"])
    s["drift_max"] = max(s["drift_max"], r["drift_tail_mm"])
for k, s in sorted(summ.items()):
    print("[drop]", k, json.dumps(s), flush=True)
bad = [r for r in results if r["fell"] or r["drift_tail_mm"] > 0.5 or r["rot_drift_tail_deg"] > 1.0
       or (r["z_err_mm"] is not None and abs(r["z_err_mm"]) > 1.0)]
for r in bad[:40]:
    print("[drop] BAD", json.dumps(r), flush=True)
print(f"[drop] speed: {N} envs, {sp:.0f} physics steps/s = {sp / args.physics_hz:.1f}x realtime at {args.physics_hz} Hz",
      flush=True)
if args.json:
    os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
    json.dump(dict(args=vars(args), groups=GROUPS, n_envs=N, speed_steps_per_s=round(sp, 1), summary=summ,
                   results=results), open(args.json, "w"), indent=0)
sys.stdout.flush()
os._exit(0)
