"""Isaac Sim (PhysX) physics server for the co-simulation: Isaac is the "real robot" physics for the parts.

Run with Isaac's Python:  python isaac_server.py PORT  (prints "[isaac] READY" once listening)
Protocol (multiprocessing.connection, pickle):
  ("build", scene)   scene: the collision geoms of every body (cosim.scene_of), initial body poses, which bodies
                     are free (the parts), the gripper base and the two pad-carrying bodies. Builds the stage.
  ("step", poses, push)  poses: (S, nbody, 7) body poses [x y z qw qx qy qz] after each of the engine's S physics
                     substeps. Kinematic bodies follow them; the two pad bodies follow them on force-capped joints
                     (push: the across-jaw target leads the engine's pad while its drive presses). Replies with the
                     free bodies' poses (nfree, 7) at the end.
  ("close",)
Same body model as the open-loop replay (replay_isaac_v1.py): parts dynamic with their MuJoCo mass and inertia,
friction combined with max as MuJoCo does, pads on D6 joints to the gripper base (46 N across, stiff elsewhere,
rotation locked), filtered against the robot's own links.
"""
import sys
import time

PORT = int(sys.argv[1])
HZ = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

from isaacsim import SimulationApp  # noqa: E402

import os  # noqa: E402

_kit = os.environ.get("COSIM_KIT", "")
app = SimulationApp({"headless": True}, experience=_kit) if _kit else SimulationApp({"headless": True})

from multiprocessing.connection import Listener  # noqa: E402

import numpy as np  # noqa: E402
import omni.physx  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

PAD_FORCE, PUSH, K = 46.0, 0.004, 2.0e4


def q(wxyz) -> Gf.Quatd:
    return Gf.Quatd(float(wxyz[0]), Gf.Vec3d(*map(float, wxyz[1:])))


def rot(wxyz):
    w, x, y, zz = wxyz
    return np.array([[1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)],
                     [2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)],
                     [2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)]])


def mat2q(R):
    from scipy.spatial.transform import Rotation
    x, y, zz, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, zz])


def unpack(x):
    if isinstance(x, tuple) and len(x) == 4 and x[0] == "__nd__":
        return np.frombuffer(x[3], dtype=x[1]).reshape(x[2]).copy()
    if isinstance(x, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): unpack(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(unpack(v) for v in x)
    return x


class World:
    def build(self, z: dict) -> None:
        omni.usd.get_context().new_stage()
        st = self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
        scene = UsdPhysics.Scene.Define(st, "/World/physics")
        g = np.asarray(z["gravity"], float)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(*(g / np.linalg.norm(g)).tolist()))
        scene.CreateGravityMagnitudeAttr(float(np.linalg.norm(g)))
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateTimeStepsPerSecondAttr(HZ)
        px.CreateSolverTypeAttr("TGS")
        px.CreateEnableCCDAttr(True)
        xpos, xquat = np.asarray(z["xpos"]), np.asarray(z["xquat"])
        NB = len(xpos)
        self.free = [int(b) for b in z["free_bodies"]]
        self.base, self.pads, robot = int(z["base"]), [int(b) for b in z["pads"]], [int(b) for b in z["robot"]]
        mats = {}

        def material(mu):
            mu = round(float(mu), 3)
            if mu not in mats:
                path = f"/World/mat_{len(mats)}"
                UsdShade.Material.Define(st, path)
                m = UsdPhysics.MaterialAPI.Apply(st.GetPrimAtPath(path))
                m.CreateStaticFrictionAttr(mu); m.CreateDynamicFrictionAttr(mu); m.CreateRestitutionAttr(0.0)
                # "min": the pad-part pair then runs at the pad's 0.70, as in MuJoCo where the pads have priority=1
                # (Dan's agents, #50). Cost: part-table and part-fixture pairs take the lower value, MuJoCo the higher.
                PhysxSchema.PhysxMaterialAPI.Apply(st.GetPrimAtPath(path)).CreateFrictionCombineModeAttr(
                    os.environ.get("COSIM_FRICTION_COMBINE", "min"))
                mats[mu] = UsdShade.Material(st.GetPrimAtPath(path))
            return mats[mu]

        self.ops = {}
        for b in range(NB):
            x = UsdGeom.Xform.Define(st, f"/World/b{b}")
            t_op = x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            r_op = x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            t_op.Set(Gf.Vec3d(*map(float, xpos[b]))); r_op.Set(q(xquat[b]))
            self.ops[b] = (t_op, r_op)
            prim = x.GetPrim()
            if b == 0:
                continue
            rb = UsdPhysics.RigidBodyAPI.Apply(prim)
            if b in self.pads:
                ms = UsdPhysics.MassAPI.Apply(prim)
                ms.CreateMassAttr(max(0.05, float(z["body_mass"][b])))
                pr = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                pr.CreateDisableGravityAttr(True)
                pr.CreateSolverPositionIterationCountAttr(16)
                fp = UsdPhysics.FilteredPairsAPI.Apply(prim)
                for o in robot:
                    if o != b:
                        fp.CreateFilteredPairsRel().AddTarget(f"/World/b{o}")
            elif b in self.free:
                ms = UsdPhysics.MassAPI.Apply(prim)
                ms.CreateMassAttr(float(z["body_mass"][b]))
                ms.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, z["body_inertia"][b])))
                ms.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, z["body_ipos"][b])))
                iq = z["body_iquat"][b]
                ms.CreatePrincipalAxesAttr(Gf.Quatf(float(iq[0]), Gf.Vec3f(*map(float, iq[1:]))))
                pr = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                pr.CreateEnableCCDAttr(True)
                pr.CreateSolverPositionIterationCountAttr(16)
                pr.CreateSolverVelocityIterationCountAttr(4)
            else:
                rb.CreateKinematicEnabledAttr(True)
        for i in range(len(z["g_type"])):
            b, gt, sz = int(z["g_body"][i]), int(z["g_type"][i]), z["g_size"][i]
            path = f"/World/b{b}/g{i}"
            if gt == 0:
                geom = UsdGeom.Cube.Define(st, path); geom.CreateSizeAttr(2.0)
                xf = UsdGeom.Xformable(geom)
                xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, z["g_pos"][i])) + Gf.Vec3d(0, 0, -0.5))
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q(z["g_quat"][i]))
                xf.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.5))
            else:
                if gt == 6:
                    geom = UsdGeom.Cube.Define(st, path); geom.CreateSizeAttr(2.0)
                elif gt == 5:
                    geom = UsdGeom.Cylinder.Define(st, path)
                    geom.CreateRadiusAttr(float(sz[0])); geom.CreateHeightAttr(float(2 * sz[1])); geom.CreateAxisAttr("Z")
                elif gt == 3:
                    geom = UsdGeom.Capsule.Define(st, path)
                    geom.CreateRadiusAttr(float(sz[0])); geom.CreateHeightAttr(float(2 * sz[1])); geom.CreateAxisAttr("Z")
                elif gt == 2:
                    geom = UsdGeom.Sphere.Define(st, path); geom.CreateRadiusAttr(float(sz[0]))
                elif gt == 7:
                    mid = int(z["g_mesh"][i])
                    v, f = z["hulls"][mid]
                    geom = UsdGeom.Mesh.Define(st, path)
                    geom.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in v])
                    geom.CreateFaceVertexCountsAttr([3] * len(f))
                    geom.CreateFaceVertexIndicesAttr([int(k) for k in np.asarray(f).reshape(-1)])
                else:
                    continue
                xf = UsdGeom.Xformable(geom)
                xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, z["g_pos"][i])))
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q(z["g_quat"][i]))
                if gt == 6:
                    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, sz)))
            p = geom.GetPrim()
            UsdPhysics.CollisionAPI.Apply(p)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
            pc.CreateContactOffsetAttr(0.002); pc.CreateRestOffsetAttr(0.0)
            # MuJoCo's torsional friction (geom friction[1], metres: spin torque <= coef x normal force) as PhysX's
            # torsional patch: PhysX resists spin with friction x normal force x patch radius
            mu, tor = float(z["g_friction"][i][0]), float(z["g_friction"][i][1])
            if tor > 0 and mu > 0:
                pc.CreateTorsionalPatchRadiusAttr(tor / mu); pc.CreateMinTorsionalPatchRadiusAttr(tor / mu)
            if gt == 7:
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material(z["g_friction"][i][0]),
                                                     UsdShade.Tokens.weakerThanDescendants, "physics")
        # pads on force-capped D6 joints to the gripper base, frames fixed at the build pose
        Rb0 = rot(xquat[self.base])
        self.RA, self.p0, self.drives = {}, {}, {}
        for j, b in enumerate(self.pads):
            other = self.pads[1 - j]
            ax = Rb0.T @ (xpos[other] - xpos[b]); ax /= np.linalg.norm(ax)
            tmp = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
            ay = np.cross(tmp, ax); ay /= np.linalg.norm(ay)
            RA = np.stack([ax, ay, np.cross(ax, ay)], axis=1)
            p0 = Rb0.T @ (xpos[b] - xpos[self.base])
            self.RA[b], self.p0[b] = RA, p0
            jp = UsdPhysics.Joint.Define(st, f"/World/pad_joint{j}")
            jp.CreateBody0Rel().SetTargets([f"/World/b{self.base}"])
            jp.CreateBody1Rel().SetTargets([f"/World/b{b}"])
            jp.CreateLocalPos0Attr(Gf.Vec3f(*map(float, p0)))
            jp.CreateLocalRot0Attr(Gf.Quatf(*map(float, mat2q(RA))))
            jp.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            jp.CreateLocalRot1Attr(Gf.Quatf(*map(float, mat2q((Rb0.T @ rot(xquat[b])).T @ RA))))
            jprim = jp.GetPrim()
            for dof in ("rotX", "rotY", "rotZ"):
                lim = UsdPhysics.LimitAPI.Apply(jprim, dof); lim.CreateLowAttr(1.0); lim.CreateHighAttr(-1.0)
            self.drives[b] = {}
            for dof, kk, f in (("transX", K, PAD_FORCE), ("transY", 1e6, 2000.0), ("transZ", 1e6, 2000.0)):
                d = UsdPhysics.DriveAPI.Apply(jprim, dof)
                d.CreateTypeAttr("force"); d.CreateStiffnessAttr(kk)
                d.CreateDampingAttr(200.0 if dof == "transX" else 2000.0); d.CreateMaxForceAttr(f)
                d.CreateTargetPositionAttr(0.0)
                self.drives[b][dof] = d.GetTargetPositionAttr()
        self.kin = [b for b in range(1, NB) if b not in self.free and b not in self.pads]
        self.prev = np.concatenate([xpos, xquat], axis=1)
        self.sim = get_physx_simulation_interface()
        omni.physx.get_physx_interface().start_simulation()
        self.t = 0.0

    def world(self, b):
        m = UsdGeom.Xformable(self.stage.GetPrimAtPath(f"/World/b{b}")).ComputeLocalToWorldTransform(0)
        t, r = m.ExtractTranslation(), m.ExtractRotationQuat()
        return [t[0], t[1], t[2], r.GetReal(), *r.GetImaginary()]

    def step(self, poses: np.ndarray, push: bool, sub_dt: float) -> np.ndarray:
        n = max(1, round(sub_dt * HZ))
        dt = sub_dt / n
        for s in range(len(poses)):
            cur = poses[s]
            for i in range(1, n + 1):
                a = i / n
                for b in self.kin:
                    p = (1 - a) * self.prev[b, :3] + a * cur[b, :3]
                    q0, q1 = self.prev[b, 3:], cur[b, 3:].copy()
                    if np.dot(q0, q1) < 0:
                        q1 = -q1
                    qq = (1 - a) * q0 + a * q1
                    qq /= np.linalg.norm(qq)
                    self.ops[b][0].Set(Gf.Vec3d(*map(float, p))); self.ops[b][1].Set(q(qq))
                Rb = rot((1 - a) * self.prev[self.base, 3:] + a * cur[self.base, 3:])
                pb = (1 - a) * self.prev[self.base, :3] + a * cur[self.base, :3]
                for b in self.pads:
                    pp = (1 - a) * self.prev[b, :3] + a * cur[b, :3]
                    r = self.RA[b].T @ (Rb.T @ (pp - pb) - self.p0[b])
                    self.drives[b]["transX"].Set(float(r[0] + (PUSH if push else 0.0)))
                    self.drives[b]["transY"].Set(float(r[1])); self.drives[b]["transZ"].Set(float(r[2]))
                self.sim.simulate(dt, self.t)
                self.sim.fetch_results()
                self.t += dt
            self.prev = cur
        return np.array([self.world(b) for b in self.free])


L = Listener(("127.0.0.1", PORT), authkey=b"s2s")
print("[isaac] READY", flush=True)
conn = L.accept()
w = World()
while True:
    msg = conn.recv()
    if msg[0] == "build":
        t0 = time.time()
        w.build(unpack(msg[1]))
        conn.send(("ok", round(time.time() - t0, 2)))
    elif msg[0] == "step":
        conn.send(w.step(unpack(msg[1]), bool(msg[2]), float(msg[3])).tolist())
    else:
        conn.send("bye")
        break
app.close()
