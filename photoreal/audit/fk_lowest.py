"""Lowest gripper point (world z, table top = 0 in the organisers' sim) per frame, from real joint states."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

s = Sim()
m, d = s.m, s.d
geoms = [g for g in s.robot_geoms if m.geom_group[g] == 2 and m.body(m.geom_bodyid[g]).name.startswith("gripper/")
         and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
verts = {}
for g in geoms:
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    verts[g] = v
out = {}
for ep in sorted(episodes()):
    st = states(ep)
    zs = []
    for f, x in enumerate(st):
        s.set_state(x)
        z = min((d.geom_xpos[g] + verts[g] @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min() for g in geoms)
        zs.append(z)
    zs = np.array(zs)
    out[ep] = zs
    f = int(zs.argmin())
    print(ep, episodes()[ep]["tasks"][0][:20], f"min z {zs.min()*1000:.1f} mm at frame {f}, grip {st[f,6]:.2f}")
np.savez(TMP / "fk_lowest.npz", **{str(k): v for k, v in out.items()})
