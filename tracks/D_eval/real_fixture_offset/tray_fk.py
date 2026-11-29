"""Tray task on the real cell: where the demonstrators released the bolt, against the tray drawn at the nominal and at the recorded fixture pose."""
import importlib.util, math, sys
from pathlib import Path
import numpy as np, mujoco
import pyarrow.parquet as pq
d, emb_path, assets = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; L = 0.137
sp = importlib.util.spec_from_file_location('emb', emb_path); emb = importlib.util.module_from_spec(sp); sp.loader.exec_module(emb)
emb.set_assets(assets); model = emb.robot_spec().compile(); data = mujoco.MjData(model)
qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in emb.ARM_JOINTS]); site = model.site(emb.GRIPPERFRAME).id
def fk(q):
    data.qpos[qadr] = q; mujoco.mj_kinematics(model, data); return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3)[:, 2].copy()
tabs = [pq.read_table(f, columns=['episode_index', 'frame_index', 'task_index', 'observation.state', 'action']) for f in sorted(d.glob('data_chunk-000_file-*.parquet'))]
ep = np.concatenate([np.asarray(t['episode_index']) for t in tabs]); fr = np.concatenate([np.asarray(t['frame_index']) for t in tabs]); ti = np.concatenate([np.asarray(t['task_index']) for t in tabs])
st = np.concatenate([np.stack(t['observation.state'].to_pylist()) for t in tabs]); ac = np.concatenate([np.stack(t['action'].to_pylist()) for t in tabs])
pts = []
for e in sorted(set(ep[ti == 0].tolist())):
    idx = np.flatnonzero(ep == e); idx = idx[np.argsort(fr[idx])]
    q, g, cmd = st[idx, :6], st[idx, 6], ac[idx, 6]
    closed = cmd <= 0.05
    rel = [i for i in range(1, len(cmd)) if closed[i - 1] and not closed[i]]
    best = None
    for i in rel:
        j0 = i - 1
        while j0 > 0 and closed[j0 - 1]: j0 -= 1
        held = float(np.median(g[max(j0, i - 12):i]))
        if held > 0.10 and i - j0 >= 10: best = (i, j0, held)
    if best is None: continue
    i, j0, held = best
    p, a = fk(q[i - 1]); c = p + L * a
    pts.append((e, c[0], c[1], c[2], held, math.degrees(math.acos(max(-1, min(1, -a[2]))))))
P = np.array(pts)
def tray(x0, y0):   # fixture yaw -90 deg: local y -> world x, local x -> world -y
    return (x0 - 0.111, x0 + 0.111, y0 + 0.026, y0 + 0.121)
for name, (x0, y0) in (('nominal  (0.594, 0.009)', (0.594, 0.009)), ('recorded (0.573, 0.007)', (0.573, 0.007))):
    xa, xb, ya, yb = tray(x0, y0)
    inside = (P[:, 1] > xa) & (P[:, 1] < xb) & (P[:, 2] > ya) & (P[:, 2] < yb)
    # distance outside the rectangle along x only, for points inside in y
    iny = (P[:, 2] > ya) & (P[:, 2] < yb)
    print('tray at %s: x %.3f..%.3f, y %.3f..%.3f | releases inside: %d of %d | inside in y: %d, of those beyond the far end (+x): %d, before the near end (-x): %d' % (name, xa, xb, ya, yb, inside.sum(), len(P), iny.sum(), (P[iny, 1] > xb).sum(), (P[iny, 1] < xa).sum()))
print('release points (pad centre) x: min %.3f, 5%% %.3f, median %.3f, 95%% %.3f, max %.3f' % (P[:, 1].min(), np.percentile(P[:, 1], 5), np.median(P[:, 1]), np.percentile(P[:, 1], 95), P[:, 1].max()))
print('release points (pad centre) y: min %.3f, median %.3f, max %.3f | height above the table: median %.0f mm' % (P[:, 2].min(), np.median(P[:, 2]), P[:, 2].max(), (np.median(P[:, 3]) + 0.187) * 1000))
print('sorted x of the releases that are inside the tray in y:', np.round(np.sort(P[(P[:, 2] > 0.03) & (P[:, 2] < 0.135), 1]), 3))
