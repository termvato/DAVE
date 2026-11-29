"""Nut task on the real cell: where is the nut at release, using the finger length measured at the pick of the same episode."""
import importlib.util, json, math, sys
from pathlib import Path
import numpy as np, mujoco
import pyarrow.parquet as pq
d, emb_path, assets = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sp = importlib.util.spec_from_file_location('emb', emb_path); emb = importlib.util.module_from_spec(sp); sp.loader.exec_module(emb)
emb.set_assets(assets); model = emb.robot_spec().compile(); data = mujoco.MjData(model)
qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in emb.ARM_JOINTS]); site = model.site(emb.GRIPPERFRAME).id
def fk(q):
    data.qpos[qadr] = q; mujoco.mj_kinematics(model, data); return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3)[:, 2].copy()
TABLE_Z, TOP_Z = -0.187, -0.187 + 0.115
NUT_H = float(sys.argv[4]); SEAT = np.array([0.6715, -0.0684]); FLOOR = float(sys.argv[5])
tabs = [pq.read_table(f, columns=['episode_index', 'frame_index', 'task_index', 'observation.state', 'action']) for f in sorted(d.glob('data_chunk-000_file-*.parquet'))]
ep = np.concatenate([np.asarray(t['episode_index']) for t in tabs]); fr = np.concatenate([np.asarray(t['frame_index']) for t in tabs]); ti = np.concatenate([np.asarray(t['task_index']) for t in tabs])
st = np.concatenate([np.stack(t['observation.state'].to_pylist()) for t in tabs]); ac = np.concatenate([np.stack(t['action'].to_pylist()) for t in tabs])
out = []
print('ep | pick: tool z, tilt, finger length L | release: tilt, tilt direction (x,y) | nut centre x, y, z (z expected %.4f seated) | minus nominal dx, dy mm' % (FLOOR + NUT_H / 2))
for e in sorted(set(ep[ti == 1].tolist())):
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
    # the pick: the frame in the first second of the hold where the tool is lowest (the nut is still on the table)
    seg = range(j0, min(j0 + 25, i))
    zs = [fk(q[k])[0][2] for k in seg]; kp = list(seg)[int(np.argmin(zs))]
    pp, ap = fk(q[kp]); L = (TABLE_Z + NUT_H / 2 - pp[2]) / ap[2]
    pr, ar = fk(q[i - 1]); c = pr + L * ar
    tilt_p = math.degrees(math.acos(max(-1, min(1, -ap[2])))); tilt_r = math.degrees(math.acos(max(-1, min(1, -ar[2]))))
    out.append((e, L, tilt_p, tilt_r, ar[0], ar[1], c[0], c[1], c[2], held))
    print('%2d | %.4f %4.1f deg L=%.4f | %4.1f deg (%+.2f,%+.2f) | %.4f %.4f %.4f | %+6.1f %+6.1f%s' % (e, pp[2], tilt_p, L, tilt_r, ar[0], ar[1], c[0], c[1], c[2], (c[0] - SEAT[0]) * 1000, (c[1] - SEAT[1]) * 1000, '' if abs(held - 0.308) < 0.012 else '   (held %.3f)' % held))
A = np.array(out)
ok = (np.abs(A[:, 1] - np.median(A[:, 1])) < 0.02) & (np.abs(A[:, 8] - (FLOOR + NUT_H / 2)) < 0.03) & (np.hypot(A[:, 6] - SEAT[0], A[:, 7] - SEAT[1]) < 0.06)
print('\nfinger length L (tool point to pad centre): median %.4f m, sd %.4f' % (np.median(A[:, 1]), A[:, 1].std()))
print('episodes kept (plausible L, released within 3 cm of the seated height, within 6 cm of the pocket): %d of %d' % (ok.sum(), len(A)))
B = A[ok]
dx, dy = (B[:, 6] - SEAT[0]) * 1000, (B[:, 7] - SEAT[1]) * 1000
print('nut centre at release minus NOMINAL hex_m30: dx median %+.1f mm, mean %+.1f, sd %.1f, range %+.1f..%+.1f | dy median %+.1f mm, mean %+.1f, sd %.1f, range %+.1f..%+.1f' % (np.median(dx), dx.mean(), dx.std(), dx.min(), dx.max(), np.median(dy), dy.mean(), dy.std(), dy.min(), dy.max()))
print('standard error of the mean: dx %.1f mm, dy %.1f mm (n=%d)' % (dx.std() / math.sqrt(len(dx)), dy.std() / math.sqrt(len(dy)), len(dx)))
print('release height of the nut centre: median %.4f (seated would be %.4f; top plane %.4f)' % (np.median(B[:, 8]), FLOOR + NUT_H / 2, TOP_Z))
v = B[B[:, 3] < 12]
if len(v): print('near-vertical releases only (tilt < 12 deg, n=%d): dx median %+.1f, dy median %+.1f' % (len(v), np.median((v[:, 6] - SEAT[0]) * 1000), np.median((v[:, 7] - SEAT[1]) * 1000)))
# does the offset depend on the tilt direction? intercept at zero tilt
if len(B) > 5:
    X = np.c_[np.ones(len(B)), B[:, 4]]; bx = np.linalg.lstsq(X, dx, rcond=None)[0]
    Y = np.c_[np.ones(len(B)), B[:, 5]]; by = np.linalg.lstsq(Y, dy, rcond=None)[0]
    print('regression on the tool axis components: dx at zero tilt %+.1f mm (slope %+.0f mm per unit axis_x); dy at zero tilt %+.1f mm (slope %+.0f)' % (bx[0], bx[1], by[0], by[1]))
