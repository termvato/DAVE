"""Bolt task and tray task on the real cell: pad-centre position at release with the finger length measured on the nut task."""
import importlib.util, math, sys
from pathlib import Path
import numpy as np, mujoco
import pyarrow.parquet as pq
d, emb_path, assets = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; L = float(sys.argv[4])
sp = importlib.util.spec_from_file_location('emb', emb_path); emb = importlib.util.module_from_spec(sp); sp.loader.exec_module(emb)
emb.set_assets(assets); model = emb.robot_spec().compile(); data = mujoco.MjData(model)
qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in emb.ARM_JOINTS]); site = model.site(emb.GRIPPERFRAME).id
def fk(q):
    data.qpos[qadr] = q; mujoco.mj_kinematics(model, data); return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3)[:, 2].copy()
tabs = [pq.read_table(f, columns=['episode_index', 'frame_index', 'task_index', 'observation.state', 'action']) for f in sorted(d.glob('data_chunk-000_file-*.parquet'))]
ep = np.concatenate([np.asarray(t['episode_index']) for t in tabs]); fr = np.concatenate([np.asarray(t['frame_index']) for t in tabs]); ti = np.concatenate([np.asarray(t['task_index']) for t in tabs])
st = np.concatenate([np.stack(t['observation.state'].to_pylist()) for t in tabs]); ac = np.concatenate([np.stack(t['action'].to_pylist()) for t in tabs])
BORES = {'bore_m24': (0.68, 0.0018), 'bore_m16': (0.5975, 0.0018), 'bore_m30': (0.5115, 0.0018)}
TOP_Z = -0.072
for task, name in ((2, 'bolt into round hole'),):
    print('=====', name, '(pad centre = tool point + %.3f m along the tool axis)' % L)
    rows = []
    for e in sorted(set(ep[ti == task].tolist())):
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
        pr, ar = fk(q[i - 1]); c = pr + L * ar
        tilt = math.degrees(math.acos(max(-1, min(1, -ar[2]))))
        # lowest pad-centre point during the last 1.5 s before the release (the insertion), and its xy
        ks = range(max(j0, i - 30), i); cs = np.array([fk(q[k])[0] + L * fk(q[k])[1] for k in ks]); low = cs[np.argmin(cs[:, 2])]
        near = min(BORES, key=lambda k: math.hypot(c[0] - BORES[k][0], c[1] - BORES[k][1]))
        rows.append((e, held, tilt, c[0], c[1], c[2], near))
        print('ep %2d held %.3f (%.0f mm) tilt %4.1f deg | pad centre at release x %.4f y %.4f z %.4f (%.0f mm above the fixture top) | nearest nominal %s: dx %+6.1f dy %+6.1f mm' % (e, held, held * 149.4, tilt, c[0], c[1], c[2], (c[2] - TOP_Z) * 1000, near, (c[0] - BORES[near][0]) * 1000, (c[1] - BORES[near][1]) * 1000))
    A = np.array([(r[3], r[4], r[5], r[2]) for r in rows])
    for k in BORES:
        sel = np.array([r[6] == k for r in rows])
        if sel.sum():
            dx = (A[sel, 0] - BORES[k][0]) * 1000; dy = (A[sel, 1] - BORES[k][1]) * 1000
            print('  %s: %d episodes, dx median %+.1f (sd %.1f), dy median %+.1f (sd %.1f)' % (k, sel.sum(), np.median(dx), dx.std(), np.median(dy), dy.std()))
