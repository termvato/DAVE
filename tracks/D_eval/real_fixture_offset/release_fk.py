"""Where did the demonstrators release the part on the REAL cell, in the robot frame, against the simulator's nominal seats?
Forward kinematics of the recorded joints at the last frame before each release, with the engine's own robot model.
usage: release_fk.py <real dataset dir> <embodiment.py> <engine assets dir> <fixture_v3.json>"""
import importlib.util, json, math, sys
from pathlib import Path
import numpy as np, mujoco
import pyarrow.parquet as pq

d, emb_path, assets, spec_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
sp = importlib.util.spec_from_file_location('emb', emb_path); emb = importlib.util.module_from_spec(sp); sp.loader.exec_module(emb)
emb.set_assets(assets)
model = emb.robot_spec().compile(); data = mujoco.MjData(model)
qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in emb.ARM_JOINTS])
site = model.site(emb.GRIPPERFRAME).id
def fk(q):
    data.qpos[qadr] = q; mujoco.mj_kinematics(model, data)
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()
HOME = np.array(emb.HOME_Q)
p_home, R_home = fk(HOME)
print('model check: tool point at HOME_Q', np.round(p_home, 4), 'tool axis', np.round(R_home[:, 2], 3))

S = json.load(open(spec_path)); TABLE_Z = -0.187
NOM = (0.594, 0.009, math.radians(-90.0))
def world(l):
    c, s = math.cos(NOM[2]), math.sin(NOM[2]); return np.array([NOM[0] + c * l[0] * 1e-3 - s * l[1] * 1e-3, NOM[1] + s * l[0] * 1e-3 + c * l[1] * 1e-3])
seats = {b['id']: world(b['xy']) for b in S['bores']} | {p['id']: world(p['xy']) for p in S['hex_pockets']}
tray = S['tray']; seats['tray'] = world((0.5 * sum(tray['inner_x']), 0.5 * sum(tray['inner_y'])))
top_z = TABLE_Z + S['block']['top_z'] * 1e-3
print('nominal seats (m):', {k: tuple(np.round(v, 4)) for k, v in seats.items()}, '| fixture top z', round(top_z, 4))

tabs = [pq.read_table(f, columns=['episode_index', 'frame_index', 'task_index', 'observation.state', 'action']) for f in sorted(d.glob('data_chunk-000_file-*.parquet'))]
ep = np.concatenate([np.asarray(t['episode_index']) for t in tabs]); fr = np.concatenate([np.asarray(t['frame_index']) for t in tabs])
ti = np.concatenate([np.asarray(t['task_index']) for t in tabs])
st = np.concatenate([np.stack(t['observation.state'].to_pylist()) for t in tabs]); ac = np.concatenate([np.stack(t['action'].to_pylist()) for t in tabs])

rows = []; first_dev = []
for e in sorted(set(ep.tolist())):
    idx = np.flatnonzero(ep == e); idx = idx[np.argsort(fr[idx])]
    q, g, cmd, task = st[idx, :6], st[idx, 6], ac[idx, 6], int(ti[idx[0]])
    first_dev.append(float(np.max(np.abs(q[0] - HOME))))
    closed = cmd <= 0.05
    rel = [i for i in range(1, len(cmd)) if closed[i - 1] and not closed[i]]
    best = None
    for i in rel:                       # a release with a part in the hand: the reading before it is a held width
        j0 = i - 1
        while j0 > 0 and closed[j0 - 1]: j0 -= 1
        held = float(np.median(g[max(j0, i - 12):i]))
        if held > 0.10 and i - j0 >= 10:
            best = (i, j0, held)
    if best is None:
        rows.append((e, task, None)); continue
    i, j0, held = best
    p, R = fk(q[i - 1]); axis = R[:, 2]
    pg, Rg = fk(q[min(j0 + 8, i - 1)])                      # where the part was picked up (hand closed)
    # the point where the tool axis meets the fixture's top plane (handles a tilted tool)
    t = (top_z - p[2]) / axis[2] if abs(axis[2]) > 0.2 else 0.0
    pt = p + t * axis
    rows.append((e, task, dict(p=p, pt=pt, axis=axis, held=held, pick=pg, n=len(cmd), i=i)))

fd = np.array(first_dev)
print(f'\nfirst frame against HOME_Q, max joint difference: within 0.001 rad in {int((fd < 1e-3).sum())}/90, within 0.05 rad in {int((fd < 0.05).sum())}/90; largest {fd.max():.4f} rad; sorted top 6: {np.round(np.sort(fd)[-6:], 4)}')

names = {0: 'tray task', 1: 'nut into hex pocket', 2: 'bolt into round hole'}
for task in (2, 1, 0):
    R_ = [r for r in rows if r[1] == task and r[2] is not None]
    miss = sum(1 for r in rows if r[1] == task and r[2] is None)
    print(f'\n===== {names[task]}: {len(R_)} episodes with a held release ({miss} without)')
    if not R_: continue
    P = np.array([r[2]['p'] for r in R_]); PT = np.array([r[2]['pt'] for r in R_]); AX = np.array([r[2]['axis'] for r in R_]); H = np.array([r[2]['held'] for r in R_])
    tilt = np.degrees(np.arccos(np.clip(-AX[:, 2], -1, 1)))
    print('  held reading at release: median %.3f (x 149.4 mm = %.1f mm); tool tilt from vertical: median %.1f deg, max %.1f deg' % (np.median(H), np.median(H) * 149.4, np.median(tilt), tilt.max()))
    print('  tool point at release  x: median %.4f (sd %.4f)  y: median %.4f (sd %.4f)  z: median %.4f' % (np.median(P[:, 0]), P[:, 0].std(), np.median(P[:, 1]), P[:, 1].std(), np.median(P[:, 2])))
    print('  tool axis on fixture top x: median %.4f (sd %.4f)  y: median %.4f (sd %.4f)' % (np.median(PT[:, 0]), PT[:, 0].std(), np.median(PT[:, 1]), PT[:, 1].std()))
    # which nominal seat is nearest, per episode
    cand = [k for k in seats if (k.startswith('bore') if task == 2 else k.startswith('hex') if task == 1 else k == 'tray')]
    near = [min(cand, key=lambda k: np.hypot(*(pt[:2] - seats[k]))) for pt in PT]
    for k in sorted(set(near)):
        sel = np.array([n == k for n in near]); dxy = PT[sel, :2] - seats[k]
        vert = tilt[sel] < 10
        print(f'  nearest nominal seat {k} {tuple(np.round(seats[k], 4))}: {int(sel.sum())} episodes; release minus nominal: dx mean {dxy[:, 0].mean() * 1000:+.1f} mm (sd {dxy[:, 0].std() * 1000:.1f}), dy mean {dxy[:, 1].mean() * 1000:+.1f} mm (sd {dxy[:, 1].std() * 1000:.1f}); median dx {np.median(dxy[:, 0]) * 1000:+.1f}, dy {np.median(dxy[:, 1]) * 1000:+.1f}; near-vertical tool only ({int(vert.sum())}): dx {np.median(dxy[vert, 0]) * 1000 if vert.any() else float("nan"):+.1f}, dy {np.median(dxy[vert, 1]) * 1000 if vert.any() else float("nan"):+.1f}')
    for r in R_[:6]:
        v = r[2]; print('    ep %2d: release tool xyz %s, on top plane %s, tilt %.0f deg, held %.3f, picked at %s' % (r[0], np.round(v['p'], 3), np.round(v['pt'][:2], 3), math.degrees(math.acos(max(-1, min(1, -v['axis'][2])))), v['held'], np.round(v['pick'][:2], 3)))
