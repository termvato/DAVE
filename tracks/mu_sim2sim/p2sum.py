"""mu sim2sim: per-arm, per-task table (finishes, mean points, quality and steps of finished, stops, real-arm mode seen) of results/."""
import glob, json, os, statistics as st
R = str(__import__('pathlib').Path(__file__).resolve().parent / 'results') + '/'
for arm in ['p2nom', 'p2cone', 'p2soft', 'p2grip', 'p2f90', 'p2f80', 'p2f75', 'p2pad90', 'p2pad80', 'p2pad70', 'p2fric', 'p2all', 'h_nom', 'h_pad80', 'h_pad70', 'd_nom', 'd_pad80', 'd_pad70']:
    fs = glob.glob(R + f'*_{arm}_*.json')
    if not fs:
        print(arm, 'pending'); continue
    d = json.load(open(max(fs, key=os.path.getmtime)))
    for t in ('bolt_to_tray', 'bolt_and_nut_to_fixture'):
        eps, real, stops, errs = [], 0, 0, 0
        for r in d['raw']:
            if not isinstance(r, dict): continue
            if 'error' in r and r.get('task') == t: errs += 1
            if r.get('task') != t: continue
            for e in r.get('episodes', []):
                eps.append(e)
                real += any('[agent] real arm' in l for l in e.get('log') or [])
                stops += e.get('end_reason') == 'safety_stop' or 'stop' in str(e.get('failure_code') or '')
        fin = [e for e in eps if e['success']]
        m = lambda k, L: round(st.mean(e[k] for e in L), 2) if L else None
        print(f"{arm:7s} {t:24s} fin {len(fin)}/{len(eps)} pts {m('score', eps)} Q {m('quality', fin)} steps {m('steps', fin)} stops {stops} real {real} errs {errs}")
