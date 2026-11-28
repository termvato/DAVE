"""One compact block per failed episode: instruction, first survey, goals, then the distinct events in order (counts)."""
import json, re, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
skip = set(sys.argv[2:])
rep, rows = analyse(sys.argv[1])
for r in rows:
    if r['ok'] or str(r['seed']) in skip: continue
    L = r['log']
    ins = next((l for l in L[::-1] if l.startswith('[perc] instruction:')), '')
    print('=' * 60, r['task'], r['seed'], 'score', round(r['score'], 1))
    print('  ', ins[20:200])
    ev = collections.OrderedDict()
    for l in L:
        if l.startswith('[perc] instruction') or l.startswith('[policy]') or 'robustness' in l or 'refine nut size' in l or 'head width' in l or 'cam [' in l: continue
        k = re.sub(r'-?\d+\.\d+', '#', l)
        k = re.sub(r'\b\d+\b', '#', k)[:150]
        ev[k] = ev.get(k, 0) + 1
    for k, c in list(ev.items())[:13]:
        print(f'   x{c:<2d} {k}')
