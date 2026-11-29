import json, re, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
want = set(sys.argv[2:]) if len(sys.argv) > 2 else None
rep, rows = analyse(sys.argv[1])
for r in rows:
    if r['ok']: continue
    if want and str(r['seed']) not in want: continue
    print('=' * 100)
    print(r['task'], r['seed'], 'score', round(r['score'], 1), 'steps', r['steps'], 'act_s', r['act_s'])
    keep = ('instruction', 'goals', 'diverged', 'twin plan', 'checkpoint', 'refine nut size', 'head width', 'relocate',
            'no twin plan', 'identity', 'retyped', 're-targeted', 'not found', 'goal view', 'robustness', 'parts [', 'same divergence', 'unseen', 'policy] step', 'verified', 'occupied', 'second survey', 'clash')
    last = None
    n = 0
    for l in r['log']:
        if any(k in l for k in keep):
            s = l[:230]
            if s == last: continue
            last = s; n += 1
            if n > 60: print('   ...'); break
            print('   ', s)
