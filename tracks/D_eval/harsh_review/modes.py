"""Classify every failed episode by how its time was spent (from the policy log)."""
import json, re, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
tot = collections.Counter(); ex = collections.defaultdict(list); nfail = 0; n = 0
wasted = collections.Counter()
for path in sys.argv[1:]:
    rep, rows = analyse(path)
    for r in rows:
        n += 1
        if r['ok']: continue
        nfail += 1
        L = r['log']
        ndiv = sum('diverged at plan step' in l for l in L)
        grip_div = [(float(m.group(1)), float(m.group(2))) for l in L for m in [re.search(r'grip ([\d.]+) vs ([\d.]+)', l)] if m]
        nnoplan = sum('no twin plan succeeds' in l for l in L)
        nlost = sum('not found (best d' in l or 'not seen: searching' in l for l in L)
        nidle = sum('no goals left' in l or 'seats look full' in l for l in L)
        nbudget = sum('compute budget used' in l for l in L)
        nguard = sum('planning time guard' in l for l in L)
        nerr = sum('script error' in l or 'act error' in l for l in L)
        nstop = r['end'] == 'protective_stop'
        empty = sum(1 for g, gp in grip_div if g < 0.16 and gp - g > 0.06)      # closed on (almost) nothing
        wider = sum(1 for g, gp in grip_div if g - gp > 0.06)                    # something bigger than expected in hand
        narrower = sum(1 for g, gp in grip_div if gp - g > 0.06 and g >= 0.16)   # something smaller than expected in hand
        if nstop: mode = 'protective stop'
        elif nerr: mode = 'script exception'
        elif wider >= 2: mode = 'wrong part size (gripper reads WIDER than twin), retried'
        elif empty >= 2 and nlost < 3: mode = 'grasp closes on nothing, same retry'
        elif nlost >= 3: mode = 'part lost after we moved/disturbed it (searching last place)'
        elif nnoplan >= 3: mode = 'twin finds no plan: idle loop'
        elif narrower >= 2: mode = 'gripper reads NARROWER than twin (not empty), retried'
        elif nidle >= 1: mode = 'believed done / no goals (wrong goal or missed part)'
        elif ndiv >= 1: mode = 'single divergence then out of time'
        else: mode = 'other (ran out of steps)'
        tot[mode] += 1
        ex[mode].append(f"{r['task']}:{r['seed']}")
print(f"episodes {n}, failed {nfail}")
for m, c in tot.most_common():
    print(f"{c:3d}  {m:62s} e.g. {', '.join(ex[m][:4])}")
