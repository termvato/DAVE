import json, re, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
tab = collections.Counter(); eps = collections.defaultdict(set); okc = collections.Counter()
tot_fail = 0; fail_with_div = 0; fail_loop = 0
for path in sys.argv[1:]:
    rep, rows = analyse(path)
    for r in rows:
        L = r['log']
        goal = None
        divs = []
        for l in L:
            m = re.match(r"\[agent\] twin plan \[\('([^']+)', '([^']+)'\)", l)
            if m: goal = (m.group(1).split('#')[0].split('@')[0], m.group(2))
            m = re.search(r"diverged at plan step (\d+): grip ([\d.]+) vs ([\d.]+), dq ([\d.]+)", l)
            if m:
                g, gp, dq = float(m.group(2)), float(m.group(3)), float(m.group(4))
                kind = 'grip' if abs(g - gp) > 0.06 else 'joint'
                divs.append((goal, round(g, 2), round(gp, 2), kind))
        if not r['ok']:
            tot_fail += 1
            if divs: fail_with_div += 1
            if len(divs) >= 3: fail_loop += 1
        for d in divs:
            tab[(d[0][0] if d[0] else None, d[1], d[2], d[3])] += 1
            eps[(d[0][0] if d[0] else None, d[1], d[2], d[3])].add((r['task'], r['seed'], r['ok']))
print(f"failed episodes {tot_fail}; with >=1 divergence {fail_with_div}; with >=3 divergences (retry loop) {fail_loop}")
print(f"{'first goal part':16s} {'real':>5s} {'twin':>5s} {'kind':>5s} {'count':>5s}  episodes (ok?)")
for k, c in tab.most_common(40):
    e = eps[k]
    print(f"{str(k[0]):16s} {k[1]:5.2f} {k[2]:5.2f} {k[3]:>5s} {c:5d}  {len(e)} eps, {sum(1 for x in e if x[2])} succeeded; {sorted({x[0] for x in e})[:4]}")
