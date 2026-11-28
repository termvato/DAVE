"""Success by the start pose of the goal parts (from the policy's own first survey lines)."""
import json, re, sys, collections, statistics as st
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
agg = collections.defaultdict(list)
fails = []
for path in sys.argv[1:]:
    rep, rows = analyse(path)
    for r in rows:
        L = r['log']
        parts_line = next((l for l in L if l.startswith('[perc] parts ')), '')
        goals_line = next((l for l in L if l.startswith('[perc] goals ')), '')
        poses = dict(re.findall(r"\('([^']+)', \[[^\]]*\], ('?\w+'?)\)", parts_line))
        goal_parts = re.findall(r"\('([^']+)', '([^']+)'\)", goals_line)
        cats = []
        for n, seat in goal_parts:
            p = poses.get(n, 'None').strip("'")
            kind = 'bolt' if n.startswith('bolt') else 'nut' if n.startswith('nut') else 'washer' if n.startswith('washer') else n
            if kind == 'nut':
                # on-edge nuts are not marked in the parts line; use the checkpoint line
                p = 'on_edge?' if any('nut toppled' in l for l in L) else 'flat'
            cats.append(f"{kind}:{p}")
        key = '+'.join(sorted(cats)) or 'no-goals'
        agg[key].append(r)
        if not r['ok']:
            why = [l for l in L if any(k in l for k in ('diverged', 'no twin plan', 'err ', 'protective', 'not found', 'holding', 'budget'))]
            fails.append((path.split('/')[-1][:12], r['task'], r['seed'], key, r['score'], collections.Counter(re.sub(r'[\d.]+', '#', w)[:90] for w in why).most_common(3)))
print(f"{'goal parts (start pose)':40s} {'ok':>8s} {'rate':>5s} {'pts':>6s} {'steps':>6s} {'Q':>5s}")
for k, rs in sorted(agg.items(), key=lambda kv: -len(kv[1])):
    ok = [r for r in rs if r['ok']]
    print(f"{k:40s} {len(ok):3d}/{len(rs):<4d} {len(ok)/len(rs):5.0%} {st.mean(r['score'] for r in rs):6.1f} "
          f"{st.mean(r['steps'] for r in ok) if ok else float('nan'):6.0f} {st.mean(r['q'] for r in ok) if ok else float('nan'):5.2f}")
print('\nFAILED EPISODES')
for f in fails:
    print(' ', f)
