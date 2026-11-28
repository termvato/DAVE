"""For 'part lost' failures: what happened just before the part was lost, and what the survey saw afterwards."""
import json, re, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
before = collections.Counter(); after = collections.Counter(); rows_out = []
for path in sys.argv[1:]:
    rep, rows = analyse(path)
    for r in rows:
        if r['ok']: continue
        L = r['log']
        idx = next((i for i, l in enumerate(L) if 'not seen: searching' in l or '@last' in l), None)
        if idx is None: continue
        lost = re.search(r"(\w+)@last|\[perc\] (\w+) not seen", L[idx])
        lost = (lost.group(1) or lost.group(2)) if lost else '?'
        # last agent event before the loss
        ev = [l for l in L[:idx] if l.startswith('[agent]')]
        last_ev = ev[-1] if ev else ''
        ck = next((l for l in reversed(L[:idx]) if 'twin checkpoint' in l or 'diverged' in l or 'plan finished' in l or 'live run' in l), '')
        kind = ('after checkpoint: ' + ck.split('checkpoint: ')[-1]) if 'checkpoint' in ck else ('after divergence (' + re.sub(r'[\d.]+', '#', ck.split(': ', 1)[-1])[:28] + ')') if 'diverged' in ck else 'after a completed plan' if 'plan finished' in ck else 'before any action'
        # what does the survey report right after
        parts_after = next((l for l in L[idx - 6: idx + 1][::-1] if l.startswith('[perc] parts ')), '')
        names_after = re.findall(r"\('([^']+)',", parts_after)
        parts_before = next((l for l in L if l.startswith('[perc] parts ')), '')
        names_before = re.findall(r"\('([^']+)',", parts_before)
        new_clutter = sum(n.startswith('clutter') for n in names_after) - sum(n.startswith('clutter') for n in names_before)
        other_kind = [n for n in names_after if n.split('#')[0] not in [m.split('#')[0] for m in names_before]]
        a = 'a new "clutter" blob appeared' if new_clutter > 0 else ('new type appeared: ' + ','.join(other_kind)) if other_kind else 'nothing new seen (out of view or hidden)'
        before[(lost.split('_')[0], kind)] += 1; after[a] += 1
        rows_out.append((r['task'], r['seed'], lost, kind, a))
print('what was lost / when:')
for k, c in before.most_common(): print(f"  {c:3d}  {k[0]:8s} {k[1]}")
print('what the next survey showed:')
for k, c in after.most_common(): print(f"  {c:3d}  {k}")
for x in rows_out[:40]: print('   ', x)
