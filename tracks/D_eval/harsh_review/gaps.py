"""Steps spent between plans (re-perception) in SUCCESSFUL episodes, and the share of each episode not spent executing plans."""
import json, re, sys, collections, statistics as st
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse, B
gap_ck, gap_other, first, share, cknum = [], [], [], [], collections.Counter()
gain_ck = []
for path in sys.argv[1:]:
    rep, rows = analyse(path)
    for r in rows:
        if not r['ok']: continue
        L = r['log']
        # sequence of (plan_len, checkpoint?, start_step)
        plans = []
        cur = None
        for l in L:
            m = re.match(r"\[agent\] twin plan .*?: (\d+) steps, success (\w+)", l)
            if m:
                cur = dict(n=int(m.group(1)), ok=m.group(2) == 'True', ck=False, start=None)
                continue
            if cur is not None and 'twin checkpoint' in l: cur['ck'] = True
            m = re.match(r"\[agent\] speed search: (\d+) -> (\d+) steps", l)
            if m and cur is not None: cur['n'] = int(m.group(2))
            m = re.match(r"\[agent\] relocate .* and do its goal in one plan \((\d+) steps\)", l)
            if m and cur is not None: cur['n'] = int(m.group(1))
            m = re.match(r"\[policy\] step (\d+) act", l)
            if m and cur is not None:
                cur['start'] = int(m.group(1)); plans.append(cur); cur = None
        plans = [p for p in plans if p['start'] is not None]
        if not plans: continue
        first.append(plans[0]['start'])
        exec_steps = 0
        nck = 0
        for a, b in zip(plans, plans[1:]):
            gap = b['start'] - (a['start'] + a['n'])
            if gap < 0 or gap > 400: continue   # diverged plans end early: skip those
            (gap_ck if a['ck'] else gap_other).append(gap)
            if a['ck']:
                nck += 1
        cknum[nck] += 1
        if nck:
            # counterfactual: each checkpoint re-look costs 30 steps instead
            saved = sum(max(0, (b['start'] - (a['start'] + a['n'])) - 30) for a, b in zip(plans, plans[1:]) if a['ck'] and 0 <= b['start'] - (a['start'] + a['n']) <= 400)
            gain_ck.append(r['q'] * (B(max(r['steps'] - saved, 30)) - B(r['steps'])))
print('successful episodes analysed:', len(first))
print('first plan start step: mean %.0f median %.0f' % (st.mean(first), st.median(first)))
print('re-perception gap after a CHECKPOINT plan: n=%d mean %.0f median %.0f' % (len(gap_ck), st.mean(gap_ck), st.median(gap_ck)) if gap_ck else 'no checkpoint gaps')
print('re-perception gap after other plans: n=%d mean %.0f median %.0f' % (len(gap_other), st.mean(gap_other), st.median(gap_other)) if gap_other else 'no other gaps')
print('checkpoints per successful episode:', dict(sorted(cknum.items())))
if gain_ck:
    print('if a checkpoint re-look cost 30 steps: +%.1f pts per affected episode (n=%d of %d successes)' % (st.mean(gain_ck), len(gain_ck), len(first)))
