"""Where do the points go? Reads Track D result JSONs (per-episode success, steps, quality, logs)."""
import json, math, re, sys, collections, statistics as st

def lines(log):
    if isinstance(log, list):
        return [str(x) for x in log]
    # the log is a repr of a list of strings
    out = re.findall(r"""(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)")(?:, |\]$)""", log)
    return [a or b for a, b in out]

def B(t): return 10 * math.log2(1200 / max(t, 1))

def analyse(path, verbose=True):
    d = json.load(open(path))
    rows = []
    for r in d['raw']:
        if r.get('safety'): continue
        for e in r['episodes']:
            L = lines(e.get('log') or '')
            plan_steps = [int(m.group(1)) for l in L for m in [re.search(r'\[policy\] step (\d+) act', l)] if m]
            first_plan = None
            # first twin plan line index -> the next '[policy] step N' line gives the step at which planning ran
            for i, l in enumerate(L):
                if 'twin plan' in l:
                    for l2 in L[i:]:
                        m = re.search(r'\[policy\] step (\d+) act', l2)
                        if m: first_plan = int(m.group(1)); break
                    break
            n_survey = sum(1 for l in L if l.startswith('[perc] parts '))
            n_refine = sum(1 for l in L if re.match(r'\[perc\] refine \S+: \[', l))
            n_plans = sum(1 for l in L if 'twin plan' in l)
            n_div = sum(1 for l in L if 'diverged at plan step' in l)
            n_noplan = sum(1 for l in L if 'no twin plan succeeds' in l)
            n_ckpt = sum(1 for l in L if 'twin checkpoint' in l)
            rows.append(dict(task=r['task'], seed=e['seed'], ok=e['success'], score=e['score'], steps=e['steps'],
                             q=e['quality'], qlim=e['quality_limit'], end=e['end_reason'], first_plan=first_plan,
                             n_survey=n_survey, n_refine=n_refine, n_plans=n_plans, n_div=n_div, n_noplan=n_noplan,
                             n_ckpt=n_ckpt, act_s=e['act']['total_s'], log=L))
    return d['report'], rows

if __name__ == '__main__':
    for path in sys.argv[1:]:
        rep, rows = analyse(path)
        print('=' * 110)
        print(path.split('/')[-1], 'proxy', rep['variants'].get('normal', {}).get('proxy'))
        by = collections.defaultdict(list)
        for r in rows: by[r['task']].append(r)
        print(f"{'task':28s} {'ok':>5s} {'pts':>6s} {'steps':>6s} {'Q':>5s} {'1stplan':>7s} {'surv':>4s} {'refn':>4s} {'plans':>5s} {'div':>3s} {'nopl':>4s} {'ckpt':>4s}  Q-limits")
        tot_loss_fail = tot_loss_q = tot_loss_t = 0.0
        n = 0
        for t, rs in by.items():
            ok = [r for r in rs if r['ok']]
            pts = st.mean(r['score'] for r in rs)
            steps = st.mean(r['steps'] for r in ok) if ok else float('nan')
            q = st.mean(r['q'] for r in ok) if ok else float('nan')
            fp = [r['first_plan'] for r in rs if r['first_plan'] is not None]
            lim = collections.Counter(r['qlim'] for r in ok if r['q'] < 0.999)
            print(f"{t:28s} {len(ok)}/{len(rs):<3d} {pts:6.1f} {steps:6.0f} {q:5.2f} {st.mean(fp) if fp else float('nan'):7.0f} "
                  f"{st.mean(r['n_survey'] for r in rs):4.1f} {st.mean(r['n_refine'] for r in rs):4.1f} {st.mean(r['n_plans'] for r in rs):5.1f} "
                  f"{st.mean(r['n_div'] for r in rs):3.1f} {st.mean(r['n_noplan'] for r in rs):4.1f} {st.mean(r['n_ckpt'] for r in rs):4.1f}  {dict(lim)}")
            for r in rs:
                n += 1
                if r['ok']:
                    full = 70 + 5 + B(r['steps'])
                    tot_loss_q += full - r['score']
                else:
                    ref = st.mean(x['score'] for x in ok) if ok else 85.0
                    tot_loss_fail += ref - r['score']
        allok = [r for r in rows if r['ok']]
        print(f"episodes {n}, success {len(allok)}/{n} = {len(allok)/n:.0%}; mean score {st.mean(r['score'] for r in rows):.1f}")
        print(f"mean loss per episode: failures {tot_loss_fail/n:.1f} pts, precision (Q<1) {tot_loss_q/n:.1f} pts")
        if allok:
            print(f"successes: mean steps {st.mean(r['steps'] for r in allok):.0f}, median {st.median(r['steps'] for r in allok):.0f}; mean Q {st.mean(r['q'] for r in allok):.2f}; "
                  f"Q<0.9 in {sum(r['q'] < 0.9 for r in allok)}/{len(allok)}, Q<0.5 in {sum(r['q'] < 0.5 for r in allok)}/{len(allok)}")
            fp = [r['first_plan'] for r in allok if r['first_plan']]
            print(f"successes: first plan starts at step mean {st.mean(fp):.0f} median {st.median(fp):.0f} (n={len(fp)}) = perception before touching anything")
            # counterfactual: remove first-plan overhead
            gain = [r['q'] * (B(max(r['steps'] - (r['first_plan'] or 0), 30)) - B(r['steps'])) for r in allok]
            print(f"counterfactual: zero pre-plan perception steps -> +{st.mean(gain):.1f} pts per successful episode")
