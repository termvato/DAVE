import json, re, sys, collections
for f in sys.argv[1:]:
    r = json.load(open(f))
    for j in r['raw']:
        print('##', j['task'], j.get('gpu'), 'safety' if j.get('safety') else 'normal')
        fired = collections.Counter(); rej = collections.Counter(); forces = []; notry = 0
        for e in j['episodes']:
            L = e['log']
            fl = [re.search(r'retime level (\d): (\d+) -> (\d+).*force (\d+) N', l) for l in L]; fl = [m for m in fl if m]
            dl = [l for l in L if 'retime dbg' in l]
            tried = any('no faster plan held' in l for l in L) or fl
            for m in fl: fired[m[1]] += 1
            if not fl:
                if not tried: notry += 1
                for l in dl:
                    m = re.search(r'level (\d): (?:\d+ -> \d+: )?(reject \w+|stop)', l)
                    rej[(m[1], m[2])] += 1
                    fm = re.search(r'reject force (\d+) N', l)
                    if fm: forces.append(int(fm[1]))
            print(f"  {e['seed']:>10} {e['profile']:6} succ {e['success']} steps {e['steps']} score {e['score']:.1f} | fired {[(m[1], m[2], m[3], m[4]) for m in fl]} | " + ' ; '.join(l.split('retime dbg ')[1][:110] for l in dl))
        print('  fired by level', dict(fired), '| not-fired rejections', dict(rej), '| force values', forces, '| retimer not attempted', notry)
