"""What-if: runtime patches of module tables only (no file is edited). Counts probes fixed / broken, and whether
any of the 25 public pool lines or the 145 wordings found in the team's run logs parse differently."""
import json, re, sys
import harness as H
import rcpolicy.normalise as N
from run_cases import true_filled, verdict  # noqa (runs the first batch once on import)
import cases, cases2, cases3
tp = H.tp
ALL = [(c, cases.SC) for c in cases.CASES] + [(c, cases2.SC) for c in cases2.CASES] + [(c, cases3.SC) for c in cases3.CASES]

def logged():
    seen = {}
    for fn in ["sub-10_hard_r8_181159.json", "sub-10_dev_r8_181122.json", "sub-09_dev_r8_phr-hard_165729.json",
               "sub-09_dev_r8_phr-mild_165109.json", "sub-09_dev_r8_phr-base_164557.json"]:
        d = json.load(open("/home/danb/git/DAVE-review/tracks/D_eval/results/" + fn))
        for t in d["raw"]:
            for e in t.get("episodes", []):
                for l in (e.get("log") or [])[:3]:
                    m = re.match(r"\[perc\] instruction: (['\"])(.*)\1 -> (\[.*\])$", l)
                    if m:
                        seen[m.group(2)] = 1
    return sorted(seen)

LOGGED = logged()

def sig(text):
    return str([(m["kind"], m["mod"], m["dest"], m.get("count", 1), m.get("hole_mod"), bool(m.get("ordered")),
                 bool(m.get("standing")), str(m.get("exclude"))) for m in tp.parse(text)])

def snapshot():
    N._DEFAULT = None  # the normaliser caches per instruction
    out = {}
    for (text, key, exp, go), SC in ALL:
        parts = H.scene(SC[key])
        out[(text, key)] = (verdict(H.run(text, parts, None), exp, go), verdict(H.run(text, parts, true_filled(exp, parts)), exp, go))
    return out, {t: sig(t) for t in LOGGED}

base, base_log = snapshot()

def report(name):
    new, new_log = snapshot()
    fixed0 = [k for k in base if base[k][0] != "ok" and new[k][0] == "ok"]
    broke0 = [k for k in base if base[k][0] == "ok" and new[k][0] != "ok"]
    fixed1 = [k for k in base if base[k][1] != "ok" and new[k][1] == "ok"]
    broke1 = [k for k in base if base[k][1] == "ok" and new[k][1] != "ok"]
    changed = [t for t in LOGGED if base_log[t] != new_log[t]]
    print(f"== {name}: text-only fixed {len(fixed0)} broke {len(broke0)}; with goal view fixed {len(fixed1)} broke {len(broke1)}; "
          f"logged team/public wordings whose parse changes: {len(changed)} of {len(LOGGED)}")
    for k in fixed1: print("     fixed:", k[0])
    for k in broke0 + broke1: print("     BROKE:", k[0], base[k], "->", new[k])
    for t in changed: print("     changed logged wording:", t, "\n          ", base_log[t], "\n        ->", new_log[t])

print(len(ALL), "probes;", len(LOGGED), "logged wordings; baseline wrong:", sum(v[0] != "ok" for v in base.values()), "/", sum(v[1] != "ok" for v in base.values()))
keep = (N._HOLE, list(tp._EXCL), N._ORDER)
# 1. 'fixture' is not a hole word
N._HOLE = tuple(w for w in N._HOLE if w != "fixture")
report("drop 'fixture' from normalise._HOLE")
N._HOLE = keep[0]
# 2. 'leave/keep X in|on <seat>' is a placement
SEATW = r"(?:tray|bin|container|box|dish|hole|bore|pocket|hexagon|recess|socket|slot|seat|bolt|screw)"
tp._EXCL[1] = (r"\b(?:leave|keep|ignore|skip)\s+" + tp._NP +
               r"(?!\s+(?:\w+\s+){0,4}?(?:in|into|inside|on|onto|over|around)\s+(?:the|its|a|an|their|that)\s+(?:\w+\s+){0,3}?" + SEATW + r"\b)")
report("'leave X in/on <seat>' is not an exclusion")
tp._EXCL[:] = keep[1]
# 3. more order cue words
N._ORDER = keep[2] + ("prior", "beforehand", "until", "subsequently", "following", "order", "when", "already", "start",
                      "finish", "begin", "end", "lastly", "afterward", "later")
report("more order cue words in normalise._ORDER")
N._ORDER = keep[2]
