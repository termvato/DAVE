"""Patch 15 check: with RCP_WORDFIX=1, the parser with patch 12 (BASE) against the parser with 12 + 15 (FIX) on
every wording we can find. Only the on_mod field of washer-onto-bolt mentions may differ.
  python3 tracks/D_eval/phrasing_test/onmod_ab.py BASE FIX [BOTANICAL_PARAPHRASES_JSON]"""
import glob, json, os, re, subprocess, sys, tempfile
BASE, FIX = sys.argv[1], sys.argv[2]
BOT = sys.argv[3] if len(sys.argv) > 3 else ""
HERE = os.path.dirname(os.path.abspath(__file__))
T = tempfile.mkdtemp()
W = set()
for f in glob.glob("tracks/**/*.json", recursive=True) + glob.glob("reality-check-contestant-pack/**/tasks/*.json", recursive=True):
    if "expert_" in f:
        continue
    try:
        txt = open(f).read()
    except Exception:
        continue
    if "/results/" in f:
        for m in re.finditer(r"\[perc\] instruction: '((?:[^'\\]|\\.)*?)' ->", txt):
            W.add(m.group(1).replace("\\'", "'"))
        continue
    try:
        d = json.loads(txt)
    except Exception:
        continue
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("instruction", "text") and isinstance(v, str): W.add(v)
                else: walk(v)
        elif isinstance(x, list):
            for v in x:
                if isinstance(v, str) and len(v) > 12 and " " in v: W.add(v)
                else: walk(v)
    walk(d)
if BOT:
    for s in json.load(open(BOT))["scenes"]:
        W.update(s["instructions"])
m = json.load(open(HERE + "/words_blind.json"))
W.update(m["stand"]); W.update(m["washer"]); W.update(m.get("which_bolt", []))
allw = sorted(w for w in W if len(w) > 8)
json.dump(allw, open(T + "/w.json", "w"))
def run(parent):
    code = f"""
import sys, json, os
from unittest import mock
sys.modules['mujoco'] = mock.MagicMock()
sys.path.insert(0, {parent!r}); os.environ['RCP_WORDFIX'] = '1'
from rcpolicy import task_parse as tp
out = {{}}
for s in json.load(open({T + '/w.json'!r})):
    try: out[s] = [{{k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in m.items()}} for m in tp.parse(s)]
    except Exception as e: out[s] = ['ERROR ' + repr(e)[:60]]
json.dump(out, open({T + '/o.json'!r}, 'w'))
"""
    subprocess.run([sys.executable, "-c", code], check=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    return json.load(open(T + "/o.json"))
a, b = run(BASE), run(FIX)
strip = lambda ms: [{k: v for k, v in m.items() if k != "on_mod"} if isinstance(m, dict) else m for m in ms]
other = [s for s in allw if strip(a[s]) != strip(b[s])]
onmod = [s for s in allw if strip(a[s]) == strip(b[s]) and a[s] != b[s]]
print(f"{len(allw)} wordings, flag on in both: anything other than on_mod differs in {len(other)}; on_mod differs in {len(onmod)}")
for s in other: print("  OTHER", repr(s))
for s in onmod:
    print("  on_mod", [m.get("on_mod") for m in a[s] if isinstance(m, dict)], "->", [m.get("on_mod") for m in b[s] if isinstance(m, dict)], repr(s)[:110])
