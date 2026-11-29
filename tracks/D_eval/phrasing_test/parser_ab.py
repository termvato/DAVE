"""Before / after check of the parser patch 12 (RCP_STANDWORDS, RCP_WASHERON, RCP_ORDERWORDS) on every wording we can find:
task files of the repo, the phrasing test, instructions logged in evaluator results, botanical's blind paraphrases
and two hand-written lists. Prints what changes with the flags on, and that nothing changes with them off.
Run from the repo root, plain python, no simulator needed:
  python3 tracks/D_eval/phrasing_test/parser_ab.py BASE FIX [BOTANICAL_PARAPHRASES_JSON]
BASE and FIX are folders that contain rcpolicy/ (unpatched and patched)."""
import sys, json, os, re, glob, subprocess
from unittest import mock
sys.modules["mujoco"] = mock.MagicMock()
import tempfile
P = tempfile.mkdtemp()
HERE = os.path.dirname(os.path.abspath(__file__))
BASE, FIX = sys.argv[1], sys.argv[2]
BOT = sys.argv[3] if len(sys.argv) > 3 else ""
def load(parent, flags):
    code = f"""
import sys, json, os
from unittest import mock
sys.modules['mujoco'] = mock.MagicMock()
sys.path.insert(0, {parent!r})
for k, v in {flags!r}.items(): os.environ[k] = v
from rcpolicy import task_parse as tp
out = {{}}
for s in json.load(open({P + '/wordings.json'!r})):
    try:
        ms = tp.parse(s)
        out[s] = [[m.get('kind'), m.get('dest'), bool(m.get('standing')), m.get('mod'), m.get('count', 1), m.get('on_kind'), bool(m.get('ordered'))] for m in ms]
    except Exception as e:
        out[s] = ['ERROR', repr(e)[:80]]
json.dump(out, open({P + '/parse_out.json'!r}, 'w'))
"""
    subprocess.run([sys.executable, "-c", code], check=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    return json.load(open(P + "/parse_out.json"))
W = set()
src = {}
def add(s, where):
    if isinstance(s, dict): s = s.get("text")
    if isinstance(s, str) and len(s) > 8:
        W.add(s); src.setdefault(s, where)
for f in glob.glob("tracks/**/*.json", recursive=True) + glob.glob("reality-check-contestant-pack/**/tasks/*.json", recursive=True):
    if "/results/" in f or "expert_phases" in f: continue
    try: d = json.load(open(f))
    except Exception: continue
    if isinstance(d, dict):
        for k in ("instruction",):
            if k in d: add(d[k], f)
        for s in d.get("instructions") or []: add(s, f)
        if "phrasings" in f:
            for arm, tasks in d.items():
                if isinstance(tasks, dict):
                    for t, pool in tasks.items():
                        for s in (pool if isinstance(pool, list) else []): add(s, f)
n_task = len(W)
for f in glob.glob("tracks/D_eval/results/*.json"):
    try: txt = open(f).read()
    except Exception: continue
    for m in re.finditer(r"\[perc\] instruction: '((?:[^'\\]|\\.)*?)' ->", txt): add(m.group(1).replace("\\'", "'"), "logged")
    for m in re.finditer(r'\[perc\] instruction: \\"(.*?)\\" ->', txt): add(m.group(1), "logged")
n_logged = len(W) - n_task
bot = json.load(open(BOT)) if BOT else {"scenes": []}
botset = set()
for s in bot["scenes"]:
    for ins in s["instructions"]: botset.add(ins)
mine = json.load(open(HERE + "/words_blind.json"))
allw = sorted(W | botset | set(mine["stand"]) | set(mine["washer"]))
json.dump(allw, open(P + "/wordings.json", "w"))
base = load(BASE, {})
off = load(FIX, {})
on = load(FIX, {"RCP_STANDWORDS": "1", "RCP_WASHERON": "1", "RCP_ORDERWORDS": "1"})
print(f"wordings: {n_task} from task files and the phrasing test, {n_logged} more logged in evaluator results, {len(botset)} botanical, {len(mine['stand'])} + {len(mine['washer'])} hand-written; {len(allw)} distinct")
print("flags OFF, patched against unpatched: differing wordings =", sum(base[s] != off[s] for s in allw))
ours = sorted(W)
ch = [s for s in ours if base[s] != on[s]]
print(f"flags ON, our own {len(ours)} wordings (task files + logged): changed = {len(ch)}")
for s in ch: print("   CHANGED", repr(s), "|", src.get(s), "\n      before", base[s], "\n      after ", on[s])
chb = [s for s in sorted(botset) if base[s] != on[s]]
print(f"flags ON, botanical's {len(botset)}: changed = {len(chb)}")
for s in chb: print("   ", repr(s), "\n      before", [x[:3] for x in base[s]], "-> after", [x[:3] for x in on[s]])
def ok_stand(r): return any(x[0] == "bolt" and x[1] == "tray" and x[2] for x in r if x != "ERROR")
def ok_wash(r): return len(r) == 1 and r[0][0] == "washer" and r[0][1] == "on"
print(f"hand-written standing-in-tray: before {sum(ok_stand(base[s]) for s in mine['stand'])}/{len(mine['stand'])}, after {sum(ok_stand(on[s]) for s in mine['stand'])}/{len(mine['stand'])}")
for s in mine["stand"]:
    if not ok_stand(on[s]): print("   still missed:", repr(s), on[s])
print(f"hand-written washer-onto-bolt: before {sum(ok_wash(base[s]) for s in mine['washer'])}/{len(mine['washer'])}, after {sum(ok_wash(on[s]) for s in mine['washer'])}/{len(mine['washer'])}")
for s in mine["washer"]:
    if not ok_wash(on[s]): print("   still missed:", repr(s), on[s])
