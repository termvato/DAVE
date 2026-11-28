"""Print agent log lines of failing reps: python dev/c2_logs.py data/eval_X.json task [n_lines] [grep]"""
import json, sys
rs = json.load(open(sys.argv[1])); t = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 25
g = sys.argv[4] if len(sys.argv) > 4 else ""
for r in rs:
    if r["task"] != t or r["success"]:
        continue
    print(f"=== seed {r['seed']} score {r['score']} steps {r['steps']} act {r['act_s']} stop {r.get('stop')} goals {r.get('goals')}")
    for l in [l for l in r.get("log", []) if g in l][-n:]:
        print("  ", l[:220])
