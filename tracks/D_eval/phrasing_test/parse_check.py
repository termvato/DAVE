"""Free check, no simulator: does a build's instruction parser read an off-pool wording the same way it reads the
task's own first wording?

  python3 tracks/D_eval/phrasing_test/parse_check.py [--tag sub-05]

Compares the parser's output per wording (part kind, size or position word, destination, which hole, what it goes
on; "both/each" only when no size word picks one part; order only for ordered tasks) against the task's own wordings:
a wording passes when it parses like any of them. A mismatch means the plan built from the text would differ; the
goal pictures may still rescue the episode, which only the simulator run shows.
"""
import argparse
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine" / "assets" / "tasks"
KEYS = ("kind", "mod", "dest", "hole_mod", "on_kind", "on_mod")
ORDERED = {f.stem for f in (HERE.parent / "packs_dev").glob("*.json") if json.loads(f.read_text()).get("ordered")}


def own_pools() -> dict:
    pools = {}
    for f in sorted((HERE.parent / "packs_dev").glob("*.json")):
        d = json.loads(f.read_text())
        pools[d["task_id"]] = d.get("instructions") or [d["instruction"]]
    d = json.loads((PACK / "bolt_to_tray.json").read_text())
    for i, v in enumerate(d["variants"]):
        pools[f"bolt_to_tray#{i}"] = v["instructions"]
    pools["bolt_and_nut_to_fixture"] = json.loads((PACK / "bolt_and_nut_to_fixture.json").read_text())["instructions"]
    return {k: [p if isinstance(p, str) else p["text"] for p in v] for k, v in pools.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sub-05")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp())
    arc = subprocess.run(["git", "-C", str(ROOT), "archive", a.tag, "rcpolicy"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=arc, check=True)
    # parse() is text only; stub the package and its geometry module so the simulator is not needed
    import types
    pkg = types.ModuleType("rcpolicy")
    pkg.__path__ = [str(tmp / "rcpolicy")]
    sys.modules["rcpolicy"] = pkg
    sys.modules["rcpolicy.geometry"] = types.ModuleType("rcpolicy.geometry")
    parse = importlib.import_module("rcpolicy.task_parse").parse

    def sig(text, task):
        ms = [tuple(m.get(k) for k in KEYS) + ((m.get("count", 1),) if m.get("mod") is None else ())
              for m in parse(text)]
        return ms + ["ordered" if any(m.get("ordered") for m in parse(text)) else "free"] if task in ORDERED \
            else sorted(ms, key=str)

    own = own_pools()
    sets = json.loads((HERE / "phrasings.json").read_text())
    report = {"tag": a.tag, "arms": {}}
    for arm, pools in sets.items():
        bad = []
        n = 0
        for task, pool in pools.items():
            refs = [sig(t, task) for t in own[task]]
            for text in pool:
                n += 1
                if sig(text, task) not in refs:
                    bad.append({"task": task, "text": text, "got": sig(text, task), "want": refs[0]})
        report["arms"][arm] = {"wordings": n, "parsed_like_reference": n - len(bad), "mismatches": bad}
        print(f"{arm:5s}: {n - len(bad)}/{n} wordings parsed like one of the task's own wordings")
        for b in bad:
            print(f"    {b['task']:24s} {b['text']}\n{'':32s}got {b['got']}\n{'':32s}want {b['want']}")
    (HERE / f"parse_check_{a.tag}.json").write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
