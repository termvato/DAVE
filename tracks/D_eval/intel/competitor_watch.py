"""Watch other teams' public Hugging Face repos for the Reality Check hackathon (weights must be public by rule).

Reads public listings only: no login, no downloads of weights. Prints what is new or changed since the last run
and appends a snapshot line to runs/competitors.jsonl.

    cd photoreal && uv run python -I ../tracks/D_eval/intel/competitor_watch.py
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

from huggingface_hub import HfApi

QUERIES = ["reality-check", "reality_check", "realitycheck", "ur12e", "rc-policy", "aiengine", "bolt_to_tray", "2f140"]
SINCE = datetime.datetime(2026, 11, 27, tzinfo=datetime.timezone.utc)
OURS = ("termvato/",)
LOG = Path(__file__).resolve().parents[3] / "runs" / "competitors.jsonl"


def main() -> None:
    api = HfApi()
    now = {}
    for q in QUERIES:
        for m in api.list_models(search=q, sort="lastModified", limit=60, full=True):
            now[m.id] = m
        for d in api.list_datasets(search=q, sort="lastModified", limit=30, full=True):
            now["dataset:" + d.id] = d
    snap = {}
    for key, r in now.items():
        if r.last_modified is None or r.last_modified < SINCE or key.replace("dataset:", "").startswith(OURS):
            continue
        files = sorted(s.rfilename for s in (r.siblings or []))
        snap[key] = {"modified": r.last_modified.isoformat(), "sha": r.sha, "tags": list(r.tags or [])[:12], "files": len(files),
                     "big": [f for f in files if f.endswith((".safetensors", ".pt", ".bin", ".onnx"))][:6]}
    lines = LOG.read_text().splitlines() if LOG.exists() else []
    prev = json.loads(lines[-1])["repos"] if lines else {}
    new = sorted(k for k in snap if k not in prev)
    changed = sorted(k for k in snap if k in prev and snap[k]["sha"] != prev[k]["sha"])
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"{stamp}: {len(snap)} repos by {len({k.replace('dataset:', '').split('/')[0] for k in snap})} accounts; "
          f"{len(new)} new, {len(changed)} changed since the last run")
    for k in new:
        print("NEW    ", k, snap[k]["modified"][5:16], snap[k]["tags"][:5], snap[k]["big"][:2])
    for k in changed:
        print("CHANGED", k, snap[k]["modified"][5:16], f"files {prev[k]['files']} -> {snap[k]['files']}")
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps({"time": stamp, "repos": snap}) + "\n")


if __name__ == "__main__":
    main()
