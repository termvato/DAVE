"""Log the size of the photoreal folder's own text (tracked files, lock files and data excluded) in characters.
Keeping this number contained is a north star: append a line per check to measured/size_log.jsonl.

    python3 photoreal/size_log.py "note"
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = {".py", ".js", ".mjs", ".html", ".md", ".toml"}
SKIP = ("uv.lock", "package-lock.json")

files = subprocess.run(["git", "ls-files", "."], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
by: dict[str, int] = {}
count = 0
for f in filter(None, files):
    p = ROOT / f
    if p.suffix not in CODE or p.name in SKIP or not p.is_file():
        continue
    n = len(p.read_text(errors="replace"))
    top = f.split("/")[0] if "/" in f else "(top level)"
    key = "web/src" if f.startswith("web/src/") else top
    by[key] = by.get(key, 0) + n
    count += 1
total = sum(by.values())
line = {"time": time.strftime("%Y-%m-%d %H:%M"), "note": sys.argv[1] if len(sys.argv) > 1 else "", "characters": total,
        "files": count, "by_area": dict(sorted(by.items(), key=lambda kv: -kv[1]))}
with (ROOT / "measured" / "size_log.jsonl").open("a") as fh:
    fh.write(json.dumps(line) + "\n")
print(json.dumps(line, indent=1))
