"""Assemble a submission: policy repo (code only) and weights dir (robot assets + segmenter).

  python dev/package.py --segnet data/segnet_v1.safetensors --out build
  -> build/repo (copy of starter + rcpolicy, manifest pointing at rcpolicy.policy:CodePolicy)
  -> build/weights (assets/, segnet.safetensors)
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PACK = Path("/home/termvato/VatoLabs/rc-trackC/reality-check-contestant-pack/reality-check-practice")
ASSETS = PACK / "engine" / "rc_engine" / "assets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segnet", default=str(HERE / "data/segnet_v1.safetensors"))
    ap.add_argument("--segnet-robust", default=str(HERE / "data/segnet_v3.safetensors"))
    ap.add_argument("--out", default=str(HERE / "build"))
    a = ap.parse_args()
    out = Path(a.out)
    repo, weights = out / "repo", out / "weights"
    for d in (repo, weights):
        if d.exists():
            shutil.rmtree(d)
    shutil.copytree(PACK / "starter", repo, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.rmtree(repo / "policy")
    shutil.copytree(HERE / "rcpolicy", repo / "rcpolicy", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (repo / "manifest.json").write_text(json.dumps(
        {"contract": "v0", "schema_version": 3, "entry_point": "rcpolicy.policy:CodePolicy"}, indent=2) + "\n")
    # twin: vendored engine code (python only) + Track B expert snapshot; engine assets go to the weights
    eng_src = PACK / "engine" / "rc_engine"
    shutil.copytree(eng_src, repo / "rcpolicy" / "vendor_engine" / "rc_engine",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "assets"))
    bdir = Path("/home/termvato/VatoLabs/reality-check-hack/tracks/B_data")
    (repo / "rcpolicy" / "bexpert").mkdir()
    for f in ("expert_lib.py", "experts.py", "skills.py"):
        shutil.copy(bdir / f, repo / "rcpolicy" / "bexpert" / f)
    shutil.copytree(eng_src / "assets", weights / "engine_assets",
                    ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    (weights / "assets").mkdir(parents=True)
    for sub in ("ur12e", "robotiq_2f140", "wrist_mount"):
        shutil.copytree(ASSETS / sub, weights / "assets" / sub, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    shutil.copy(a.segnet, weights / "segnet.safetensors")
    if a.segnet_robust:
        shutil.copy(a.segnet_robust, weights / "segnet_robust.safetensors")
    n = sum(1 for _ in weights.rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in weights.rglob("*") if p.is_file()) / 1e6
    print(f"repo {repo}\nweights {weights}: {n} files, {size:.1f} MB")


if __name__ == "__main__":
    main()
