"""Score every saved checkpoint in simulation and pick by success, not by loss (Reality Check hackathon).

Usage (LeRobot env):
  python score_checkpoints.py --run outputs/pi05_run --episodes 50 -- --env.type=<sim> [--env.task=...] \
      [--policy.n_action_steps=10 ...]

For each <run>/checkpoints/<step>/pretrained_model it runs lerobot-eval once (seed fixed, same episodes for every
checkpoint), reads eval_info.json ("overall": pc_success, n_success, n_episodes) and prints a table with Wilson 95 %
intervals. Best = highest success; checkpoints whose interval overlaps the best are marked "tie": prefer the earlier
one only if the later costs real-arm time to test. Why 50+ episodes: the SO-101 pi0.5 study (arXiv 2610.37170) saw
about 2 in 10 retest noise, so 10-episode evals cannot rank checkpoints.
Results go to <run>/scores.json; already-scored checkpoints are skipped (rerun with --force).
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training output_dir (holds checkpoints/)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--only", nargs="*", help="checkpoint step names to score (default all)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    run = Path(a.run)
    out = run / "scores.json"
    scores = json.loads(out.read_text()) if out.exists() else {}
    ckpts = sorted(p for p in (run / "checkpoints").iterdir() if (p / "pretrained_model").is_dir() and p.name != "last")
    for c in ckpts:
        if a.only and c.name not in a.only:
            continue
        if c.name in scores and not a.force:
            continue
        eval_dir = run / "eval" / c.name
        cmd = ["lerobot-eval", f"--policy.path={c / 'pretrained_model'}", f"--eval.n_episodes={a.episodes}",
               f"--seed={a.seed}", f"--output_dir={eval_dir}"] + extra
        print("::", " ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        f = eval_dir / "eval_info.json"
        if r.returncode != 0 or not f.exists():
            print(f"!! {c.name}: eval failed (exit {r.returncode})", flush=True)
            continue
        ov = json.loads(f.read_text())["overall"]
        scores[c.name] = {"pc_success": ov["pc_success"], "n_success": int(ov["n_success"]),
                          "n_episodes": int(ov["n_episodes"])}
        out.write_text(json.dumps(scores, indent=1))

    if not scores:
        print("no scores")
        return
    rows = sorted(scores.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])
    best_name, best = max(rows, key=lambda kv: kv[1]["pc_success"])
    blo, _ = wilson(best["n_success"], best["n_episodes"])
    print(f"\n{'checkpoint':>12} {'success':>8} {'95 % interval':>16}")
    for name, s in rows:
        lo, hi = wilson(s["n_success"], s["n_episodes"])
        tag = "BEST" if name == best_name else ("tie" if hi >= blo else "")
        print(f"{name:>12} {s['pc_success']:7.1f}% {f'[{lo:.0f}, {hi:.0f}]':>16}  {s['n_success']}/{s['n_episodes']} {tag}")


if __name__ == "__main__":
    main()
