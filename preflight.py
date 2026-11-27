"""Pre-flight check before spending a cloud training run (Reality Check hackathon, 27 Nov 2026).

Usage (LeRobot env):
  python preflight.py --dataset lerobot/libero --pretrained lerobot/pi05_libero_base \
      --norm MEAN_STD --n-action-steps 10 [--train-steps 100 -- <extra lerobot-train args>]

Checks, each PASS / WARN / FAIL:
  1. stats: meta/stats.json has what the normalisation mode needs (q01/q99 for QUANTILES, mean/std for MEAN_STD),
     all finite, no zero-spread dims (would divide by ~0), q01 < q99.
  2. features: dataset camera / state / action keys and shapes against the pretrained checkpoint's input features
     (a camera name mismatch needs --rename_map; fewer cameras need --policy.empty_cameras).
  3. checkpoint settings that --policy.pretrained_path does NOT carry over: n_action_steps, empty_cameras,
     normalization_mapping (LeRobot loads weights only; see docs/source/pi05.mdx "Loading a checkpoint").
  4. optional: run lerobot-train for --train-steps steps (log every 10) and check the loss falls
     (mean of the last 3 logged values at least 15 % below the first 3).
Sources: LeRobot docs pi05.mdx (quantile stats, n_action_steps fallback to 50), openpi README (divergence usually
traces to bad q01/q99/std), NVIDIA GR00T playbook (100-step validation before the long run).
"""
import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

RESULTS = []


def report(level, check, msg):
    RESULTS.append((level, check, msg))
    print(f"[{level:4}] {check}: {msg}", flush=True)


def check_stats(meta, norm):
    stats = meta.stats or {}
    need = {"QUANTILES": ["q01", "q99"], "MEAN_STD": ["mean", "std"], "MIN_MAX": ["min", "max"]}[norm]
    for key in ("observation.state", "action"):
        s = stats.get(key)
        if s is None:
            report("FAIL", "stats", f"{key}: no stats in meta/stats.json")
            continue
        missing = [k for k in need if k not in s]
        if missing:
            fix = ("recompute: lerobot-edit-dataset --operation.type recompute_stats, or use MEAN_STD"
                   if norm == "QUANTILES" else "recompute stats")
            report("FAIL", "stats", f"{key}: missing {missing} for {norm} ({fix})")
            continue
        vals = {k: [float(x) for x in _flat(s[k])] for k in need}
        if any(not math.isfinite(v) for vs in vals.values() for v in vs):
            report("FAIL", "stats", f"{key}: non-finite values in {need}")
            continue
        lo, hi = (vals["q01"], vals["q99"]) if norm == "QUANTILES" else (
            (vals["min"], vals["max"]) if norm == "MIN_MAX" else (None, None))
        if norm == "MEAN_STD":
            flat = [i for i, v in enumerate(vals["std"]) if v < 1e-6]
        else:
            flat = [i for i, (a, b) in enumerate(zip(lo, hi)) if b - a < 1e-6]
            bad = [i for i, (a, b) in enumerate(zip(lo, hi)) if b < a]
            if bad:
                report("FAIL", "stats", f"{key}: lower > upper on dims {bad}")
        if flat:
            report("WARN", "stats", f"{key}: zero spread on dims {flat} (constant joint or padding; normalised "
                                    f"values blow up if it ever moves)")
        else:
            report("PASS", "stats", f"{key}: {need} present, finite, {len(vals[need[0]])} dims")
        check_all_spreads(key, s)


def check_all_spreads(key, s):
    """Mode-independent sanity on every spread the stats carry (added 27 Nov rehearsal): std ~ 0, q99 - q01 ~ 0,
    and quantiles collapsed relative to min..max (seen on a public UR12e set: q01 == q99 on a dim spanning 480
    units, from a stats aggregation glitch). Any of these makes QUANTILES or MEAN_STD blow up or saturate."""
    get = {k: [float(x) for x in _flat(s[k])] for k in ("std", "q01", "q99", "min", "max") if k in s}
    if "std" in get:
        z = [i for i, v in enumerate(get["std"]) if v < 1e-6]
        if z:
            report("WARN", "stats", f"{key}: std ~ 0 on dims {z} (dims never move: drop them or expect MEAN_STD "
                                    f"to give 0 always; a later nonzero value is amplified by 1e8)")
    if "q01" in get and "q99" in get:
        q = [i for i, (a, b) in enumerate(zip(get["q01"], get["q99"])) if b - a < 1e-6]
        if q:
            report("WARN", "stats", f"{key}: q99 - q01 ~ 0 on dims {q} (QUANTILES normalisation divides by ~0)")
        if "min" in get and "max" in get:
            c = [i for i, (a, b, lo, hi) in enumerate(zip(get["q01"], get["q99"], get["min"], get["max"]))
                 if hi - lo > 1e-6 and (b - a) < 0.01 * (hi - lo)]
            if c:
                detail = ", ".join(f"d{i}: q01..q99 {get['q01'][i]:.3g}..{get['q99'][i]:.3g} vs min..max "
                                   f"{get['min'][i]:.3g}..{get['max'][i]:.3g}" for i in c[:4])
                report("WARN", "stats", f"{key}: quantiles collapsed vs range on dims {c} ({detail}); recompute "
                                        f"stats (lerobot-edit-dataset --operation.type recompute_stats) or use MEAN_STD")


def _flat(x):
    if hasattr(x, "tolist"):  # numpy array or tensor
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    else:
        yield x


def load_pretrained_config(path):
    p = Path(path)
    if p.is_dir():
        f = p / "config.json"
    else:
        from huggingface_hub import hf_hub_download
        f = Path(hf_hub_download(path, "config.json"))
    return json.loads(f.read_text())


def check_features(meta, cfg, args):
    feats = meta.features
    cams = sorted(k for k, v in feats.items() if v.get("dtype") in ("image", "video"))
    report("INFO", "features", f"dataset fps {meta.fps}, {meta.total_episodes} episodes, {meta.total_frames} frames; "
                               f"cameras {cams}; state {feats.get('observation.state', {}).get('shape')}; "
                               f"action {feats.get('action', {}).get('shape')}")
    want = cfg.get("input_features", {})
    want_cams = sorted(k for k, v in want.items() if v.get("type") == "VISUAL")
    if want_cams:
        extra = [c for c in want_cams if c not in cams]
        if extra:
            n_empty = cfg.get("empty_cameras", 0)
            report("WARN", "features", f"checkpoint expects cameras {want_cams}; not in dataset: {extra}. Map real "
                                       f"cameras with --rename_map, pad the rest with --policy.empty_cameras "
                                       f"(checkpoint had {n_empty}); or train via training_patches.py, which "
                                       f"rebuilds input features from the dataset (fine when training, not when "
                                       f"evaluating a finished checkpoint)")
        else:
            report("PASS", "features", f"all checkpoint cameras present: {want_cams}")
    a_shape = (cfg.get("output_features", {}).get("action") or {}).get("shape")
    d_shape = feats.get("action", {}).get("shape")
    if a_shape and d_shape and list(a_shape) != list(d_shape):
        report("INFO", "features", f"action dims: checkpoint {a_shape}, dataset {d_shape} (pi0.5 pads to "
                                   f"max_action_dim; fine if smaller)")


def check_settings(cfg, args):
    ck = cfg.get("n_action_steps")
    if args.n_action_steps is None:
        report("WARN", "settings", f"--n-action-steps not given; checkpoint has {ck}; without "
                                   f"--policy.n_action_steps the run falls back to the policy default (50 for pi0.5)")
    elif ck is not None and ck != args.n_action_steps:
        report("WARN", "settings", f"n_action_steps: you pass {args.n_action_steps}, checkpoint has {ck}")
    else:
        report("PASS", "settings", f"n_action_steps {args.n_action_steps} (checkpoint {ck})")
    nm = cfg.get("normalization_mapping", {})
    ck_norm = {k: (v if isinstance(v, str) else str(v)) for k, v in nm.items()}
    if ck_norm.get("ACTION") and ck_norm["ACTION"] != args.norm:
        report("WARN", "settings", f"normalisation: checkpoint ACTION {ck_norm['ACTION']}, you plan {args.norm}; "
                                   f"pass --policy.normalization_mapping explicitly")
    else:
        report("PASS", "settings", f"normalisation {args.norm} (checkpoint {ck_norm or 'n/a'})")


def run_short_train(args, extra, cfg=None):
    import time
    out = Path(args.out) / f"preflight_train_{time.strftime('%H%M%S')}"  # lerobot-train refuses an existing dir
    cmd = ["lerobot-train", f"--dataset.repo_id={args.dataset}", f"--steps={args.train_steps}", "--log_freq=10",
           f"--save_freq={args.train_steps}", f"--output_dir={out}", "--job_name=preflight",
           "--policy.push_to_hub=false", "--wandb.enable=false"]
    if args.dataset_root:
        cmd.append(f"--dataset.root={args.dataset_root}")
    if args.pretrained:
        cmd.append(f"--policy.pretrained_path={args.pretrained}")
    ptype = args.policy_type or (cfg or {}).get("type")  # lerobot-train needs the type even with a checkpoint
    if ptype:
        cmd.append(f"--policy.type={ptype}")
    cmd += extra
    report("INFO", "train", " ".join(cmd))
    losses, tail = [], []
    Path(args.out).mkdir(parents=True, exist_ok=True)
    log = open(str(out) + ".log", "w")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log.write(line)
        tail = (tail + [line.rstrip()])[-25:]
        m = re.search(r"step:(\S+) .* loss:([0-9.eE+-]+|nan|inf)", line)
        if m:
            losses.append(float(m.group(2)))
            print(f"    step {m.group(1)} loss {m.group(2)}", flush=True)
    proc.wait()
    log.close()
    if proc.returncode != 0:
        print("\n".join("    | " + t for t in tail))
        report("FAIL", "train", f"lerobot-train exited {proc.returncode} (full log {log.name})")
        return
    if len(losses) < 6:
        report("FAIL", "train", f"only {len(losses)} loss lines parsed")
        return
    if any(not math.isfinite(x) for x in losses):
        report("FAIL", "train", "loss went nan/inf")
        return
    a, b = sum(losses[:3]) / 3, sum(losses[-3:]) / 3
    drop = 1 - b / a if a > 0 else 0
    report("PASS" if drop >= 0.15 else "WARN", "train", f"loss {a:.3f} -> {b:.3f} ({100 * drop:.0f} % drop over "
                                                        f"{args.train_steps} steps; bar 15 %)")


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dataset-root")
    ap.add_argument("--pretrained", help="hub id or local checkpoint dir (pretrained_model)")
    ap.add_argument("--policy-type", help="policy type; read from the checkpoint config when --pretrained is given")
    ap.add_argument("--norm", default="QUANTILES", choices=["QUANTILES", "MEAN_STD", "MIN_MAX"])
    ap.add_argument("--n-action-steps", type=int)
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args(argv)

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(args.dataset, root=args.dataset_root)
    check_stats(meta, args.norm)
    cfg = None
    if args.pretrained:
        cfg = load_pretrained_config(args.pretrained)
        check_features(meta, cfg, args)
        check_settings(cfg, args)
    if args.train_steps:
        run_short_train(args, extra, cfg)
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    warns = [r for r in RESULTS if r[0] == "WARN"]
    print(f"\nPRE-FLIGHT: {'FAIL' if fails else 'PASS'} ({len(fails)} fail, {len(warns)} warn)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
