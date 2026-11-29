"""Exact-match accuracy of the parsers on dataset_{dev,test}.jsonl.

  python eval.py --split dev --trackc --rules                       # no model needed
  python eval.py --split dev --llm ../../data/llm_parse/qwen3-0.6b  # LLM only (no fallback) and LLM + fallback
Exact match: same goals (same order when the gold is ordered, any order otherwise) and the same `ordered` flag
(ignored for one-goal instructions).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import normalise as N  # noqa: E402

TRACKC = Path("/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy")


def load(split):
    return [json.loads(x) for x in (HERE / f"dataset_{split}.jsonl").read_text().splitlines() if x.strip()]


def key(g):
    return tuple(str(g.get(k)) for k in ("part_kind", "size", "selector", "seat", "seat_size"))


def match(pred, gold):
    if not pred or not pred.get("goals"):
        return False
    a, b = [key(g) for g in pred["goals"]], [key(g) for g in gold["goals"]]
    if len(b) > 1 and bool(pred.get("ordered")) != gold["ordered"]:
        return False
    return a == b if gold["ordered"] else sorted(a) == sorted(b)


def trackc_parse(instruction):
    """Track C's rule parser, mapped onto the canonical schema (read-only import of their file)."""
    if str(TRACKC) not in sys.path:
        sys.path.insert(0, str(TRACKC))
    from rcpolicy import task_parse as T

    def size(mod):
        return {"small": "smallest", "large": "largest", "mid": "middle"}.get(mod) if isinstance(mod, str) else (
            f"M{mod}" if isinstance(mod, int) else None)

    goals, ordered = [], False
    for m in T.parse(instruction):
        ordered = ordered or bool(m.get("ordered"))
        mod = m.get("mod")
        sel = None
        if isinstance(mod, str) and mod.split("_")[0] in ("near", "far"):
            sel = ("nearest " if mod.startswith("near") else "farthest ") + mod.split("_", 1)[1]
        elif m.get("count", 1) > 1 and mod is None:
            sel = "all"
        seat = {"tray": "tray", "hole": "hole", "pocket": "pocket", "on": "on_bolt", "through": "hole"}.get(m["dest"])
        ssz = size(m.get("hole_mod")) if seat == "hole" else size(m.get("on_mod")) if seat == "on_bolt" else None
        goals.append({"part_kind": m["kind"], "size": size(mod), "selector": sel, "seat": seat, "seat_size": ssz})
    return N.validate({"goals": goals, "ordered": ordered})


def score(rows, fn, name):
    cats, wrong, lat = {}, [], []
    for r in rows:
        t = time.time()
        try:
            pred = fn(r["instruction"])
        except Exception as e:
            pred = {"error": f"{type(e).__name__}: {e}"}
        lat.append(time.time() - t)
        ok = match(pred, r["gold"])
        c = cats.setdefault(r["cat"], [0, 0])
        c[0] += ok
        c[1] += 1
        if not ok:
            wrong.append({"id": r["id"], "instruction": r["instruction"], "pred": pred, "gold": r["gold"]})
    n = len(rows)
    k = n - len(wrong)
    lat.sort()
    res = {"name": name, "n": n, "correct": k, "acc": round(k / n, 4),
           "by_cat": {c: f"{a}/{b}" for c, (a, b) in cats.items()},
           "lat_mean_s": round(sum(lat) / n, 4), "lat_p50_s": round(lat[n // 2], 4), "lat_max_s": round(lat[-1], 4)}
    return res, wrong


def run_llm(rows, model_dir, device=None):
    """-> (LLM only, LLM + rule fallback, info)"""
    import torch

    nz = N.Normaliser(model_dir, device=device)
    t = time.time()
    assert nz.load(), nz.load_error
    load_s = time.time() - t
    if nz.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    nz.generate("Put the bolt in the tray.")
    first_s = time.time() - t
    raw = {}

    def llm_only(text):
        raw[text] = nz.generate(text)
        return N.validate(N.extract_json(raw[text]), text)

    only, wrong_only = score(rows, llm_only, f"{Path(model_dir).name} LLM only")

    def with_fb(text):
        return N.validate(N.extract_json(raw[text]), text) or N.validate(N.rule_parse(text))

    fb, wrong_fb = score(rows, with_fb, f"{Path(model_dir).name} LLM + rule fallback")
    fb["lat_mean_s"], fb["lat_p50_s"], fb["lat_max_s"] = only["lat_mean_s"], only["lat_p50_s"], only["lat_max_s"]
    hy, wrong_hy = score(rows, lambda t: N.combine(t, lambda x: N.validate(N.extract_json(raw[x]), x), "hybrid"),
                         f"{Path(model_dir).name} hybrid (known words -> rules, else LLM)")
    hy["lat_mean_s"] = hy["lat_p50_s"] = hy["lat_max_s"] = None
    hy["llm_calls"] = sum(not N.in_vocab(r["instruction"]) for r in rows)
    invalid = sum(N.validate(N.extract_json(raw[r["instruction"]]), r["instruction"]) is None for r in rows)
    info = {"model": Path(model_dir).name, "device": nz.device, "load_s": round(load_s, 2), "first_call_s": round(first_s, 3),
            "invalid_json_or_schema": invalid, "torch": torch.__version__,
            "params_M": round(sum(p.numel() for p in nz.model.parameters()) / 1e6, 1),
            "gpu_peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2) if nz.device == "cuda" else None,
            "gpu": torch.cuda.get_device_name(0) if nz.device == "cuda" else None}
    for w in wrong_only:
        w["raw"] = raw[w["instruction"]]
    info["cache_error"] = nz.cache_error
    return only, fb, info, wrong_only, wrong_fb, hy, wrong_hy, {r["id"]: raw[r["instruction"]] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--trackc", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--llm", nargs="*", default=[])
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", type=int, default=0, help="print this many wrong cases per parser")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = load(a.split)[:a.limit or None]
    results = []

    def report(res, wrong):
        print(json.dumps(res))
        for w in wrong[:a.show]:
            print("  X", w["instruction"], "\n     pred", json.dumps(w["pred"]) if "raw" not in w else w["raw"],
                  "\n     gold", json.dumps(w["gold"]))
        results.append(res)

    if a.trackc:
        report(*score(rows, trackc_parse, "Track C rules"))
    if a.rules:
        report(*score(rows, lambda t: N.validate(N.rule_parse(t)), "fallback rules (normalise.rule_parse)"))
        print("known-word instructions (go to rules in hybrid):", sum(N.in_vocab(r["instruction"]) for r in rows), "of", len(rows))
    for d in a.llm:
        only, fb, info, w1, w2, hy, w3, _ = run_llm(rows, d, a.device)
        print(json.dumps(info))
        only.update(info)
        report(only, w1)
        report(fb, w2)
        report(hy, w3)
    if a.out:
        Path(a.out).write_text(json.dumps({"split": a.split, "results": results}, indent=1))


if __name__ == "__main__":
    main()
