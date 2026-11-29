"""Score the Qwen3 sizes inside the judged image on a Modal GPU (accuracy, latency, GPU memory).

The model is fetched from Hugging Face inside the container (nothing is uploaded from here), then loaded with the
network switched off (HF_HUB_OFFLINE=1, local_files_only) exactly as normalise.py loads it from /weights.

  env -u PYTHONPATH .venv/bin/modal run tracks/C_llm_parse/modal_eval.py --split dev
  env -u PYTHONPATH .venv/bin/modal run tracks/C_llm_parse/modal_eval.py --split test --models Qwen3-0.6B,Qwen3-1.7B,Qwen3-4B
"""
import json
from pathlib import Path

import modal

JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
HERE = Path(__file__).parent
image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "normalise.py", "/llm/normalise.py", copy=True)
    .add_local_file(HERE / "eval.py", "/llm/eval.py", copy=True)
    .add_local_file(HERE / "rule_vocab.json", "/llm/rule_vocab.json", copy=True)
    .add_local_file(HERE / "dataset_dev.jsonl", "/llm/dataset_dev.jsonl", copy=True)
    .add_local_file(HERE / "dataset_test.jsonl", "/llm/dataset_test.jsonl", copy=True)
)
app = modal.App("rc-llm-parse")


@app.function(image=image, gpu=["L40S", "A10G", "L4", "A100-40GB", "A100-80GB", "H100", "T4"], cpu=8, memory=32768, timeout=3600,
              max_containers=1)  # one GPU container only: the workspace cap is shared with the evaluator
def run(model: str, split: str, cpu_too: bool = False):
    import os
    import sys
    import time

    from huggingface_hub import snapshot_download

    t = time.time()
    d = snapshot_download(f"Qwen/{model}", local_dir=f"/tmp/w/{model.lower()}")
    dl_s = time.time() - t
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, "/llm")
    import eval as E
    import transformers

    rows = E.load(split)
    only, fb, info, w1, w2, hy, w3, raw = E.run_llm(rows, d)
    info.update(download_s=round(dl_s, 1), transformers=transformers.__version__,
                size_GB=round(sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file() and ".cache" not in f.parts) / 1e9, 2))
    out = {"model": model, "split": split, "info": info, "llm_only": only, "llm_fallback": fb, "hybrid": hy,
           "wrong_llm_only": w1, "wrong_fallback": w2, "wrong_hybrid": w3, "raw": raw}
    if cpu_too:
        o2, _, i2, *_ = E.run_llm(rows[:40], d, device="cpu")
        out["cpu"] = {"n": 40, "load_s": i2["load_s"], "lat_mean_s": o2["lat_mean_s"], "lat_max_s": o2["lat_max_s"]}
    return out


@app.local_entrypoint()
def main(split: str = "dev", models: str = "Qwen3-0.6B,Qwen3-1.7B,Qwen3-4B", cpu_too: bool = False):
    ms = [m for m in models.split(",") if m]
    (HERE / "results").mkdir(exist_ok=True)
    for r in run.starmap([(m, split, cpu_too) for m in ms]):
        (HERE / "results" / f"{split}_{r['model'].lower()}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
        print(json.dumps({k: r[k] for k in ("model", "split", "info")}))
        print(json.dumps(r["llm_only"]))
        print(json.dumps(r["llm_fallback"]))
        print(json.dumps(r["hybrid"]))
        if "cpu" in r:
            print("cpu", json.dumps(r["cpu"]))


@app.function(image=image, cpu=16, memory=40960, timeout=3600)
def run_cpu(model: str, split: str, shard: int, nshards: int):
    """CPU shard (used when the team's GPU slots are all taken): raw LLM text for every nshards-th row."""
    import os
    import sys
    import time

    import torch
    from huggingface_hub import snapshot_download

    torch.set_num_threads(16)
    d = snapshot_download(f"Qwen/{model}", local_dir=f"/tmp/w/{model.lower()}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, "/llm")
    import eval as E
    import normalise as N

    rows = E.load(split)[shard::nshards]
    nz = N.Normaliser(d, device="cpu", timeout_s=300)
    t = time.time()
    assert nz.load(), nz.load_error
    load_s = time.time() - t
    nz.generate("Put the bolt in the tray.")
    out = []
    for r in rows:
        t = time.time()
        out.append({"id": r["id"], "raw": nz.generate(r["instruction"]), "s": round(time.time() - t, 2)})
    return {"model": model, "shard": shard, "load_s": round(load_s, 1), "cache_error": nz.cache_error, "rows": out}


@app.local_entrypoint()
def cpu(split: str = "dev", models: str = "Qwen3-1.7B,Qwen3-4B", nshards: int = 12):
    import sys

    sys.path.insert(0, str(HERE))
    import eval as E
    import normalise as N

    rows = E.load(split)
    ms = [m for m in models.split(",") if m]
    got = {m: {} for m in ms}
    meta = {m: [] for m in ms}
    for r in run_cpu.starmap([(m, split, i, nshards) for m in ms for i in range(nshards)]):
        for x in r["rows"]:
            got[r["model"]][x["id"]] = x
        meta[r["model"]].append({k: r[k] for k in ("shard", "load_s", "cache_error")})
    (HERE / "results").mkdir(exist_ok=True)
    for m in ms:
        raw = {r["instruction"]: got[m][r["id"]]["raw"] for r in rows}
        only, w1 = E.score(rows, lambda t: N.validate(N.extract_json(raw[t]), t), f"{m} LLM only")
        fb, w2 = E.score(rows, lambda t: N.validate(N.extract_json(raw[t]), t) or N.validate(N.rule_parse(t)),
                         f"{m} LLM + rule fallback")
        for w in w1:
            w["raw"] = raw[w["instruction"]]
        lat = sorted(x["s"] for x in got[m].values())
        info = {"device": "cpu x16 (Modal)", "cpu_lat_mean_s": round(sum(lat) / len(lat), 2), "cpu_lat_max_s": lat[-1],
                "invalid_json_or_schema": sum(N.validate(N.extract_json(v), k) is None for k, v in raw.items()),
                "shards": meta[m]}
        for d in (only, fb):
            for k in ("lat_mean_s", "lat_p50_s", "lat_max_s"):
                d.pop(k)
        (HERE / "results" / f"{split}_{m.lower()}_cpu.json").write_text(json.dumps(
            {"model": m, "split": split, "info": info, "llm_only": only, "llm_fallback": fb, "wrong_llm_only": w1,
             "wrong_fallback": w2, "raw": {r["id"]: got[m][r["id"]]["raw"] for r in rows}}, indent=1, ensure_ascii=False))
        print(json.dumps({"model": m, "split": split, **{k: v for k, v in info.items() if k != "shards"}}))
        print(json.dumps(only))
        print(json.dumps(fb))
