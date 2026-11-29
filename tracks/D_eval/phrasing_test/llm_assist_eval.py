"""Text test of the policy's own instruction reader in "assist" mode (branch dan/llm-reader), and a helper that adds
the LLM folder to a build's weights on the evaluator volume.

  modal run tracks/D_eval/phrasing_test/llm_assist_eval.py --policy-dir ../DAVE-llmreader          # text test
  modal run tracks/D_eval/phrasing_test/llm_assist_eval.py::add_llm --build llmreader              # weights/llm_parse

The text test calls rcpolicy/normalise.py exactly as the policy does (Normaliser(mode="assist").parse, prefix cache
on) over: C_llm_parse's held-out split (312), the off-pool wordings (148) and every task's own wordings (62).
"""
import json
import sys
from pathlib import Path

import modal

JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
HERE = Path(__file__).resolve().parent
OUT = HERE / "llm_hint_results"
image = modal.Image.from_registry(JUDGED).entrypoint([]).env(
    {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "TOKENIZERS_PARALLELISM": "false"})
app = modal.App("rc-llm-assist")
VOL = modal.Volume.from_name("rc-track-d", create_if_missing=True)


@app.function(image=image, gpu=["L40S", "A100-40GB", "A100-80GB", "H100"], cpu=8, memory=32768, timeout=3600)
def run(model: str, normalise_src: str, vocab: str, texts: list[str]) -> dict:
    import os
    import time

    from huggingface_hub import snapshot_download

    d = snapshot_download(f"Qwen/{model}", local_dir=f"/tmp/w/{model.lower()}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    Path("/llm").mkdir(exist_ok=True)
    Path("/llm/normalise.py").write_text(normalise_src)
    Path("/llm/rule_vocab.json").write_text(vocab)
    sys.path.insert(0, "/llm")
    import normalise as N

    nz = N.Normaliser(d, mode="assist", timeout_s=6)
    N._DEFAULT = nz
    info = N.warmup()
    out, lat = {}, []
    for t in texts:
        t0 = time.time()
        out[t] = nz.parse(t)
        lat.append(time.time() - t0)
    return {"model": model, "warmup": info, "out": out, "stats": nz.stats, "cache_error": nz.cache_error,
            "lat_s": {"mean": round(sum(lat) / len(lat), 2), "max": round(max(lat), 2)}}


@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub"),
              volumes={"/vol": VOL}, cpu=4, timeout=3600)
def _add_llm(build: str, model: str) -> dict:
    import shutil

    from huggingface_hub import snapshot_download

    dst = Path(f"/vol/builds/{build}/weights/llm_parse")
    shutil.rmtree(dst, ignore_errors=True)
    snapshot_download(f"Qwen/{model}", local_dir=str(dst))
    shutil.rmtree(dst / ".cache", ignore_errors=True)
    VOL.commit()
    return {"files": sum(1 for p in dst.rglob("*") if p.is_file()),
            "GB": round(sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e9, 2)}


@app.local_entrypoint()
def add_llm(build: str, model: str = "Qwen3-4B"):
    print(_add_llm.remote(build, model))


@app.local_entrypoint()
def main(policy_dir: str, model: str = "Qwen3-4B"):
    rows = json.loads((OUT / "rows.json").read_text())  # written by: python3 llm_assist_eval.py --rows
    src = (Path(policy_dir) / "rcpolicy" / "normalise.py").read_text()
    vocab = (Path(policy_dir) / "rcpolicy" / "rule_vocab.json").read_text()
    r = run.remote(model, src, vocab, sorted({x["text"] for x in rows}))
    (OUT / f"assist_{model.lower()}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps({k: r[k] for k in ("warmup", "stats", "cache_error", "lat_s")}))


def rows():
    """[{set, text, gold}] with numpy-free imports (run with the system python)."""
    LLM = HERE.parents[1] / "C_llm_parse"
    sys.path.insert(0, str(LLM))
    sys.path.insert(0, str(HERE))
    import eval as E
    import normalise as N
    import parse_check as PC

    out = [{"set": "vato_test", "text": r["instruction"], "gold": r["gold"]} for r in E.load("test")]
    own = PC.own_pools()

    def gold(task, ordered=None):
        g = N.validate(N.rule_parse(own[task][0]))
        return g if ordered is None else dict(g, ordered=ordered)

    for arm, pools in json.loads((HERE / "phrasings.json").read_text()).items():
        for task, pool in pools.items():
            out += [{"set": f"dan_{arm}", "text": t, "gold": gold(task, False if task == "bolt_and_nut_to_fixture" else None)}
                    for t in pool]
    for task, pool in own.items():  # each own wording is its own gold as the rules read it (order words vary in a pool)
        out += [{"set": "own_pools", "text": t, "gold": N.validate(N.rule_parse(t))} for t in pool]
    return out


if __name__ == "__main__" and "--rows" in sys.argv:
    OUT.mkdir(exist_ok=True)
    (OUT / "rows.json").write_text(json.dumps(rows(), indent=1))
    print(len(rows()), "rows")

if __name__ == "__main__" and "--score" in sys.argv:
    sys.path.insert(0, str(HERE.parents[1] / "C_llm_parse"))
    import eval as E
    import normalise as N

    rs = json.loads((OUT / "rows.json").read_text())
    res = json.loads((OUT / "assist_qwen3-4b.json").read_text())
    print(json.dumps({k: res[k] for k in ("warmup", "stats", "cache_error", "lat_s")}))
    for s in sorted({r["set"] for r in rs}):
        sub = [r for r in rs if r["set"] == s]
        rule = sum(E.match(N.validate(N.rule_parse(r["text"])), r["gold"]) for r in sub)
        ok = sum(E.match(res["out"][r["text"]], r["gold"]) for r in sub)
        broke = [r["text"] for r in sub if E.match(N.validate(N.rule_parse(r["text"])), r["gold"])
                 and not E.match(res["out"][r["text"]], r["gold"])]
        print(f"{s:10s} n {len(sub):3d}  rules {rule:3d}  assist {ok:3d}  rules right, assist wrong: {len(broke)}")
        for t in broke:
            print("     ", t, "->", [(g["part_kind"], g["size"], g["selector"], g["seat"], g["seat_size"])
                                     for g in res["out"][t]["goals"]], res["out"][t]["ordered"])
