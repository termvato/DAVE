"""Does a small LLM beat the rule parser on off-pool wording, and does showing it the rule parser's guess help?

Uses Track C_llm_parse's normaliser, schema and scoring unchanged (tracks/C_llm_parse/normalise.py, eval.py).
Three prompts per model, same instructions:
  A  the C_llm_parse prompt as it is
  B  A + 4 examples of sentence shapes the rules fail on (frames not used in any test wording)
  C  B + the rule parser's guess shown with every instruction ("original wording + hint")
Two test sets: C_llm_parse's held-out split (312) and the 148 phrasing-test wordings (mild / hard).
Scores, per prompt: LLM alone; LLM with the rules when its output is invalid; and "gated" = the rules, with the LLM
called only when the rules return no goal list (the case that loses an episode in the simulator).

  env -u PYTHONPATH modal run tracks/D_eval/phrasing_test/llm_hint_eval.py --models Qwen3-4B,Qwen3-1.7B,Qwen3-0.6B
  python3 tracks/D_eval/phrasing_test/llm_hint_eval.py --rescore        # re-score saved raw outputs, no GPU
"""
import json
import sys
from pathlib import Path

import modal

JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
HERE = Path(__file__).resolve().parent
LLM = HERE.parents[1] / "C_llm_parse" if len(HERE.parents) > 1 else Path("/llm")
OUT = HERE / "llm_hint_results"
ARMS = ("A", "B", "C")

image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(LLM / "normalise.py", "/llm/normalise.py", copy=True)
    .add_local_file(LLM / "rule_vocab.json", "/llm/rule_vocab.json", copy=True)
    .add_local_file(Path(__file__).resolve(), "/llm/llm_hint_eval.py", copy=True)
)
app = modal.App("rc-llm-hint")


def _g(kind, size=None, selector=None, seat="tray", seat_size=None):
    return {"part_kind": kind, "size": size, "selector": selector, "seat": seat, "seat_size": seat_size}


# Sentence shapes the rule parser fails on (checked: it returns nothing, or one goal of two).
EXTRA = [
    ("Make sure the hex pocket ends up with the larger nut in it.", False, [_g("nut", "largest", None, "pocket")]),
    ("In the tray is where I want the smaller of the bolts.", False, [_g("bolt", "smallest", None, "tray")]),
    ("Its hole is waiting for the bolt, and so is the hex pocket for the nut.", False,
     [_g("bolt", None, None, "hole"), _g("nut", None, None, "pocket")]),
    ("What I need on top of the standing bolt is the washer.", False, [_g("washer", None, None, "on_bolt")]),
]
HINT_NOTE = ("\n\nEach instruction comes with the guess of a simple keyword parser. The guess is often right, but it "
             "can be empty, miss a goal or miss a size word. Use the instruction to confirm or correct it.")


def hint(N, text: str) -> str:
    r = N.validate(N.rule_parse(text))
    return "none" if r is None else json.dumps({"ordered": r["ordered"], "goals": r["goals"]}, separators=(",", ":"))


def messages(N, arm: str, text: str) -> list[dict]:
    if arm == "A":
        shots = list(N.FEWSHOT)
    else:  # spread the extra shapes through the examples
        shots = list(N.FEWSHOT)
        for i, x in enumerate(EXTRA):
            shots.insert(3 + 4 * i, x)

    def user(t):
        return t.strip() if arm != "C" else f"Instruction: {t.strip()}\nParser guess: {hint(N, t)}"

    msgs = [{"role": "system", "content": N.SYSTEM + (HINT_NOTE if arm == "C" else "")}]
    for t, ordered, goals in shots:
        msgs += [{"role": "user", "content": user(t)},
                 {"role": "assistant", "content": json.dumps({"ordered": ordered, "goals": goals}, separators=(",", ":"))}]
    msgs.append({"role": "user", "content": user(text)})
    return msgs


@app.function(image=image, gpu=["L40S", "A100-40GB", "A100-80GB", "H100", "A10G"], cpu=8, memory=32768, timeout=7200)
def run(model: str, texts: list[str]) -> dict:
    import os
    import time

    from huggingface_hub import snapshot_download

    d = snapshot_download(f"Qwen/{model}", local_dir=f"/tmp/w/{model.lower()}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, "/llm")
    import llm_hint_eval as H
    import normalise as N

    nz = N.Normaliser(d)
    assert nz.load(), nz.load_error
    nz.use_prefix_cache = False  # the prompt differs per arm
    out = {"model": model, "raw": {}, "lat_s": {}}
    for arm in ARMS:
        N.build_messages = lambda t, arm=arm: H.messages(N, arm, t)
        nz.generate("Put the bolt in the tray.")
        raw, lat = {}, []
        for t in texts:
            t0 = time.time()
            raw[t] = nz.generate(t)
            lat.append(time.time() - t0)
        out["raw"][arm] = raw
        out["lat_s"][arm] = {"mean": round(sum(lat) / len(lat), 2), "max": round(max(lat), 2)}
    return out


def datasets():
    """[(set name, instruction, gold)]: C_llm_parse's held-out split and the phrasing-test wordings."""
    sys.path.insert(0, str(LLM))
    sys.path.insert(0, str(HERE))
    import eval as E
    import normalise as N
    import parse_check as PC

    rows = [("vato_test:" + r["cat"], r["instruction"], r["gold"]) for r in E.load("test")]
    own = PC.own_pools()
    for arm, pools in json.loads((HERE / "phrasings.json").read_text()).items():
        for task, pool in pools.items():
            gold = N.validate(N.rule_parse(own[task][0]))  # the rules read every task's first own wording correctly
            if task == "bolt_and_nut_to_fixture":
                gold = dict(gold, ordered=False)  # these wordings carry no order word
            rows += [(f"dan_{arm}", t, gold) for t in pool]
    return rows


def score(rows, raw_by_model):
    sys.path.insert(0, str(LLM))
    import eval as E
    import normalise as N

    sets = sorted({s.split(":")[0] for s, _, _ in rows})
    table = {}
    for s in sets:
        rs = [r for r in rows if r[0].split(":")[0] == s]
        rule = {t: N.validate(N.rule_parse(t)) for _, t, _ in rs}
        empty = sum(rule[t] is None for _, t, _ in rs)
        table[s] = {"n": len(rs), "rules": sum(E.match(rule[t], g) for _, t, g in rs), "rules_empty": empty}
        for model, res in raw_by_model.items():
            for arm in ARMS:
                llm = {t: N.validate(N.extract_json(res["raw"][arm][t]), t) for _, t, _ in rs}
                table[s][f"{model} {arm}"] = {
                    "llm_only": sum(E.match(llm[t], g) for _, t, g in rs),
                    "llm_then_rules": sum(E.match(llm[t] or rule[t], g) for _, t, g in rs),
                    "gated": sum(E.match(rule[t] or llm[t], g) for _, t, g in rs),
                    "gated_on_empty": f"{sum(E.match(llm[t], g) for _, t, g in rs if rule[t] is None)}/{empty}",
                    "invalid": sum(llm[t] is None for _, t, _ in rs),
                    "rules_right_llm_wrong": sum(E.match(rule[t], g) and not E.match(llm[t], g) for _, t, g in rs),
                }
    return table


def show(table, lat):
    for s, v in table.items():
        print(f"\n{s}: {v['n']} instructions; rules alone {v['rules']}/{v['n']} (no goal list at all: {v['rules_empty']})")
        print(f"  {'model, prompt':18s} {'LLM alone':>10s} {'LLM, rules if invalid':>22s} {'rules, LLM if empty':>20s} "
              f"{'on the empties':>15s} {'breaks a right rule':>20s}")
        for k, x in v.items():
            if isinstance(x, dict):
                print(f"  {k:18s} {x['llm_only']:>10d} {x['llm_then_rules']:>22d} {x['gated']:>20d} "
                      f"{x['gated_on_empty']:>15s} {x['rules_right_llm_wrong']:>20d}")
    print("\nseconds per call:", json.dumps(lat))


@app.local_entrypoint()
def main(models: str = "Qwen3-4B,Qwen3-1.7B,Qwen3-0.6B"):
    rows = datasets()
    texts = sorted({t for _, t, _ in rows})
    OUT.mkdir(exist_ok=True)
    res = {}
    for r in run.starmap([(m, texts) for m in models.split(",") if m]):
        res[r["model"]] = r
        (OUT / f"raw_{r['model'].lower()}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    table = score(rows, res)
    (OUT / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    show(table, {m: r["lat_s"] for m, r in res.items()})


if __name__ == "__main__" and "--rescore" in sys.argv:
    res = {json.loads(f.read_text())["model"]: json.loads(f.read_text()) for f in sorted(OUT.glob("raw_*.json"))}
    table = score(datasets(), res)
    (OUT / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    show(table, {m: r["lat_s"] for m, r in res.items()})
