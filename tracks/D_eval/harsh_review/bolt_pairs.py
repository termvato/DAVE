"""Compare two camera runs on identical episodes, including selection and divergence of bolt shortcuts."""
import argparse
import json
from pathlib import Path
from statistics import mean


def episodes(path):
    result = json.loads(path.read_text())
    errors = {k: v["errors"] for k, v in result["report"]["variants"].items() if v["errors"]}
    if errors:
        raise ValueError(f"{path} has task errors: {errors}")
    rows = {}
    for batch in result["raw"]:
        for ep in batch["episodes"]:
            key = (batch["safety"], batch["task"], ep["seed"], ep["profile"])
            if key in rows:
                raise ValueError(f"Duplicate episode {key}")
            rows[key] = ep
    return rows


def selection(log):
    for i, line in enumerate(log):
        if "[agent] M16 side insert:" in line or "[agent] shorter bolt topple:" in line:
            return i
    return None


def compare(baseline, candidate):
    if baseline.keys() != candidate.keys():
        raise ValueError(f"Unpaired episodes: {baseline.keys() ^ candidate.keys()}")
    for safety in sorted({key[0] for key in baseline}):
        paired = [(key, baseline[key], candidate[key]) for key in sorted(baseline) if key[0] == safety]
        shared = [(a, b) for _, a, b in paired if a["success"] and b["success"]]
        gains = [key[1:] for key, a, b in paired if b["success"] and not a["success"]]
        losses = [key[1:] for key, a, b in paired if a["success"] and not b["success"]]
        selected = []
        for key, a, b in paired:
            start = selection(b["log"])
            if start is not None:
                selected.append(dict(scene=key[1:], steps=[a["steps"], b["steps"]], quality=[a["quality"], b["quality"]],
                                     success=[a["success"], b["success"]],
                                     peak_n=[ep["safety_peaks"]["tcp_force_n"] for ep in (a, b)],
                                     divergence=[line for line in b["log"][start:] if "[agent] diverged" in line]))
        yield dict(enforced=safety, n=len(paired), shared=len(shared), gains=gains, losses=losses,
                   delta_steps=mean(b["steps"] - a["steps"] for a, b in shared) if shared else None,
                   delta_quality=mean(b["quality"] - a["quality"] for a, b in shared) if shared else None,
                   delta_points=mean(b["score"] - a["score"] for _, a, b in paired),
                   selected=selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(compare(episodes(args.baseline), episodes(args.candidate))), indent=2))
