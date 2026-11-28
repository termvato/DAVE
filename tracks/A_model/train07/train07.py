"""lerobot-train (LeRobot 0.7.0, the judged image's version) with DAVE's patches, applied from outside LeRobot.

  python train07.py --dave.p_goal=0.2 --dave.p_text=0.15 --dave.aug=true \
      --dave.drop_features=action.target,action.delta,observation.task_id <lerobot-train args>

Patches:
  1. Feature filter: dataset features named in --dave.drop_features never become policy features (Track B's
     action.target / action.delta would otherwise count as extra ACTION outputs, observation.task_id as state).
  2. Train dataset wrapped by dave_data.wrap: goal dropout, instruction dropout, per-camera augmentation.
Use --policy.type=<smolvla|pi05> --policy.pretrained_path=<base> (not --policy.path), so input features come from
the dataset (all cameras incl. goal views, native size) instead of the base checkpoint's camera list.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dave_data  # noqa: E402

CFG = dave_data.DaveAug()
DROP: set[str] = set()
REL = {"on": False, "chunk": 50, "manual": False}


def _bool(v: str) -> bool:
    return v.lower() in ("1", "true", "yes")


def parse(argv: list[str]) -> list[str]:
    rest = []
    for a in argv:
        if not a.startswith("--dave."):
            rest.append(a)
            continue
        k, _, v = a[7:].partition("=")
        if k == "drop_features":
            DROP.update(x for x in v.split(",") if x)
        elif k == "relative":  # "native" (pi05/pi0 processor does it) or "manual" (done here + in the server)
            REL["on"] = v in ("native", "manual")
            REL["manual"] = v == "manual"
        elif k == "relative_chunk":
            REL["chunk"] = int(v)
        elif k == "aug":
            CFG.aug = _bool(v)
        elif hasattr(CFG, k):
            setattr(CFG, k, type(getattr(CFG, k))(v))
        else:
            raise SystemExit(f"unknown flag --dave.{k}")
    return rest


def relative_stats(ds, akey: str, chunk: int) -> dict:
    """Stats of (action[t:t+chunk] - state[t]) over every frame, joints only; the gripper keeps absolute stats."""
    import numpy as np

    hf = ds.hf_dataset
    A = np.stack(hf[akey]).astype(np.float64)
    S = np.stack(hf["observation.state"]).astype(np.float64)
    E = np.asarray(hf["episode_index"])
    rel = []
    for e in np.unique(E):
        idx = np.nonzero(E == e)[0]
        a, s_ = A[idx], S[idx]
        n = len(idx)
        for t in range(n):
            c = a[t:t + chunk]
            if len(c) < chunk:
                c = np.concatenate([c, np.repeat(c[-1:], chunk - len(c), 0)])
            r = c.copy()
            r[:, :6] -= s_[t, :6]
            rel.append(r)
    R = np.concatenate(rel)
    out = {"mean": R.mean(0), "std": R.std(0) + 1e-8, "min": R.min(0), "max": R.max(0), "count": np.array([len(R)])}
    for q in (1, 10, 50, 90, 99):
        out[f"q{q:02d}"] = np.quantile(R, q / 100, axis=0)
    old = ds.meta.stats[akey]
    for k, v in out.items():  # gripper (dim 6+) keeps the absolute stats
        if k in old and k != "count":
            v[6:] = np.asarray(old[k])[6:]
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def patch() -> None:
    import lerobot.policies.factory as pf
    import lerobot.scripts.lerobot_train as lt

    orig_feats = pf.dataset_to_policy_features

    def feats(features):
        return orig_feats({k: v for k, v in features.items() if k not in DROP})

    pf.dataset_to_policy_features = feats

    orig_make = lt.make_train_eval_datasets

    def make(cfg):
        train, ev = orig_make(cfg)
        logging.info(f"[dave] wrapping train dataset: {CFG}; dropping features {sorted(DROP)}; relative {REL}")
        if REL["on"]:
            inv = {v: k for k, v in (cfg.rename_map or {}).items()}
            akey = inv.get("action", "action")
            st = relative_stats(train, akey, REL["chunk"])
            train.meta.stats[akey] = st
            logging.info(f"[dave] relative stats for {akey}: q01 {st['q01'][:6].round(3).tolist()}"
                         f" q99 {st['q99'][:6].round(3).tolist()}")
            CFG.relative_key = akey if REL["manual"] else ""
        return dave_data.wrap(train, CFG), ev

    lt.make_train_eval_datasets = make


if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + parse(sys.argv[1:])
    patch()
    from lerobot.scripts.lerobot_train import main

    main()
