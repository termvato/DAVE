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
        elif k == "aug":
            CFG.aug = _bool(v)
        elif hasattr(CFG, k):
            setattr(CFG, k, type(getattr(CFG, k))(v))
        else:
            raise SystemExit(f"unknown flag --dave.{k}")
    return rest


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
        logging.info(f"[dave] wrapping train dataset: {CFG}; dropping features {sorted(DROP)}")
        return dave_data.wrap(train, CFG), ev

    lt.make_train_eval_datasets = make


if __name__ == "__main__":
    sys.argv = [sys.argv[0]] + parse(sys.argv[1:])
    patch()
    from lerobot.scripts.lerobot_train import main

    main()
