"""lerobot-train (LeRobot 0.7.0) for a FLUX 3 Action DROID LoRA on our UR12e data.

Same CLI as lerobot-train. One patch: the train and eval datasets are wrapped by flux_data.wrap, which presents our
7-channel state/action as DROID's 8 channels (see flux_data.py). Camera names are mapped with --rename_map.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import flux_data  # noqa: E402


def patch() -> None:
    import lerobot.scripts.lerobot_train as lt

    orig = lt.make_train_eval_datasets

    def make(cfg):
        train, ev = orig(cfg)
        train, ev = flux_data.wrap(train), flux_data.wrap(ev)
        logging.info(f"[flux] datasets wrapped to the DROID contract: train {len(train)} frames, "
                     f"eval {len(ev) if ev is not None else 0} frames, "
                     f"action shape {train.meta.features['action']['shape']}")
        return train, ev

    lt.make_train_eval_datasets = make


if __name__ == "__main__":
    patch()
    from lerobot.scripts.lerobot_train import main

    main()
