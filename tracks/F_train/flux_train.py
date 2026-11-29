"""lerobot-train (LeRobot 0.7.0) for FLUX 3 Action's DROID checkpoint on our UR12e demos. Built from Black Forest
Labs' model card and LeRobot's flux3 doc only.

The DROID checkpoint's contract: three 360x640 cameras (wrist, exterior 1, exterior 2), 8 state values and 8 action
values = 7 joint positions in radians + the gripper as a CLOSED fraction (0 open, 1 closed), absolute joint commands.
Our demos have 6 joints + the gripper as an OPEN fraction. Every sample is therefore shown to the model as joints
1-6, a seventh joint fixed at 0, and gripper = 1 - opening; the policy wrapper undoes this at inference.
The action label is the expert's intended target (`action.clean`), made the action by --rename_map (see modal_flux.py).

  python flux_train.py <lerobot-train arguments>      (or: accelerate launch --multi_gpu flux_train.py ...)
"""
from __future__ import annotations

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def to_droid(x: torch.Tensor) -> torch.Tensor:
    """(..., 7) = 6 joints + gripper opening  ->  (..., 8) = 6 joints, 0, gripper closed fraction."""
    return torch.cat([x[..., :6], torch.zeros_like(x[..., :1]), 1.0 - x[..., 6:7]], dim=-1)


class DroidView(LeRobotDataset):
    def __getitem__(self, idx):  # noqa: D105
        item = super().__getitem__(idx)
        for key in ("observation.state", "action.clean"):
            item[key] = to_droid(item[key])
        return item


def patch() -> None:
    import lerobot.scripts.lerobot_train as lt

    plain = lt.make_train_eval_datasets

    def make(cfg):
        train, held_out = plain(cfg)
        views = []
        for ds in (train, held_out):
            if ds is None:
                views.append(None)
                continue
            if type(ds) is not LeRobotDataset:
                raise TypeError(f"expected a LeRobotDataset, got {type(ds).__name__}")
            view = DroidView.__new__(DroidView)
            view.__dict__.update(ds.__dict__)
            views.append(view)
        return tuple(views)

    lt.make_train_eval_datasets = make


if __name__ == "__main__":
    patch()
    from lerobot.scripts.lerobot_train import main

    main()
