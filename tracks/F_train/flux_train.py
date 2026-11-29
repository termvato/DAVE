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


def view(item: dict) -> dict:
    for key in ("observation.state", "action.clean"):
        item[key] = to_droid(item[key])
    return item


class DroidView(LeRobotDataset):
    def __getitem__(self, idx: int) -> dict:  # noqa: D105
        return view(super().__getitem__(idx))

    def __getitems__(self, indices: list[int]) -> list[dict]:  # noqa: D105 - the path the DataLoader takes
        return [view(item) for item in super().__getitems__(indices)]


DROPPED = ("action", "action.target", "action.delta", "observation.task_id", "observation.velocity")


def patch() -> None:
    import dataclasses

    import lerobot.policies.factory as pf
    import lerobot.scripts.lerobot_train as lt

    plain_features = pf.dataset_to_policy_features

    def features(dataset_features: dict) -> dict:
        """What the policy is told about the data: state and action are 8 wide (to_droid), and the columns we do
        not train on are not offered (LeRobot sizes the policy's outputs from the dataset, not from the checkpoint)."""
        out = {k: v for k, v in plain_features(dataset_features).items() if k not in DROPPED}
        for key in ("observation.state", "action.clean"):
            out[key] = dataclasses.replace(out[key], shape=(8,))
        return out

    pf.dataset_to_policy_features = features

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
