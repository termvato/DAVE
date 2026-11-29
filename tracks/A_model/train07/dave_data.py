"""Train-time sample changes for LeRobot 0.7.0 (the judged image's version), kept in an importable module so DataLoader
workers (spawn) unpickle the wrapper class by reference.

Per sample:
  - goal dropout: with p_goal, all three goal views become black (the policy must not depend on them alone)
  - instruction dropout: with p_text, the task string becomes "" (it must not depend on the text alone)
  - augmentation: colour jitter on every live camera and goal view; a small random crop (resized back) and rotation
    on the two tripod cameras only (left/right); nothing geometric on the wrist (openpi does the same split)
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch

LIVE = ("observation.images.wrist", "observation.images.left", "observation.images.right")
GOALS = ("observation.images.goal_wrist", "observation.images.goal_left", "observation.images.goal_right")
TRIPOD = ("observation.images.left", "observation.images.right")


@dataclass
class DaveAug:
    p_goal: float = 0.2
    p_text: float = 0.15
    aug: bool = True
    p_color: float = 0.8
    p_geom: float = 0.8
    crop_min: float = 0.9
    rot_deg: float = 3.0
    relative_key: str = ""  # manual relative actions: item[key][..., :6] -= observation.state[:6]


def _tf(cfg: DaveAug):
    from torchvision.transforms import v2

    return v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.03)


def _geom(img: torch.Tensor, cfg: DaveAug) -> torch.Tensor:
    from torchvision.transforms.v2 import functional as F

    h, w = img.shape[-2:]
    s = random.uniform(cfg.crop_min, 1.0)
    ch, cw = int(round(h * s)), int(round(w * s))
    top, left = random.randint(0, h - ch), random.randint(0, w - cw)
    img = F.resized_crop(img, top, left, ch, cw, [h, w], antialias=True)
    return F.rotate(img, random.uniform(-cfg.rot_deg, cfg.rot_deg))


def apply(item: dict, cfg: DaveAug) -> dict:
    if cfg.relative_key and cfg.relative_key in item:
        a = item[cfg.relative_key].clone()
        a[..., :6] -= item["observation.state"][..., :6]
        item[cfg.relative_key] = a
    if cfg.aug:
        color = _tf(cfg)
        for k in LIVE + GOALS:
            if k not in item:
                continue
            img = item[k]
            if random.random() < cfg.p_color:
                img = color(img)
            if k in TRIPOD and random.random() < cfg.p_geom:
                img = _geom(img, cfg)
            item[k] = img
    if cfg.p_goal > 0 and random.random() < cfg.p_goal:
        for k in GOALS:
            if k in item:
                item[k] = torch.zeros_like(item[k])
    if cfg.p_text > 0 and random.random() < cfg.p_text and "task" in item:
        item["task"] = ""
    return item


class DaveDatasetMixin:
    """Put in front of the dataset's own class; every attribute LeRobot reads stays."""

    def __getitem__(self, idx):  # noqa: D105
        return apply(super().__getitem__(idx), self._dave_cfg)

    def __getitems__(self, indices):  # noqa: D105
        # The DataLoader fetches whole batches through this method in LeRobot 0.7.0, never through __getitem__:
        # without it, none of the changes above reached training (found 29 Nov 02:35, runs before that had none).
        return [apply(item, self._dave_cfg) for item in super().__getitems__(indices)]


from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


class DaveLeRobotDataset(DaveDatasetMixin, LeRobotDataset):
    pass


def wrap(ds, cfg: DaveAug):
    if type(ds) is not LeRobotDataset:
        raise TypeError(f"dave_data.wrap expects a LeRobotDataset, got {type(ds).__name__}")
    new = DaveLeRobotDataset.__new__(DaveLeRobotDataset)
    new.__dict__.update(ds.__dict__)
    new._dave_cfg = cfg
    return new
