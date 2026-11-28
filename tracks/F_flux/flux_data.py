"""Our UR12e datasets presented in the FLUX 3 Action DROID contract, at train time (no copy of the data is made).

DROID contract (model card, black-forest-labs/flux-3-action-droid): state and action have 8 channels = seven arm
joints in radians + gripper CLOSED fraction (0 open, 1 closed); three 360x640 cameras.
Ours (w3joe/reality-check-dataset v3.0 and the rc-real-* copies): 7 channels = six UR12e joints + gripper OPEN
fraction (1 open).

Mapping, both state and action:  [q1..q6, g_open] -> [q1..q6, 0, 1 - g_open]
The seventh arm channel is a constant 0, so the DROID checkpoint's 8-channel heads load unchanged.
Kept in an importable module so DataLoader workers (spawn) unpickle the class by reference.
"""
from __future__ import annotations

import numpy as np
import torch

KEYS = ("observation.state", "action")
PAD_AT = 6  # index of the added (always 0) seventh arm joint


def to_droid(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] != 7:
        return x
    zero = torch.zeros_like(x[..., :1])
    return torch.cat([x[..., :PAD_AT], zero, 1.0 - x[..., PAD_AT:]], dim=-1)


def from_droid(a: np.ndarray) -> np.ndarray:
    """(N, 8) model output -> (N, 7): six joints + gripper OPEN fraction."""
    return np.concatenate([a[..., :PAD_AT], 1.0 - a[..., 7:8]], axis=-1)


def _stat8(name: str, v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.shape[-1:] != (7,):
        return v
    g = v[..., PAD_AT:]
    if name in ("min", "max") or name.startswith("q") or name == "mean":
        g = 1.0 - g  # order of min/max and quantiles is not restored: normalisation is IDENTITY for this policy
    return np.concatenate([v[..., :PAD_AT], np.zeros_like(g), g], axis=-1)


def patch_meta(meta) -> None:
    """Make the dataset metadata announce 8 channels (make_policy reads the action size from it)."""
    if getattr(meta, "_flux_patched", False):
        return
    feats = meta.features
    for k in KEYS:
        f = feats[k]
        if tuple(f["shape"]) != (7,):
            raise ValueError(f"{k}: expected shape (7,), got {f['shape']}")
        f["shape"] = (8,)
        names = f.get("names")
        if isinstance(names, list) and len(names) == 7:
            f["names"] = names[:PAD_AT] + ["joint7_pad"] + names[PAD_AT:]
        if meta.stats and k in meta.stats:
            meta.stats[k] = {n: _stat8(n, v) for n, v in meta.stats[k].items()}
    meta._flux_patched = True


def _fix(item: dict) -> dict:
    for k in KEYS:
        if k in item:
            item[k] = to_droid(item[k])
    return item


class FluxDatasetMixin:
    def __getitem__(self, idx):  # noqa: D105
        out = super().__getitem__(idx)
        return [_fix(x) for x in out] if isinstance(out, list) else _fix(out)

    def __getitems__(self, indices):  # noqa: D105  (the DataLoader's batched fetch path)
        return [_fix(x) for x in super().__getitems__(indices)]


from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


class FluxLeRobotDataset(FluxDatasetMixin, LeRobotDataset):
    pass


def wrap(ds):
    if ds is None:
        return None
    if type(ds) is not LeRobotDataset:
        raise TypeError(f"flux_data.wrap expects a LeRobotDataset, got {type(ds).__name__}")
    patch_meta(ds.meta)
    new = FluxLeRobotDataset.__new__(FluxLeRobotDataset)
    new.__dict__.update(ds.__dict__)
    return new
