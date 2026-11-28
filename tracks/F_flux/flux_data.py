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

import os

import numpy as np
import torch

# Which dataset column is the action label. Track B's sim sets follow the real data's convention in "action"
# (action[t] = the NEXT MEASURED state, gripper = measured opening), and keep what the expert actually COMMANDED in
# "action.clean" (joint target + gripper command). A policy trained on "action" learns to command the measured
# gripper opening, i.e. the width of the part it holds, so it never squeezes: simulator, 28 Nov, 0 of 16 grasps held.
# FLUX_ACTION_KEY=action.clean trains on the commanded targets instead (needs --rename_map action.clean -> action so
# the loader gives that column its 32-step window).
ACTION_KEY = os.environ.get("FLUX_ACTION_KEY", "action") or "action"
KEYS = ("observation.state", ACTION_KEY)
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


def _unused(key: str) -> bool:
    """Track B's sim datasets carry columns FLUX does not take: goal views (it has no goal input; leaving them in
    would decode 3 more videos per sample) and action.target / action.delta / action.clean (every ACTION-typed
    feature would become a policy output)."""
    if key.startswith("observation.images.goal_"):
        return True
    if key == ACTION_KEY:
        return False
    return key.startswith("action.") or (ACTION_KEY != "action" and key == "action")


def patch_meta(meta) -> None:
    """Make the dataset metadata announce 8 channels (make_policy reads the action size from it) and hide the
    columns FLUX does not use."""
    if getattr(meta, "_flux_patched", False):
        return
    feats = meta.features
    for k in [k for k in feats if _unused(k)]:
        del feats[k]
        if meta.stats:
            meta.stats.pop(k, None)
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
    if ACTION_KEY != "action":  # from here on the label column is known to the trainer as "action"
        feats["action"] = feats.pop(ACTION_KEY)
        if meta.stats and ACTION_KEY in meta.stats:
            meta.stats["action"] = meta.stats.pop(ACTION_KEY)
    meta._flux_patched = True


# Relative, scaled joint actions (FLUX_REL_K="k1,..,k6"; unset = absolute joints as in the DROID checkpoint).
# The DROID contract feeds raw radians through an identity normaliser, and the sampler resolves about 0.02 units.
# Our demos move about 0.002 rad per step, so absolute targets drown in that (measured: at step 4,000 the
# predictions were no closer to the recording than holding still). With REL_K the model learns
#   (action[t+i] - state[t]) * k   per joint,
# sized so the 99th percentile is about 3 units; the policy wrapper undoes it (state + out / k).
REL_K = [float(x) for x in os.environ.get("FLUX_REL_K", "").split(",") if x]


def _relative(item: dict) -> None:
    if not REL_K or ACTION_KEY not in item or "observation.state" not in item:
        return
    a, s0 = item[ACTION_KEY], item["observation.state"].reshape(-1, 7)[-1]
    if a.shape[-1] != 7:
        return
    a = a.clone()
    a[..., :6] = (a[..., :6] - s0[:6]) * torch.tensor(REL_K, dtype=a.dtype)
    item[ACTION_KEY] = a


def _fix(item: dict) -> dict:
    for k in [k for k in item if _unused(k) or _unused(k.removesuffix("_is_pad"))]:
        del item[k]
    _relative(item)
    for k in KEYS:
        if k in item:
            item[k] = to_droid(item[k])
    if ACTION_KEY != "action" and ACTION_KEY in item:
        item["action"] = item.pop(ACTION_KEY)
        if ACTION_KEY + "_is_pad" in item:
            item["action_is_pad"] = item.pop(ACTION_KEY + "_is_pad")
    return item


class FluxDatasetMixin:
    """One bad window must not end a run: in rc_sim_d2_safe_v1 a video file is one frame shorter than its table says
    (torchcodec: "Invalid frame index=6332 ... must be less than 6332"), which killed an 8-GPU run after 58 minutes.
    A window that fails to load is replaced by one that starts a little earlier."""

    def _safe_item(self, idx: int):
        last = None
        for k in range(8):
            j = idx - 41 * k if idx - 41 * k >= 0 else idx + 41 * k
            try:
                return super().__getitem__(j)
            except (IndexError, RuntimeError, ValueError) as e:  # decode / index errors only
                last = e
                print(f"[flux_data] window {j} failed ({type(e).__name__}: {str(e)[:120]}); trying another",
                      flush=True)
        raise last

    def __getitem__(self, idx):  # noqa: D105
        if isinstance(idx, slice):
            return [_fix(x) for x in super().__getitem__(idx)]
        return _fix(self._safe_item(idx))

    def __getitems__(self, indices):  # noqa: D105  (the DataLoader's batched fetch path)
        try:
            return [_fix(x) for x in super().__getitems__(indices)]
        except (IndexError, RuntimeError, ValueError) as e:
            print(f"[flux_data] batch fetch failed ({type(e).__name__}: {str(e)[:120]}); loading one by one",
                  flush=True)
            return [_fix(self._safe_item(i)) for i in indices]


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
    # no frame windows for the hidden columns: the windows live on the dataset and on its reader object
    for obj in [new] + [v for v in vars(new).values() if hasattr(v, "delta_indices")]:
        for name in ("delta_timestamps", "delta_indices"):
            d = getattr(obj, name, None)
            if isinstance(d, dict):
                setattr(obj, name, {k: v for k, v in d.items() if not _unused(k)})
    return new
