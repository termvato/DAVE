"""Training patches for LeRobot 0.6.2, applied from outside the LeRobot source (Reality Check hackathon).

Run instead of `lerobot-train`, with the same arguments plus our own `--rc.*` flags:
  python training_patches.py --rc.goal_source=observation.images.top --rc.trim_idle=true \
      --policy.path=lerobot/smolvla_base --dataset.repo_id=X --dataset.root=/vol/data/X \
      --policy.n_action_steps=10 --batch_size=64 --steps=2000 ...

What it patches (monkeypatches on lerobot.scripts.lerobot_train, nothing in ~/VatoLabs/lerobot is edited):
  1. Feature reset (--rc.reset_features, default true). LeRobot keeps the base checkpoint's input_features when
     fine-tuning (`policies/factory.py:304`: `if not cfg.input_features`), so smolvla_base's 3 cameras at 256x256
     stay and an extra camera (our goal image) is never fed. We rebuild input/output features from the dataset,
     put the goal camera LAST (slot order matters: no camera-ID embedding).
  2. Goal image (--rc.goal_source=<camera key>, "none" to disable). Adds `observation.images.goal` to every
     sample: the episode's final frame with p_final (0.5), a random later frame (>= --rc.goal_min_ahead_s ahead)
     with p_later (0.3), dropped with p_drop (0.2). Dropped = zero image + `observation.images.goal_padding_mask`
     False (SmolVLA masks it out of attention, `modeling_smolvla.py:417`); --rc.goal_drop_mode=zero gives a black
     image without the mask key (ACT has no mask input). Final frames are cached per worker as uint8.
     Normalisation stats for the goal key are copied from the source camera (ACT normalises images).
  3. Idle-frame trimmer (--rc.trim_idle, default true). Leading and trailing frames where the state does not move
     (max |state_t - state_{t-1}| over the motion dims <= --rc.idle_eps) are removed from the sampler, keeping
     --rc.idle_margin frames. Pauses inside an episode are kept (gripper dwell is real behaviour). Action chunks of
     kept frames still see the trimmed tail; nothing is re-encoded.
Settings that need no patch, pass them as lerobot flags: --policy.n_action_steps=10 (default 50 executes 50 actions
open loop), --batch_size=64 (CLI default 8), LR schedule: `optim/schedulers.py:146` auto-scales warmup and decay to
--steps when steps < scheduler_decay_steps (30k); to be explicit pass --policy.scheduler_decay_steps=<steps>
--policy.scheduler_warmup_steps=<~3-5 % of steps>.

Self-test without a GPU: python training_patches.py --selftest <dataset_root> [repo_id]
"""
from __future__ import annotations

import copy
import logging
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

GOAL_KEY = "observation.images.goal"
MASK_SUFFIX = "_padding_mask"


@dataclass
class RCConfig:
    reset_features: bool = True
    goal_source: str = "none"  # camera key to take goal frames from, or "none"
    goal_probs: tuple = (0.5, 0.3, 0.2)  # final, later, drop
    goal_drop_mode: str = "mask"  # mask (SmolVLA) | zero (ACT and others)
    goal_min_ahead_s: float = 1.0
    trim_idle: bool = True
    idle_eps: float = 1e-3  # per-frame state change counted as motion (rad or state units)
    idle_margin: int = 2
    idle_dims: list = field(default_factory=list)  # empty = auto (dims named *joint*/*gripper*, else all)
    log: dict = field(default_factory=dict)


RC = RCConfig()


def _bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def parse_rc_args(argv):
    """Pull --rc.* flags out of argv; return the rest for lerobot's own parser."""
    rest = []
    for a in argv:
        if not a.startswith("--rc."):
            rest.append(a)
            continue
        k, _, v = a[5:].partition("=")
        if k in ("reset_features", "trim_idle"):
            setattr(RC, k, _bool(v))
        elif k == "goal_source":
            RC.goal_source = v
        elif k == "goal_probs":
            p = [float(x) for x in v.split(",")]
            assert len(p) == 3 and abs(sum(p) - 1) < 1e-6, "goal_probs needs final,later,drop summing to 1"
            RC.goal_probs = tuple(p)
        elif k == "goal_drop_mode":
            assert v in ("mask", "zero")
            RC.goal_drop_mode = v
        elif k in ("goal_min_ahead_s", "idle_eps"):
            setattr(RC, k, float(v))
        elif k == "idle_margin":
            RC.idle_margin = int(v)
        elif k == "idle_dims":
            RC.idle_dims = [int(x) for x in v.split(",") if x]
        else:
            raise SystemExit(f"unknown flag --rc.{k}")
    return rest


# ---------------------------------------------------------------------------------------------- goal image
class GoalImageMixin:
    """Mixed into the dataset's own class; add_goal_image() returns a copy-by-attributes of the dataset with this
    class in front, so every attribute LeRobot reads stays. (Swapping __class__ in place fails on Python 3.12:
    "object layout differs".)"""

    def _goal_frame(self, ep_idx: int, frame_idx: int, like: torch.Tensor) -> torch.Tensor:
        cache = self.__dict__.setdefault("_goal_cache", {})
        key = (ep_idx, frame_idx)
        if key in cache:
            return cache[key].to(like.dtype).div_(255.0) if like.dtype != torch.uint8 else cache[key].clone()
        reader = self._ensure_reader()
        ts = frame_idx / self.meta.fps
        img = reader._query_videos({self._goal_src: [ts]}, ep_idx)[self._goal_src]
        img = img.reshape(like.shape)
        if self._goal_cache_final and frame_idx == self._ep_last(ep_idx):
            cache[key] = img if img.dtype == torch.uint8 else (img * 255).round().clamp(0, 255).to(torch.uint8)
        return img

    def _ep_last(self, ep_idx: int) -> int:
        return int(self.meta.episodes[ep_idx]["length"]) - 1

    def _add_goal(self, item: dict) -> dict:
        src = item[self._goal_src]
        ep = int(item["episode_index"])
        fi = int(item["frame_index"])
        last = self._ep_last(ep)
        p_final, p_later, _ = self._goal_probs
        u = float(torch.rand(()))
        present = True
        if u < p_final:
            g = self._goal_frame(ep, last, src)
        elif u < p_final + p_later:
            lo = min(last, fi + max(1, int(round(self._goal_min_ahead * self.meta.fps))))
            gi = int(torch.randint(lo, last + 1, ()))
            g = self._goal_frame(ep, gi, src)
        else:
            g = torch.zeros_like(src)
            present = False
        item[GOAL_KEY] = g
        if self._goal_drop_mode == "mask":
            item[GOAL_KEY + MASK_SUFFIX] = torch.tensor(present)
        return item

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return super().__getitem__(idx)
        return self._add_goal(super().__getitem__(idx))

    def __getitems__(self, indices):
        return [self._add_goal(it) for it in super().__getitems__(indices)]


from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


class GoalLeRobotDataset(GoalImageMixin, LeRobotDataset):
    """Module-level so DataLoader workers (spawn context) can unpickle it; a class made with type() at run time
    failed there with "Can't pickle <class '__main__.GoalLeRobotDataset'>" (rehearsal, 27 Nov)."""


def add_goal_image(dataset, src_key, probs=(0.5, 0.3, 0.2), drop_mode="mask", min_ahead_s=1.0, cache_final=True):
    if src_key not in dataset.meta.camera_keys:
        raise ValueError(f"goal source {src_key} not in dataset cameras {dataset.meta.camera_keys}")
    base = dataset.__class__
    if not issubclass(base, GoalImageMixin):
        if base is not LeRobotDataset:
            raise TypeError(f"goal wrapper supports LeRobotDataset only, got {base.__name__}")
        new = object.__new__(GoalLeRobotDataset)
        new.__dict__.update(dataset.__dict__)
        dataset = new
    dataset._goal_src, dataset._goal_probs, dataset._goal_drop_mode = src_key, tuple(probs), drop_mode
    dataset._goal_min_ahead, dataset._goal_cache_final = min_ahead_s, cache_final
    stats = dataset.meta.stats
    if stats is not None and src_key in stats:
        stats[GOAL_KEY] = copy.deepcopy(stats[src_key])
    return dataset


# ---------------------------------------------------------------------------------------------- idle trimmer
def _motion_dims(meta, state_key="observation.state"):
    if RC.idle_dims:
        return RC.idle_dims
    names = meta.features.get(state_key, {}).get("names")
    if isinstance(names, dict):
        names = [n for g in names.values() for n in g]
    if names:
        dims = [i for i, n in enumerate(names) if "joint" in str(n).lower() or "gripper" in str(n).lower()]
        if dims:
            return dims
    return list(range(meta.features[state_key]["shape"][0]))


def compute_idle_trims(dataset, state_key="observation.state", eps=None, margin=None):
    """Return {episode_index: (new_from, new_to)} absolute indices with leading/trailing idle frames removed."""
    eps = RC.idle_eps if eps is None else eps
    margin = RC.idle_margin if margin is None else margin
    tab = dataset.hf_dataset.data  # pyarrow table, no transforms
    ep_col = np.asarray(tab.column("episode_index").to_numpy(zero_copy_only=False)).reshape(-1)
    idx_col = np.asarray(tab.column("index").to_numpy(zero_copy_only=False)).reshape(-1)
    state = np.stack(tab.column(state_key).to_numpy(zero_copy_only=False)).astype(np.float64)
    dims = _motion_dims(dataset.meta, state_key)
    state = state[:, dims]
    trims, total_cut, lead_cut, tail_cut = {}, 0, 0, 0
    for ep in np.unique(ep_col):
        rows = np.flatnonzero(ep_col == ep)
        rows = rows[np.argsort(idx_col[rows])]
        s = state[rows]
        n = len(rows)
        if n < 3:
            continue
        moving = np.zeros(n, dtype=bool)
        moving[1:] = np.abs(np.diff(s, axis=0)).max(axis=1) > eps
        mv = np.flatnonzero(moving)
        if len(mv) == 0:
            continue  # never moves: leave it for the data check to flag
        first = max(0, mv[0] - 1 - margin)  # frame before the first motion is the true start
        last = min(n - 1, mv[-1] + margin)
        if first == 0 and last == n - 1:
            continue
        a0, a1 = int(idx_col[rows[0]]), int(idx_col[rows[-1]]) + 1
        trims[int(ep)] = (a0 + first, a0 + last + 1)
        lead_cut += first
        tail_cut += n - 1 - last
        total_cut += first + (n - 1 - last)
        assert a1 - a0 == n
    RC.log["idle_trim"] = {"episodes_trimmed": len(trims), "frames_cut": int(total_cut), "lead": int(lead_cut),
                           "tail": int(tail_cut), "frames_total": int(len(ep_col)), "dims": dims, "eps": eps}
    logging.info(f"[rc] idle trim: {RC.log['idle_trim']}")
    return trims


def make_trimmed_sampler_cls(base_cls, trims):
    class TrimmedEpisodeAwareSampler(base_cls):
        def __init__(self, dataset_from_indices, dataset_to_indices, *args, **kwargs):
            f, t = list(dataset_from_indices), list(dataset_to_indices)
            for ep, (a, b) in trims.items():
                if ep < len(f):
                    f[ep], t[ep] = a, b
            super().__init__(f, t, *args, **kwargs)

    return TrimmedEpisodeAwareSampler


# ---------------------------------------------------------------------------------------------- features
def reset_policy_features(cfg, ds_meta, rename_map=None, goal_shape=None):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.utils.feature_utils import dataset_to_policy_features

    feats = dataset_to_policy_features(ds_meta.features)
    if rename_map:
        feats = {rename_map.get(k, k): v for k, v in feats.items()}
    out = {k: v for k, v in feats.items() if v.type is FeatureType.ACTION}
    inp = {k: v for k, v in feats.items() if k not in out and v.type is not FeatureType.VISUAL}
    for k, v in feats.items():  # cameras in dataset order, goal last
        if v.type is FeatureType.VISUAL and k != GOAL_KEY:
            inp[k] = v
    if goal_shape is not None:
        inp[GOAL_KEY] = PolicyFeature(type=FeatureType.VISUAL, shape=tuple(goal_shape))
    old = sorted((cfg.input_features or {}).keys())
    cfg.input_features, cfg.output_features = inp, out
    if hasattr(cfg, "empty_cameras"):
        cfg.empty_cameras = 0
    RC.log["features"] = {"before": old, "after": list(inp.keys()), "action": {k: list(v.shape) for k, v in out.items()}}
    logging.info(f"[rc] input features reset: {old} -> {list(inp.keys())}")


# ---------------------------------------------------------------------------------------------- apply
def apply_patches():
    import lerobot.scripts.lerobot_train as lt

    orig_make_ds, orig_make_policy, orig_sampler = lt.make_train_eval_datasets, lt.make_policy, lt.EpisodeAwareSampler
    state = {}

    def make_train_eval_datasets(cfg):
        ds, ev = orig_make_ds(cfg)
        if RC.goal_source != "none":
            ds, ev = [None if d is None else
                      add_goal_image(d, RC.goal_source, RC.goal_probs, RC.goal_drop_mode, RC.goal_min_ahead_s)
                      for d in (ds, ev)]
            feat = ds.meta.features[RC.goal_source]
            shp = feat["shape"]
            state["goal_shape"] = (shp[2], shp[0], shp[1]) if shp[2] in (1, 3) else tuple(shp)
        if RC.trim_idle:
            lt.EpisodeAwareSampler = make_trimmed_sampler_cls(orig_sampler, compute_idle_trims(ds))
        return ds, ev

    def make_policy(cfg, ds_meta=None, rename_map=None, **kw):
        if RC.reset_features and ds_meta is not None and not kw.get("pretrained_path"):
            reset_policy_features(cfg, ds_meta, rename_map, state.get("goal_shape"))
        return orig_make_policy(cfg, ds_meta=ds_meta, rename_map=rename_map, **kw)

    lt.make_train_eval_datasets = make_train_eval_datasets
    lt.make_policy = make_policy
    return lt


def main():
    rest = parse_rc_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + rest
    logging.basicConfig(level=logging.INFO)
    lt = apply_patches()
    print(f"[rc] patches on: {RC}", flush=True)
    lt.main()


# ---------------------------------------------------------------------------------------------- self-test
def _selftest(root, repo_id="rehearsal/local"):
    """CPU check on a real dataset: goal frames, mask, probabilities, trimming, feature reset."""
    import time

    from lerobot.configs import FeatureType
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    ds = LeRobotDataset(repo_id, root=root)
    src = ds.meta.camera_keys[0]
    ds = add_goal_image(ds, src)
    n_ok = 0
    ep0_last = ds._ep_last(0)
    # final-frame goal equals the source camera at the last frame of that episode
    torch.manual_seed(0)
    last_item = ds[int(ds.meta.episodes[0]["dataset_from_index"]) + ep0_last]
    seen = {"final": 0, "later": 0, "drop": 0}
    t0 = time.time()
    for i in range(60):
        it = ds[int(torch.randint(0, len(ds), ()))]
        g, m = it[GOAL_KEY], it[GOAL_KEY + MASK_SUFFIX]
        assert g.shape == it[src].shape, (g.shape, it[src].shape)
        if not bool(m):
            assert float(g.abs().sum()) == 0
            seen["drop"] += 1
        else:
            seen["later" if float((g - ds._goal_frame(int(it["episode_index"]), ds._ep_last(int(it["episode_index"])), g)).abs().max()) > 1e-6 else "final"] += 1
        n_ok += 1
    dt = (time.time() - t0) / 60
    direct = ds._goal_frame(0, ep0_last, last_item[src])
    assert float((direct - last_item[src]).abs().max()) < 2 / 255 + 1e-6, "final-frame goal != source cam at last frame"
    print(f"goal: {n_ok} samples ok, split {seen} (expect ~30/18/12), {dt * 1000:.0f} ms/sample incl. goal decode")
    # batched path
    items = ds.__getitems__([0, 1, 2])
    assert all(GOAL_KEY in x for x in items)
    # trimming
    trims = compute_idle_trims(ds)
    s = make_trimmed_sampler_cls(EpisodeAwareSampler, trims)(
        ds.meta.episodes["dataset_from_index"], ds.meta.episodes["dataset_to_index"], shuffle=False)
    print(f"trim: {RC.log['idle_trim']}; sampler frames {len(s)} of {len(ds)}")
    assert len(s) == len(ds) - RC.log["idle_trim"]["frames_cut"]
    # feature reset on a smolvla_base-like config
    cfg = SmolVLAConfig()
    from lerobot.configs import PolicyFeature
    cfg.input_features = {f"observation.images.camera{i}": PolicyFeature(FeatureType.VISUAL, (3, 256, 256)) for i in (1, 2, 3)}
    shp = ds.meta.features[src]["shape"]
    reset_policy_features(cfg, ds.meta, goal_shape=(shp[2], shp[0], shp[1]))
    keys = list(cfg.input_features)
    assert keys[-1] == GOAL_KEY and "observation.state" in keys, keys
    print(f"features: {RC.log['features']}")
    print("training_patches self-test: PASS")


if __name__ == "__main__":
    # Re-import under the module name so pickled classes resolve as training_patches.X in spawned workers.
    import training_patches as _tp

    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        logging.basicConfig(level=logging.INFO)
        _tp._selftest(*sys.argv[2:])
    else:
        _tp.main()
