"""Scene-consistent image augmentation for multi-camera + goal-image policies (Reality Check hackathon).

The event varies lighting, materials and camera poses per run. Two kinds of change, kept apart:
  * LIGHTING / COLOUR is a property of the scene, so one draw per episode is applied to EVERY view and to the goal
    image (brightness, contrast, saturation, colour temperature, gamma). A different draw per view would teach the
    policy that the goal image and the cameras show different rooms.
  * CAMERA POSE is a property of each camera, so each view gets its own small shift / zoom / rotation, constant over
    the episode (a camera does not jiggle between frames). The goal image gets the draw of the camera it was taken
    from, if that is known (goal_from=...), else its own.
Per-frame sensor noise is drawn fresh for every frame.

Use: aug = EpisodeAug(seed, keys=["wrist", "left", "right", "goal"], goal_from="left")
     out = aug(frames)          # frames: {key: float tensor [..., 3, H, W] in 0..1}; same draw until aug.resample()
Self-test: python augment.py
"""
import math

import torch
import torch.nn.functional as F


class EpisodeAug:
    def __init__(self, seed, keys, goal_key="goal", goal_from=None, strength=1.0,
                 max_shift=0.06, max_zoom=0.08, max_rot_deg=4.0, noise_std=0.01):
        self.g = torch.Generator().manual_seed(int(seed))
        self.keys, self.goal_key, self.goal_from, self.s = list(keys), goal_key, goal_from, strength
        self.max_shift, self.max_zoom, self.max_rot, self.noise_std = max_shift, max_zoom, max_rot_deg, noise_std
        self.resample()

    def _u(self, lo, hi):
        return lo + (hi - lo) * torch.rand((), generator=self.g).item()

    def resample(self):
        """New episode: one lighting draw for the scene, one camera draw per view."""
        s = self.s
        self.light = dict(brightness=self._u(1 - 0.3 * s, 1 + 0.3 * s), contrast=self._u(1 - 0.25 * s, 1 + 0.25 * s),
                          saturation=self._u(1 - 0.3 * s, 1 + 0.3 * s), gamma=self._u(1 - 0.2 * s, 1 + 0.2 * s),
                          temp=self._u(-0.08 * s, 0.08 * s))  # + warms (more red, less blue)
        self.cam = {}
        for k in self.keys:
            self.cam[k] = dict(tx=self._u(-self.max_shift, self.max_shift) * s,
                               ty=self._u(-self.max_shift, self.max_shift) * s,
                               zoom=1 + self._u(-self.max_zoom, self.max_zoom) * s,
                               rot=math.radians(self._u(-self.max_rot, self.max_rot) * s))
        if self.goal_from and self.goal_key in self.cam and self.goal_from in self.cam:
            self.cam[self.goal_key] = self.cam[self.goal_from]

    def _lighting(self, x):
        L = self.light
        x = x.clamp(0, 1) ** L["gamma"]
        x = x * L["brightness"]
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = (x - mean) * L["contrast"] + mean
        grey = x.mean(dim=-3, keepdim=True)
        x = (x - grey) * L["saturation"] + grey
        gain = torch.tensor([1 + L["temp"], 1.0, 1 - L["temp"]], dtype=x.dtype, device=x.device).view(3, 1, 1)
        return (x * gain).clamp(0, 1)

    def _camera(self, x, c):
        lead = x.shape[:-3]
        x4 = x.reshape(-1, *x.shape[-3:])
        cos, sin = math.cos(c["rot"]) / c["zoom"], math.sin(c["rot"]) / c["zoom"]
        theta = torch.tensor([[cos, -sin, c["tx"] * 2], [sin, cos, c["ty"] * 2]], dtype=x.dtype, device=x.device)
        grid = F.affine_grid(theta.expand(x4.shape[0], 2, 3), x4.shape, align_corners=False)
        out = F.grid_sample(x4, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return out.reshape(*lead, *x.shape[-3:])

    def __call__(self, frames):
        out = {}
        for k, x in frames.items():
            if k not in self.cam:
                out[k] = x
                continue
            y = self._camera(self._lighting(x), self.cam[k])
            if self.noise_std and k != self.goal_key:
                y = (y + self.noise_std * self.s * torch.randn(y.shape, generator=self.g).to(y)).clamp(0, 1)
            out[k] = y
        return out


def _selftest():
    torch.manual_seed(0)
    keys = ["wrist", "left", "right", "goal"]
    frames = {k: torch.rand(5, 3, 96, 128) for k in keys}  # 5 frames of one episode
    frames["goal"] = frames["goal"][:1].expand(5, -1, -1, -1).clone()  # goal image repeated on every frame
    aug = EpisodeAug(seed=1, keys=keys, goal_from="left", noise_std=0.0)
    a, b = aug(frames), aug(frames)
    for k in keys:  # same draw within an episode
        assert torch.equal(a[k], b[k]), k
        assert a[k].shape == frames[k].shape and 0 <= a[k].min() and a[k].max() <= 1
    assert torch.allclose(a["goal"][0], a["goal"][4])  # goal stays identical across frames
    # lighting is shared: a flat grey image comes out the same colour in every view
    flat = {k: torch.full((1, 3, 32, 32), 0.5) for k in keys}
    f = aug(flat)
    cols = torch.stack([f[k].mean(dim=(0, 2, 3)) for k in keys])
    assert torch.allclose(cols, cols[0].expand_as(cols), atol=1e-5), cols
    # cameras differ between views, goal follows its source camera
    assert aug.cam["wrist"] != aug.cam["right"] and aug.cam["goal"] is aug.cam["left"]
    old = dict(aug.light)
    aug.resample()
    assert aug.light != old  # new episode, new lighting
    # strength 0 is the identity (up to resampling error)
    ident = EpisodeAug(seed=2, keys=keys, strength=0.0, noise_std=0.0)(frames)
    assert torch.allclose(ident["left"], frames["left"], atol=1e-4)
    print("augment.py self-test: 6 checks passed")


if __name__ == "__main__":
    _selftest()
