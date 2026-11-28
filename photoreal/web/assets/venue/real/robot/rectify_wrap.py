"""Unwrap the front half of the purple wrap on the upper arm tube from venue video frame t=21 s (1080x1920),
resampled per circumference angle (cylinder), axis along the output's x."""
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
im = np.asarray(Image.open('../tmp/robot/video/f_21.png').convert('RGB'), float)
off = np.array([200, 380])
top, bot = np.array([615, 170]) + off, np.array([482, 500]) + off  # tube axis centre points (crop grid read)
ax = (bot - top) / np.linalg.norm(bot - top); perp = np.array([ax[1], -ax[0]])
R = 55.0  # projected tube radius, px
s = np.arange(-60, 430)                     # along the axis from `top`
th = np.radians(np.linspace(-70, 70, 160))  # circumference angle, 0 facing the phone
S, T = np.meshgrid(s, th)
P = top[None, None] + S[..., None] * ax + (R * np.sin(T))[..., None] * perp
out = np.stack([map_coordinates(im[..., c], [P[..., 1], P[..., 0]], order=1) for c in range(3)], -1)
Image.fromarray(out.clip(0, 255).astype(np.uint8)).save('../tmp/robot/video/wrap_unwrapped.png')
print(out.shape)
