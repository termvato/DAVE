"""Whistle wrap texture from the unwrapped venue video frame (t = 21 s, upper arm tube).
Output: 2048 x 512, columns = angle around the tube (0..360 deg), rows = along the tube, row 0 = the narrow
(elbow or wrist) end where the logo sits. Text pixels: real white; rest: real purple (medians of the patch).
The patch is placed twice, 180 deg apart (the far side is not visible in any frame: inference)."""
import json
import numpy as np
from PIL import Image, ImageFilter
u = np.asarray(Image.open('../tmp/robot/video/wrap_unwrapped.png').convert('RGB'), float)[::-1]  # rows: letter top first
x0, x1 = 60, 480                     # wrap ends along the axis (black rings), unwrapped columns
p = u[:, x0:x1]
lum = p.mean(2); sat = p.max(2) - p.min(2)
from scipy.ndimage import median_filter
local = median_filter(lum, size=41)
text = (lum - local > 18) & (sat < 70)
box = np.zeros_like(text); box[52:142, 40:372] = True  # logo + text extent read from wrap_lum.png
text &= box
cable = lum < 70
purple = np.median(p[~text & ~cable & (sat > 40)], 0)
white = np.median(p[text], 0)
print('purple', purple.round(), 'white', white.round(), 'text px', text.sum())
H, W = 512, 2048
rows_deg = 140 / 160                 # unwrap: 160 rows over -70..70 deg
mask = np.zeros((H, W))
t = Image.fromarray((text * 255).astype(np.uint8)).resize((H, int(160 * rows_deg * W / 360)), Image.BILINEAR)  # (along, angle)
t = np.asarray(t.filter(ImageFilter.GaussianBlur(0.6)), float).T / 255   # (angle rows, along cols) -> transpose
t = np.asarray(Image.fromarray((text * 255).astype(np.uint8)).resize((H, int(160 * rows_deg * W / 360)), Image.BILINEAR), float) / 255
# t: rows = angle (letter top first), cols = along the axis from the narrow end
ta = t[::-1].T                       # rows = along, cols = angle increasing toward the letter top
import sys
FOREARM_ORDER = sys.argv[1] if len(sys.argv) > 1 else 'to'  # user, 28 Nov (real arm): both forearm prints turned 180 deg from 'ot'  # o: video orientation, t: turned; first print, second
tr = ta[::-1, ::-1]  # the print turned 180 deg (user, 28 Nov): logo at the wide end, reading toward the narrow end
def compose(first, second):  # two prints 180 deg apart around the tube
    m = np.zeros((H, W))
    for c0, pr in ((W // 4 - ta.shape[1] // 2, first), (3 * W // 4 - ta.shape[1] // 2, second)):
        m[:, c0:c0 + pr.shape[1]] = np.maximum(m[:, c0:c0 + pr.shape[1]], pr)
    return m
# Upper arm: both prints turned (user: fine as is). Forearm: the two sides of the real sleeve differ (venue video
# t = 19 s, from the front: logo at the wrist end, reading toward the elbow; capture 1 frames 600 and 640, from
# behind: text ending at the wrist end, logo toward the elbow), so one print keeps the video's orientation.
# Forearm: a print turned in its own plane keeps its place around the tube (the text is off centre in its
# window, so a plain flip would also move it about 30 deg round the tube).
cols = np.arange(ta.shape[1])
shift = int(round((ta.sum(0) @ cols) / ta.sum() - (tr.sum(0) @ cols) / tr.sum()))
tr_c = np.roll(tr, shift, axis=1)
FOREARM = [ta if ch == 'o' else tr_c for ch in FOREARM_ORDER]
masks = {'whistle_wrap.png': compose(tr, tr), 'whistle_wrap_forearm.png': compose(FOREARM[0], FOREARM[1])}
# Albedo for the policy cameras: purple scaled so the render's wrap matches the real left camera frame 0
# (111, 98, 124); the text kept near white as it reads in the video (judge round 3: text too faint).
P_ALB = np.array([62, 54, 78.])
# Text: near-white print (user, 28 Nov: whiter). Video text 95th percentile, printed below, is near neutral white.
print('video text p95', np.percentile(p[text], 95, axis=0).round())
W_ALB = np.array([232, 232, 236.])
# Turned 45 deg around the tube: the real left camera frames 0 and 10 see plain purple on the upper arm.
out = '../photoreal/web/assets/venue/real/robot/'
for name, mask in masks.items():
    mask = np.roll(mask, W // 8, axis=1)
    img = P_ALB[None, None] * (1 - mask[..., None]) + W_ALB[None, None] * mask[..., None]
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out + name)
json.dump({'source': 'capture/video/robotics_hackathon.mp4 t=21.0 s, upper arm tube, unwrapped by tmp/robot/rectify_wrap.py',
           'purple_rgb': purple.round(1).tolist(), 'white_rgb': white.round(1).tolist(),
           'albedo_purple_rgb': [62, 54, 78], 'albedo_text_rgb': [232, 232, 236], 'rotation': 'print turned 180 deg (user feedback 28 Nov)', 'forearm': 'whistle_wrap_forearm.png: one print as in the video (logo at the narrow, wrist end), the other turned 180 deg (capture 1 frames 600, 640)', 'layout': 'columns 0..360 deg around the tube, rows along it from the narrow end; logo + Whistle twice, 180 deg apart (far side unseen: inference)'},
          open(out + 'whistle_wrap.json', 'w'), indent=1)
