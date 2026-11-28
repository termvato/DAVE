"""Real textures for the view outside the windows (venue/exterior.js), from LiDAR capture 2's posed colour frames.

Three layers, each a mosaic of capture 2 frames reprojected with their poses (so world verticals stay vertical):
  floor  terrace floor tile, rectified from one frame (exterior.js repeats it in phase with the real grout grid)
  board  vertical layer standing on the polyline BOARD (plan view) up to the parapet cap: terrace furniture,
         planters, parapet as seen from the room
  city   cylinder of radius CITY_R about the origin above the parapet cap: London skyline (sky made transparent)
Per texel: the most central view among frames whose ray to the point clears a window opening on both faces of the
wall (inner and outer faces), is not flagged by the people masks, and has no interior object in front (LiDAR depth beyond the wall).
Frames: capture 2 frames 416..689 every 3 (camera within 1.5 m of the windows, sharp, neutral white balance; the
early and late frames read blue), Laplacian sharpness >= 800.

    cd photoreal/lidar && uv run ../remote.py run exterior_bake.py bake 0.01 ../web/src/venue/common.js   # raw layers -> tmp/exterior/raw (names common.js so it ships)
    cd photoreal && uv run python exterior_bake.py finish                        # -> web/assets/venue/real/exterior
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
CAP2 = REPO / "capture/lidar/cap2"
RAW = REPO / "tmp/exterior/raw"
OUT = REPO / "photoreal/web/assets/venue/real/exterior"
def room_constants():
    """ROOM fields (wallX, wallT, sill, head, windows) and METRIC_FLOOR read from web/src/venue/common.js, the shell
    module's measurements of record."""
    js = (REPO / "photoreal/web/src/venue/common.js").read_text()
    num = lambda k: float(re.search(rf"\b{k}:\s*(-?[\d.]+)", js).group(1))
    floor = float(re.search(r"METRIC_FLOOR\s*=\s*(-?[\d.]+)", js).group(1))
    wins = re.search(r"windows:\s*\[((?:\s*\[[^\]]*\]\s*,?)+)\s*\]", js).group(1)
    windows = [(float(a), float(b)) for a, b in re.findall(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", wins)]
    return num("wallX"), num("wallT"), floor, windows, floor + num("sill"), floor + num("head")


WALL_X, WALL_T, FLOOR, WINDOWS, SILL, HEAD = room_constants()
# Terrace, measured on capture 2 (tmp/exterior/scripts/grid_overlay.py, probe.py, floor-plane and plane-sweep bakes):
FLOOR_Z = -0.738    # terrace floor = room floor: median z of 49 867 LiDAR points beyond the glass (conf >= 1)
BOARD_X = -5.4      # far edge of the old floor bake grid (raw floor.png, kept for the frame statistics)
# Board polyline (y, x) in plan view, at the depth of what stands there: dining set y < -3.8 (table x -4.0..-5.0;
# at -4.5 the mosaic doubled the table, -5.0 keeps one;
# judge-round-3 pair 4: nearer than the lounge), lounge set y -3.0..2.3 (front legs x -4.85..-5.1, backs -6.0:
# floor-plane bakes of frames 446/620), curved planter with LED strip y > 2.8 (plane sweep at 0.73 m:
# its front x -4.4..-3.8 at y 1.6..3.1, taken a little behind for its top).
BOARD = [(-14.0, -5.0), (-3.8, -5.0), (-3.0, -5.3), (2.3, -5.3), (2.8, -5.0), (16.0, -5.0)]
CAP_X, CAP_Z = -6.4, 0.52  # parapet: planter front x -6.3..-6.4 (frames 600, 440 floor grid); cap 1.25 m above the floor (plane sweep)
CITY_R, CITY_Z0 = 200.0, 0.8
CITY_AZ, CITY_EL, CITY_STEP = (250.0, 110.0), (40.0, -8.0), 0.05  # degrees: columns azimuth, rows elevation from (0, 0, CITY_Z0)
Y0, Y1 = -6.5, 7.6
CITY_TOP = 14.0  # deg: top of the skyline layer (city.png); the sky photo (sky.jpg) spans all of CITY_EL
FRAMES = set(range(416, 690, 3))  # 380..415 read blue through the glass; 690+ blurred (tmp/exterior/scripts/frame_cast.py)
MAIN = {446, 620, 644, 656, 677}  # sharpness 2700..3900, neutral colour (tmp/exterior/scripts/frame_cast.py)
RES = 0.01  # m per texel of the floor and board layers (bake argument)


def through_window(C, X, margin=0.07):
    ok = np.ones(len(X), bool)
    for wx in (WALL_X, WALL_X - WALL_T):
        t = (wx - C[0]) / (X[:, 0] - C[0])
        y = C[1] + t * (X[:, 1] - C[1])
        z = C[2] + t * (X[:, 2] - C[2])
        inside = np.zeros(len(X), bool)
        for a, b in WINDOWS:
            inside |= (y > a + margin) & (y < b - margin)
        ok &= inside & (z > SILL + margin) & (z < HEAD - margin) & (t > 0) & (t < 1)
    return ok


def above_cap(C, X):
    t = (CAP_X - C[0]) / (X[:, 0] - C[0])
    return C[2] + t * (X[:, 2] - C[2]) > CAP_Z


def bake(X, extra=None, min_sharp=800.0):
    import cv2
    cams = json.loads((CAP2 / "out_metric/scan_cameras_world.json").read_text())
    masks = np.load(CAP2 / "out_metric/people_masks.npz")
    mask_of = dict(zip(masks["frames"].tolist(), masks["masks"]))
    cap = cv2.VideoCapture(str(CAP2 / "257f4ff57c/rgb.mp4"))
    n = len(X)
    best_s = np.full(n, -np.inf, np.float32)
    best_c = np.zeros((n, 3), np.uint8)
    best_k = np.full(n, -1, np.int32)
    for k, f in enumerate(cams["frames"]):
        if k not in FRAMES:
            if not cap.grab():
                break
            continue
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"capture 2 frame {k} unreadable")
        sharp = cv2.Laplacian(cv2.cvtColor(cv2.resize(bgr, (480, 360)), cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
        if sharp < min_sharp:
            continue
        depth = cv2.imread(str(CAP2 / f"257f4ff57c/depth/{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        M = np.asarray(f["cam_to_world_opencv"])
        C = M[:3, 3]
        Pc = (X - C) @ M[:3, :3]
        z = Pc[:, 2]
        front = z > 0.2
        u = f["fx"] * Pc[:, 0] / np.where(front, z, 1) + f["cx"]
        v = f["fy"] * Pc[:, 1] / np.where(front, z, 1) + f["cy"]
        ii = np.nonzero(front & (u >= 8) & (u < 1911) & (v >= 8) & (v < 1431))[0]
        ii = ii[through_window(C, X[ii])]
        if extra is not None:
            ii = ii[extra(C, X[ii])]
        du, dv = (u[ii] * 256 / 1920).astype(int), (v[ii] * 192 / 1440).astype(int)
        if k in mask_of:
            keep = ~mask_of[k][dv, du]
            ii, du, dv = ii[keep], du[keep], dv[keep]
        d = depth[dv, du]
        wall_z = z[ii] * (WALL_X - C[0]) / (X[ii, 0] - C[0])
        ii = ii[(d == 0) | (d > wall_z + 0.15)]
        # Most central view wins (sharpest, least distorted); five well exposed, sharp frames covering all the
        # windows win wherever they see the texel, so the mosaic has few seams; the others only fill gaps.
        s = -np.hypot((u[ii] - f["cx"]) / 960, (v[ii] - f["cy"]) / 720) + (0.6 if k in MAIN else 0.0)
        better = s > best_s[ii]
        jj = ii[better]
        best_s[jj] = s[better]
        best_c[jj] = bgr[v[jj].astype(int), u[jj].astype(int)][:, ::-1]
        best_k[jj] = k
    out = np.zeros((n, 4), np.uint8)
    out[:, :3] = best_c
    out[best_k >= 0, 3] = 255
    return out, best_k


def grids(res):
    xs = np.arange(BOARD_X, WALL_X - WALL_T, res)
    ys = np.arange(Y0, Y1, res)
    gy, gx = np.meshgrid(ys, xs)  # rows: far (BOARD_X) first
    floor = np.stack([gx, gy, np.full_like(gx, FLOOR_Z)], -1)
    zs = np.arange(CAP_Z, FLOOR_Z, -res)
    gy2, gz = np.meshgrid(ys, zs)  # rows: cap first
    by, bx = np.array(BOARD).T
    board = np.stack([np.interp(gy2, by, bx), gy2, gz], -1)
    th = np.radians(np.arange(CITY_AZ[0], CITY_AZ[1], -CITY_STEP))
    el = np.radians(np.arange(CITY_EL[0], CITY_EL[1], -CITY_STEP))
    gt, ge = np.meshgrid(th, el)
    city = np.stack([CITY_R * np.cos(gt), CITY_R * np.sin(gt), CITY_Z0 + CITY_R * np.tan(ge)], -1)
    return {"floor": floor, "board": board, "city": city}


# One real floor tile row, rectified from a single frame (no mosaic seams or ghosts): capture 2 frame 620, granite
# tiles 0.31 m (y) x 0.635 m (x), stack bond; grout lines measured on that rectification at y -2.25, -1.94, -1.63,
# -1.315, -1.01 and x -4.05, -3.415 (tmp/exterior/scripts/single_floor.py).
TILE_FRAME, TILE_X, TILE_Y, TILE_RES = 620, (-4.05, -3.415), (-2.25, -1.01), 0.0025


def run_bake(res):
    global FRAMES, MAIN
    RAW.mkdir(parents=True, exist_ok=True)
    keep = FRAMES, MAIN
    FRAMES, MAIN = {TILE_FRAME}, set()
    xs = np.arange(TILE_X[0], TILE_X[1], TILE_RES)
    ys = np.arange(TILE_Y[0], TILE_Y[1], TILE_RES)
    gy, gx = np.meshgrid(ys, xs)
    out, _ = bake(np.stack([gx, gy, np.full_like(gx, FLOOR_Z)], -1).reshape(-1, 3), min_sharp=0)
    if not (out[:, 3] > 0).all():
        raise ValueError(f"tile patch not fully seen in frame {TILE_FRAME}")
    Image.fromarray(out.reshape(*gx.shape, 4)[..., :3]).save(RAW / "floor_tile.png")
    FRAMES, MAIN = keep
    for name, P in grids(res).items():
        out, k = bake(P.reshape(-1, 3), extra=above_cap if name == "city" else None)
        Image.fromarray(out.reshape(*P.shape[:2], 4)).save(RAW / f"{name}.png")
        np.save(RAW / f"{name}_frame.npy", k.reshape(P.shape[:2]))
        print(name, P.shape[:2], f"{np.mean(out[:, 3] > 0):.0%} covered")


def fill_holes(img, alpha):
    """Fill uncovered texels (outside every view through the windows) by inpainting from their neighbours."""
    import cv2
    hole = (alpha == 0).astype(np.uint8)
    return cv2.inpaint(img, hole, 5, cv2.INPAINT_TELEA)


def sky_alpha(rgb, cov):
    """Opaque on the city, transparent on the sky: per column the sky runs down from the top while pixels stay
    bright and unsaturated; nothing built rises above 36 % of the rows (tallest tower). In the bare tree (left of
    the panorama) sky shows through its branches pixel by pixel."""
    from scipy import ndimage
    H, W = cov.shape
    f = rgb.astype(np.float32) / 255
    lum = f @ np.array([0.2126, 0.7152, 0.0722])
    sat = (f.max(-1) - f.min(-1)) / np.maximum(f.max(-1), 1e-3)
    gy = np.abs(ndimage.sobel(ndimage.gaussian_filter(lum, 1), 0))
    skyish = ndimage.binary_opening((lum > 0.55) & (sat < 0.3) & (gy < 0.12), np.ones((2, 1)))
    # warm glare of the room's lights on the glass reads bright and slightly saturated: sky above the skyline band
    skyish |= (lum > 0.7) & (np.arange(H)[:, None] < int(round((CITY_EL[0] - 2.0) / CITY_STEP)))
    raw = skyish.copy()
    skyish = ndimage.binary_closing(skyish, np.ones((5, 1)))
    row = lambda el: int(round((CITY_EL[0] - el) / CITY_STEP))
    skyish[: row(6.0)] = True  # nothing built rises above ~6 deg here (tallest tower)
    line = np.array([np.argmax(~(skyish[:, c] | ~cov[:, c])) if (~(skyish[:, c] | ~cov[:, c])).any() else H for c in range(W)])
    line = ndimage.median_filter(line, 5)
    rows = np.arange(H)[:, None]
    sky = rows < line[None, :]
    tree = slice(int(W * 0.035), int(W * 0.155))
    sky[:, tree] = raw[:, tree] & (rows < np.median(line) + 10)
    alpha = np.where(cov & ~sky, 255.0, 0.0)
    return ndimage.gaussian_filter(alpha, 0.7).clip(0, 255).astype(np.uint8)


def sky_photo(rgb, sky, valid):
    """Sky dome texture (equirectangular: azimuth 0..360 deg left to right, elevation 90 (top) .. -10 deg): the real
    sky's colour against elevation, from capture 2's sky pixels behind the skyline after removing the room's LED
    strips and warm lamps reflected in the glass (thin bright lines over the local sky level, warm glare); the
    photo's own cloud pattern is too broken by those reflections to keep, so a soft cloud texture (fractal noise,
    +-9 %, not from a photo) gives the overcast some structure. Normalised to a neutral mean of 0.5 (linear) so
    exterior.js tints it for the time of day."""
    from scipy import ndimage
    f = rgb.astype(np.float32) / 255
    lum = f @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    level = ndimage.median_filter(lum, size=(41, 9))
    stripe = (lum - level > 0.035) | (f[..., 0] - f[..., 2] > 0.02)
    good = sky & ~ndimage.binary_dilation(stripe, np.ones((7, 7)))
    good[:, : valid.start] = False
    good[:, valid.stop:] = False
    lin = f ** 2.2
    n = good.sum(1)
    prof = np.where(n[:, None] > 50, (lin * good[..., None]).sum(1) / np.maximum(n, 1)[:, None], np.nan)
    els = CITY_EL[0] - CITY_STEP * np.arange(len(prof))
    ok = ~np.isnan(prof[:, 0]) & (els >= 3.0)  # below 3 deg the glass's warm glare dominates
    print(f"sky profile: elevations {els[ok].min():.1f}..{els[ok].max():.1f} deg from {good.sum()} real sky pixels")
    DW, DH = 1440, 400  # 0.25 deg texels
    el = 90 - 100 * (np.arange(DH) + 0.5) / DH
    # Colour: the mean of the real sky pixels at 3..27 deg (lower ones carry the glass's warm glare). Brightness
    # against elevation: an overcast sky's, brighter at the horizon (x 1.15) than at the zenith (x 0.85).
    mean_col = np.nanmean(prof[ok], 0)
    shape = 0.85 + 0.30 * np.exp(-np.clip(el, 0, None) / 12.0)
    col = mean_col[None, :] * shape[:, None]
    rng = np.random.default_rng(7)
    noise = sum(ndimage.gaussian_filter(rng.standard_normal((DH, DW)), s, mode="wrap") * s for s in (6, 16, 40, 80))
    noise = noise / noise.std() * 0.09
    dome = col[:, None, :] * (1 + noise[..., None])
    mean = col.mean(0)
    dome = dome / mean * 0.5
    Image.fromarray((np.clip(dome, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save(OUT / "sky_dome.jpg", quality=92)
    print("sky mean linear rgb", mean_col.round(4))


def floor_seen_through(rgb, k, res):
    """Alpha for the board: 0 where its texel shows the terrace floor behind it. For each texel, the ray from its
    source frame's camera through the texel hits the floor plane beyond the board; if the texel's colour (5 x 5
    mean) matches the real tile texture there (floor_tile.png in phase with the grout grid) within 28 levels per
    channel, in the board's lowest 0.4 m, the texel is floor, drawn by the floor layer instead (no seam, no ghost of the floor in the board)."""
    from scipy import ndimage
    cams = json.loads((CAP2 / "out_metric/scan_cameras_world.json").read_text())
    H, W = k.shape
    P = grids(res)["board"]
    tile = np.asarray(Image.open(RAW / "floor_tile.png")).astype(np.float32)
    tile = np.asarray(Image.fromarray(tile.astype(np.uint8)).resize(
        (int(round((TILE_Y[1] - TILE_Y[0]) / 0.0025)), int(round((TILE_X[1] - TILE_X[0]) / 0.0025))))).astype(np.float32)
    tile = ndimage.uniform_filter(tile, (21, 21, 1), mode="wrap")  # 5 cm mean: speckle-free tile colour
    th, tw = tile.shape[:2]
    pred = np.zeros((H, W, 3), np.float32)
    for f in np.unique(k[k >= 0]):
        m = k == f
        C = np.asarray(cams["frames"][int(f)]["cam_to_world_opencv"])[:3, 3]
        X = P[m]
        t = (FLOOR_Z - C[2]) / (X[:, 2] - C[2])
        hit = C + t[:, None] * (X - C)
        r = np.floor((hit[:, 0] - TILE_X[0]) / 0.0025).astype(int) % th
        c = np.floor((hit[:, 1] - TILE_Y[0]) / 0.0025).astype(int) % tw
        pred[m] = np.where((t > 1)[:, None], tile[r, c], -1000)   # only floor beyond the board counts
    mean = ndimage.uniform_filter(rgb.astype(np.float32), (5, 5, 1))
    low = (P[..., 2] < FLOOR_Z + 0.4)  # the floor shows only under and between the furniture
    floorlike = (np.abs(mean - pred) < 28).all(-1) & low
    floorlike = ndimage.binary_opening(floorlike, np.ones((3, 3)))
    alpha = np.where(floorlike, 0, 255).astype(np.uint8)
    print(f"board: {floorlike.mean():.0%} of texels show the floor behind")
    return alpha


def finish():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in ("floor", "board", "city"):
        im = np.asarray(Image.open(RAW / f"{name}.png"))
        k = np.load(RAW / f"{name}_frame.npy")
        rgb, cov = im[..., :3].copy(), im[..., 3] > 0
        if name == "city":
            alpha = sky_alpha(rgb, cov)
            H, W = cov.shape
            valid = slice(int(W * 0.035), int(W * 0.78))  # outside: window frames and interior walls at grazing angles
            alpha[:, : valid.start] = 0
            alpha[:, valid.stop:] = 0
            for c in range(W):  # below the lowest seen row (behind the parapet): extend the column downwards
                rr = np.nonzero(cov[:, c])[0]
                if len(rr):
                    rgb[rr[-1] + 1:, c] = rgb[rr[-1], c]
                    alpha[rr[-1] + 1:, c] = 255
            for c in list(range(valid.start)) + list(range(valid.stop, W)):  # repeat the valid strip sideways
                src = valid.start + (c - valid.start) % (valid.stop - valid.start)
                rgb[:, c], alpha[:, c] = rgb[:, src], alpha[:, src]
            sky_photo(rgb, cov & (alpha < 128), valid)
            top = int(round((CITY_EL[0] - CITY_TOP) / CITY_STEP))  # the skyline layer keeps elevations <= CITY_TOP
            out = np.dstack([rgb, alpha])[top:]
            Image.fromarray(out, "RGBA").save(OUT / "city.png")
        elif name == "floor":
            # Not shipped: the mosaic floor carries every piece of furniture as a long smear that ghosts from other
            # viewpoints. exterior.js repeats the single-frame tile row (floor_tile.png) instead.
            out = rgb
        else:
            # Board columns past y 3.6 (beyond: window mullions, then no views): repeat the planter run
            # y 2.3..3.6 sideways.
            a, b = int(round((2.3 - Y0) / RES)), int(round((3.6 - Y0) / RES))
            for c in range(b, cov.shape[1]):
                rgb[:, c] = rgb[:, a + (c - b) % (b - a)]
                cov[:, c] = cov[:, a + (c - b) % (b - a)]
            out = fill_holes(rgb, np.where(cov, 255, 0).astype(np.uint8))
            kk = k.copy()
            for c in range(b, cov.shape[1]):
                kk[:, c] = k[:, a + (c - b) % (b - a)]
            alpha = floor_seen_through(out, kk, res=RES)
            Image.fromarray(np.dstack([out, alpha]), "RGBA").save(OUT / "board.png")
        u, c = np.unique(k[k >= 0], return_counts=True)
        o = np.argsort(-c)
        sources[name] = {"capture": "capture/lidar/cap2/257f4ff57c (rgb.mp4, scan_cameras_world.json)",
                         "frames_share": {int(a): round(float(b), 3) for a, b in zip(u[o], c[o] / c.sum()) if b >= 0.005},
                         "covered": round(float(cov.mean()), 3)}
        print(name, out.shape, sources[name]["frames_share"])
    import shutil
    shutil.copy(RAW / "floor_tile.png", OUT / "floor_tile.png")
    geo = {"floor_tile": {"z": FLOOR_Z, "x": TILE_X, "y": TILE_Y, "frame": TILE_FRAME, "rows": "x ascending"},
           "board": {"polyline_yx": BOARD, "z": [FLOOR_Z, CAP_Z], "y": [Y0, Y1], "rows": "cap first"},
           "parapet": {"x": CAP_X, "cap_z": CAP_Z},
           "city": {"radius": CITY_R, "z0": CITY_Z0, "azimuth_deg": CITY_AZ, "elevation_deg": [CITY_TOP, CITY_EL[1]]},
           "sky": {"azimuth_deg": CITY_AZ, "elevation_deg": CITY_EL, "seen_from": [0, 0, CITY_Z0]}}
    (OUT / "sources.json").write_text(json.dumps({"method": __doc__.split("\n\n")[0], "layers": geo, "sources": sources}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "bake":
        run_bake(float(sys.argv[2]))
    elif sys.argv[1] == "finish":
        finish()
    else:
        raise SystemExit(__doc__)
