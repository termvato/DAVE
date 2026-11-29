"""Locate changes in the segmented material between two static-camera frames at episode start."""

import cv2
import numpy as np
from rcpolicy.perception import part_mask


def components(m, lower=12, upper=4500):
    count, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype("uint8"), connectivity=8)
    for n in range(1, count):
        area = int(stats[n, cv2.CC_STAT_AREA])
        if lower <= area <= upper:
            yield lab == n, area


def residual(rgb, support):
    removed = []
    added = []
    bolts = []
    kernel = np.ones((3, 3), np.uint8)
    for cam, (a, b) in rgb.items():
        m0 = part_mask(a).astype(bool)
        m1 = part_mask(b).astype(bool)
        changed = np.max(np.abs(a.astype("int16") - b.astype("int16")), axis=-1) > 20
        disappeared = changed & m0 & ~m1
        appeared = changed & m1 & ~m0
        for maskset, changes, options in [(m0, disappeared, removed), (m1, appeared, added)]:
            # Join the narrow gaps that lighting leaves in a bolt silhouette.
            full = cv2.morphologyEx(maskset.astype("uint8"), cv2.MORPH_CLOSE, kernel)
            for mask, area in components(full):
                matched = np.count_nonzero(mask & changes)
                fraction = matched / area
                if matched < 12 or fraction < 0.15:
                    continue
                score = matched**0.65 * fraction
                options.append((score, area, cam, mask))
        if support:
            bright = cv2.morphologyEx(m0.astype("uint8"), cv2.MORPH_CLOSE, kernel)
            for mask, area in components(bright, 50):
                near = cv2.dilate(mask.astype("uint8"), np.ones((15, 15), np.uint8)).astype(bool)
                arrival = np.count_nonzero(near & appeared)
                departure = np.count_nonzero(mask & disappeared) / area
                if arrival < 10 or departure > 0.30:
                    continue
                score = arrival * (1.0 - departure)
                bolts.append((score, area, cam, mask))

    def best(options):
        return max(options, key=lambda o: o[:2]) if options else None

    return best(removed), best(bolts if support else added)
