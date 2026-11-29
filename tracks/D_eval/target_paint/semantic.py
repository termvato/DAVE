"""Step-zero probe. This module receives only decoded camera pixels, segmentation predictions, and text."""

import re

import cv2
import numpy as np

GROUPS = {"bolt": [3, 4, 5], "nut": [6, 7, 8], "washer": [9]}


def role_words(phrase):
    kind = re.search(r"\b(bolt|nut|washer)s?\b", phrase)
    modifier = re.search(r"\b(smaller|larger)\b", phrase)
    return (kind.group(1), modifier.group(1) if modifier else None) if kind else None


def choose(views, role, phase):
    if role is None:
        return None
    shape, modifier = role
    picks = []
    for view, (current, goal, changed) in views.items():
        observed = goal if phase == "arrival" else current
        other = current if phase == "arrival" else goal
        labels = GROUPS[shape]
        in_group = np.isin(observed, labels).astype("uint8")
        count, comp, stats, _ = cv2.connectedComponentsWithStats(in_group, connectivity=8)
        options = []
        for n in range(1, count):
            area = int(stats[n, cv2.CC_STAT_AREA])
            if area < 12:
                continue
            m = comp == n
            cls = int(np.bincount(observed[m]).argmax())
            options.append((cls, area, m))
        for cls, area, mask in options:
            is_expected = 0.0
            if modifier and len({item[0] for item in options}) > 1:
                expected = (min if modifier == "smaller" else max)(item[0] for item in options)
                is_expected = 1.0 if cls == expected else -1.0
            if phase == "support":
                near = cv2.dilate(mask.astype("uint8"), np.ones((15, 15), np.uint8)).astype(bool)
                gained_washer = (goal == 9) & (current != 9) & changed
                evidence = min(1.0, np.count_nonzero(gained_washer & near) / 12.0)
            else:
                evidence = float(np.mean(changed[mask] & ~np.isin(other[mask], labels)))
            score = evidence + 0.45 * is_expected + 0.05 * min(1.0, area / 80.0)
            picks.append((score, area, view, mask))
    if not picks:
        return None
    return max(picks, key=lambda item: (item[0], item[1]))


def paint(views, instruction):
    clauses = re.split(r"\bon(?:to)?\b", instruction.lower(), maxsplit=1)
    mover = role_words(clauses[0])
    source = choose(views, mover, "departure")
    if len(clauses) == 2:
        dest = choose(views, role_words(clauses[1]), "support")
    else:
        dest = choose(views, mover, "arrival")
    return source, dest
