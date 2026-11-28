"""Build the instruction test set with gold labels: dataset_dev.jsonl and dataset_test.jsonl.

Dev uses only the "d" (dev) wording tables. Every generated test item uses at least one "t" (test-only) wording:
a verb, part phrase, seat phrase or sentence frame that never appears in dev or in the few-shot prompt. The public
pools are split half and half. Hand-written odd cases are added to both splits (different ones in each).

  python gen_dataset.py        # deterministic (seeded); rewrites both files
"""
from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).parent
BOLT_LEN = {16: 50, 24: 70, 30: 100}
KIND_SIZES = {"bolt": [16, 24, 30], "nut": [24, 30, 36], "washer": [33]}


def goal(kind, size=None, selector=None, seat="tray", seat_size=None):
    return {"part_kind": kind, "size": size, "selector": selector, "seat": seat, "seat_size": seat_size}


# ---- part phrases: (tier, text, size, selector, plural) -------------------------------------------------
def part_phrases(kind):
    n = kind
    out = [("d", f"the {n}", None, None, False)]
    if kind == "bolt":
        out += [("t", "the hex bolt", None, None, False), ("t", "the screw", None, None, False)]
    if kind == "nut":
        out += [("t", "the hex nut", None, None, False)]
    if kind == "washer":
        out += [("d", "the M33 washer", "M33", None, False), ("t", "the flat washer", None, None, False),
                ("t", "the 33 mm washer", "M33", None, False)]
        return out
    for s in KIND_SIZES[kind]:
        m = f"M{s}"
        out += [("d", f"the {m} {n}", m, None, False), ("t", f"the {s} mm {n}", m, None, False),
                ("t", f"the size {m} {n}", m, None, False), ("t", f"the {m}-size {n}", m, None, False)]
        if kind == "bolt":
            out += [("d", f"the {m}x{BOLT_LEN[s]} bolt", m, None, False),
                    ("t", f"the {m}×{BOLT_LEN[s]} bolt", m, None, False),
                    ("t", f"the {m} x {BOLT_LEN[s]} bolt", m, None, False)]
    rel = {
        "smallest": (["smaller", "smallest"], ["littlest", "tiniest", "thinner", "small"]),
        "largest": (["larger", "largest", "bigger"], ["biggest", "thickest", "widest", "big"]),
        "middle": (["middle", "medium", "middle-sized"], ["mid-sized", "medium-size", "mid-size"]),
    }
    for size, (d, t) in rel.items():
        out += [("d", f"the {w} {n}", size, None, False) for w in d]
        out += [("t", f"the {w} {n}", size, None, False) for w in t]
    out += [("d", f"the smaller of the two {n}s", "smallest", None, False),
            ("t", f"the larger of the two {n}s", "largest", None, False),
            ("t", f"the smallest of the three {n}s", "smallest", None, False),
            ("t", f"the biggest of the {n}s", "largest", None, False),
            ("t", f"the {n} of intermediate size", "middle", None, False)]
    if kind == "bolt":
        out += [("d", "the shorter bolt", "smallest", None, False), ("d", "the longer bolt", "largest", None, False),
                ("t", "the shortest bolt", "smallest", None, False), ("t", "the longest bolt", "largest", None, False)]
    out += [
        ("d", f"the {n} nearer the tray", None, "nearest tray", False),
        ("d", f"the {n} closest to the fixture", None, "nearest fixture", False),
        ("d", f"the {n} farthest from the tray", None, "farthest tray", False),
        ("d", f"the {n} nearest the robot", None, "nearest robot", False),
        ("t", f"the {n} that is closer to the tray", None, "nearest tray", False),
        ("t", f"the {n} lying furthest from the fixture", None, "farthest fixture", False),
        ("t", f"the {n} closest to the arm", None, "nearest robot", False),
        ("t", f"the {n} further from the robot base", None, "farthest robot", False),
        ("t", f"the {n} nearest to the fixture block", None, "nearest fixture", False),
        ("d", f"the leftmost {n}", None, "leftmost", False),
        ("d", f"the rightmost {n}", None, "rightmost", False),
        ("t", f"the {n} on the left", None, "leftmost", False),
        ("t", f"the right-hand {n}", None, "rightmost", False),
        ("d", f"both {n}s", None, "all", True), ("d", f"all the {n}s", None, "all", True),
        ("t", f"the two {n}s", None, "all", True), ("t", f"all three {n}s", None, "all", True),
        ("t", f"every one of the {n}s", None, "all", True),
    ]
    return out


# ---- seat phrases: (tier, text, seat, seat_size) -----------------------------------------------------------
def seat_phrases(kind, plural):
    its, s = ("their", "s") if plural else ("its", "")
    tray = [("d", "in the tray"), ("d", "into the tray"), ("t", "in the bin"), ("t", "into the collection tray"),
            ("t", "inside the tray"), ("t", "in the parts tray"), ("t", "into the container")]
    out = [(t, x, "tray", None) for t, x in tray]
    if kind == "bolt":
        hole = [("d", f"into the hole{s} that match{'' if plural else 'es'} {its} size{s}"),
                ("d", f"in {its} matching hole{s}"), ("d", f"into {its} hole{s}"),
                ("t", f"into {its} bore{s}"), ("t", f"into {its} socket{s}"),
                ("t", f"into the right hole{s} of the fixture"), ("t", f"into {its} matching opening{s}")]
        if not plural:
            hole += [("t", "in the bore that fits it"), ("t", "into the opening sized for it"),
                     ("t", "into the slot it belongs in"), ("t", "into the vertical hole made for it")]
        out += [(t, x, "hole", None) for t, x in hole]
    if kind == "nut":
        pk = [("d", f"in the hex pocket{s} that match{'' if plural else 'es'} {its} size{s}"),
              ("d", f"in {its} matching hex pocket{s}"), ("d", f"in {its} hex pocket{s}"),
              ("d", f"into {its} pocket{s}"),
              ("t", f"in {its} matching hexagon{s}"), ("t", f"into {its} hex seat{s}"),
              ("t", f"into {its} hole{s}"), ("t", f"in {its} slot{s}"), ("t", f"into {its} recess{'es' if plural else ''}"),
              ("t", f"in {its} hexagonal pocket{s}")]
        if not plural:
            pk += [("t", "in the hexagonal recess that fits it"), ("t", "in the hole that matches its size"),
                   ("t", "into the six-sided pocket made for it"), ("t", "in the recess it belongs in")]
        out += [(t, x, "pocket", None) for t, x in pk]
    if kind == "washer":
        for sz in (16, 24, 30):
            out += [("d", f"over the M{sz} hole", "hole", f"M{sz}"), ("t", f"around the M{sz} bore", "hole", f"M{sz}"),
                    ("t", f"over the hole for the M{sz} bolt", "hole", f"M{sz}"),
                    ("d", f"onto the M{sz} bolt", "on_bolt", f"M{sz}"),
                    ("t", f"over the M{sz}x{BOLT_LEN[sz]} bolt", "on_bolt", f"M{sz}")]
        out += [("d", "over the largest hole", "hole", "largest"), ("d", "over the smallest hole", "hole", "smallest"),
                ("d", "on the middle hole", "hole", "middle"), ("t", "on top of the biggest hole", "hole", "largest"),
                ("t", "over the medium bore", "hole", "middle"), ("t", "around the narrowest hole", "hole", "smallest"),
                ("d", "onto the bolt", "on_bolt", None), ("d", "over the standing bolt", "on_bolt", None),
                ("t", "around the shank of the bolt", "on_bolt", None), ("t", "down over the upright bolt", "on_bolt", None),
                ("d", "onto the larger bolt", "on_bolt", "largest"), ("t", "over the shortest bolt", "on_bolt", "smallest")]
    return out


# ---- verbs: (tier, base, gerund, seats it suits) --------------------------------------------------------------
VERBS = [("d", "put", "putting", "*"), ("d", "place", "placing", "*"), ("d", "insert", "inserting", "hp"),
         ("d", "seat", "seating", "hp"), ("d", "move", "moving", "t"), ("d", "drop", "dropping", "*"),
         ("d", "set", "setting", "*"),
         ("t", "park", "parking", "*"), ("t", "stow", "stowing", "*"), ("t", "slot", "slotting", "hp"),
         ("t", "fit", "fitting", "hpo"), ("t", "pop", "popping", "*"), ("t", "tuck", "tucking", "*"),
         ("t", "lodge", "lodging", "hp"), ("t", "deposit", "depositing", "t"), ("t", "slide", "sliding", "hpo"),
         ("t", "leave", "leaving", "t"), ("t", "get", "getting", "*")]
SEATCODE = {"tray": "t", "hole": "h", "pocket": "p", "on_bolt": "o"}

# single-goal frames; {V}=Verb, {v}=verb, {p}=part, {s}=seat, {ss}=static seat ("in ..."), {P}=Part capitalised
SINGLE = [("d", "{V} {p} {s}."), ("d", "Pick up {p} and {v} it {s}."), ("d", "{V} {p} {s}"),
          ("t", "Take {p} and {v} it {s}."), ("t", "Grab {p}, then {v} it {s}."), ("t", "{P} belongs {ss}."),
          ("t", "{P} goes {ss}."), ("t", "Please {v} {p} {s}."), ("t", "Make sure {p} ends up {ss}."),
          ("t", "I need {p} {ss}."), ("t", "Your job: {v} {p} {s}."), ("t", "{P} should be {ss} when you finish."),
          ("t", "{P} needs to go {ss}."), ("t", "Can you {v} {p} {s}?"), ("t", "{V} {p} {s}, please.")]
# two-goal frames; A is done first when ordered. Second element says ordered or not.
TWO = [
    ("d", False, "{V1} {pA} {sA} and {pB} {sB}."), ("d", False, "{V1} {pA} {sA} and {v2} {pB} {sB}."),
    ("d", True, "{V1} {pA} {sA}, then {v2} {pB} {sB}."), ("d", True, "First {v1} {pA} {sA}, then {v2} {pB} {sB}."),
    ("d", True, "{V2} {pB} {sB} after {g1} {pA} {sA}."), ("d", True, "Before {g2} {pB} {sB}, {v1} {pA} {sA}."),
    ("d", True, "{V1} {pA} {sA}, then {pB} {sB}."),
    ("t", False, "{PA} goes {ssA}; {pB} goes {ssB}."), ("t", False, "{V1} {pA} {sA}, and also {v2} {pB} {sB}."),
    ("t", False, "In any order: {v1} {pA} {sA}, and {v2} {pB} {sB}."),
    ("t", False, "{PA} belongs {ssA} and {pB} belongs {ssB}."),
    ("t", False, "{V1} {pA} {sA} as well as {pB} {sB}."),
    ("t", True, "{V1} {pA} {sA} before {g2} {pB} {sB}."), ("t", True, "After {g1} {pA} {sA}, {v2} {pB} {sB}."),
    ("t", True, "{V1} {pA} {sA}. Once that is done, {v2} {pB} {sB}."),
    ("t", True, "Start with {pA}: {v1} it {sA}. Next, {v2} {pB} {sB}."),
    ("t", True, "{V1} {pA} {sA} and afterwards {v2} {pB} {sB}."),
    ("t", True, "{V1} {pA} {sA}, followed by {pB} {sB}."),
    ("t", True, "{V2} {pB} {sB}, but only once {pA} is {ssA}."),
    ("t", True, "{V1} {pA} {sA} first and {pB} {sB} second."),
    ("t", True, "{V2} {pB} {sB} last; {v1} {pA} {sA} first."),
    ("t", True, "Step 1: {v1} {pA} {sA}. Step 2: {v2} {pB} {sB}."),
]


def static(seat_text):
    for a, b in (("into ", "in "), ("onto ", "on "), ("down over ", "over ")):
        if seat_text.startswith(a):
            return b + seat_text[len(a):]
    return seat_text


def cap(x):
    return x[0].upper() + x[1:]


def pick(rng, items, tiers):
    return rng.choice([x for x in items if x[0] in tiers])


def one_goal(rng, kind, tiers, want_seat=None):
    """-> (part text, seat text, verb tuple, gold goal, used test tier?)"""
    p = pick(rng, part_phrases(kind), tiers)
    seats = [x for x in seat_phrases(kind, p[4]) if x[0] in tiers and (want_seat is None or x[2] == want_seat)
             and not (p[4] and x[2] == "on_bolt")]
    s = rng.choice(seats)
    vs = [v for v in VERBS if v[0] in tiers and (v[3] == "*" or SEATCODE[s[2]] in v[3])]
    v = rng.choice(vs)
    used_t = "t" in (p[0], s[0], v[0])
    return p[1], s[1], v, goal(kind, p[2], p[3], s[2], s[3]), used_t


def gen_single(rng, tiers, kind, seat):
    pt, st, v, g, used = one_goal(rng, kind, tiers, seat)
    fr = pick(rng, SINGLE, tiers)
    text = fr[1].format(V=cap(v[1]), v=v[1], p=pt, P=cap(pt), s=st, ss=static(st))
    return text, {"goals": [g], "ordered": False}, used or fr[0] == "t"


def gen_two(rng, tiers, kinds, ordered):
    for _ in range(200):
        a = one_goal(rng, kinds[0], tiers)
        b = one_goal(rng, kinds[1], tiers)
        ga, gb = a[3], b[3]
        if "all" in (ga["selector"], gb["selector"]) and kinds[0] == kinds[1]:
            continue
        if kinds[0] == kinds[1] and (ga["size"], ga["selector"]) == (gb["size"], gb["selector"]):
            continue  # two indistinguishable mentions of one part
        if kinds[0] == kinds[1] and (None, None) in ((ga["size"], ga["selector"]), (gb["size"], gb["selector"])):
            continue  # "the bolt" next to "the smaller bolt" is not a real instruction
        break
    fr = rng.choice([f for f in TWO if f[0] in tiers and f[1] == ordered])
    text = fr[2].format(V1=cap(a[2][1]), v1=a[2][1], g1=a[2][2], V2=cap(b[2][1]), v2=b[2][1], g2=b[2][2],
                        pA=a[0], PA=cap(a[0]), pB=b[0], sA=a[1], sB=b[1], ssA=static(a[1]), ssB=static(b[1]))
    return text, {"goals": [ga, gb], "ordered": ordered}, a[4] or b[4] or fr[0] == "t"


PUBLIC = [
    ("Pick up the bolt and place it in the tray.", "b"), ("Put the bolt in the tray.", "b"),
    ("Drop the bolt into the tray.", "b"), ("Move the bolt to the tray.", "b"), ("Place the bolt in the tray.", "b"),
    ("Pick up the bolt and put it in the tray.", "b"), ("Set the bolt down in the tray.", "b"),
    ("Carry the bolt over to the tray.", "b"),
    ("Pick up the washer and place it in the tray.", "w"), ("Put the washer in the tray.", "w"),
    ("Move the washer to the tray.", "w"), ("Place the washer in the tray.", "w"),
    ("Pick up the washer and put it in the tray.", "w"), ("Drop the washer into the tray.", "w"),
    ("Set the washer down in the tray.", "w"), ("Carry the washer over to the tray.", "w"),
    ("Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.", "bn+"),
    ("Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.", "bn"),
    ("Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.", "bn"),
    ("Insert the smaller bolt into its hole and seat the nut in its hex pocket.", "bn"),
    ("Place the nut in the hex pocket that matches its size and the smaller bolt in the hole that matches its size.", "nb"),
    ("Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.", "bn+"),
    ("Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the hex pocket that matches its size.", "near+"),
    ("Insert the shorter bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.", "bn+"),
    ("Seat the nut in its hex pocket and the smaller bolt in its hole.", "nb"),
]


def public_gold(code):
    if code == "b":
        return {"goals": [goal("bolt")], "ordered": False}
    if code == "w":
        return {"goals": [goal("washer")], "ordered": False}
    b = goal("bolt", "smallest", None, "hole")
    if code.startswith("near"):
        b = goal("bolt", None, "nearest tray", "hole")
    n = goal("nut", None, None, "pocket")
    return {"goals": [n, b] if code.startswith("nb") else [b, n], "ordered": code.endswith("+")}


B, N, W = "bolt", "nut", "washer"
HAND_DEV = [
    ("Fit the M36 nut into its matching hexagon.", [goal(N, "M36", None, "pocket")], False),
    ("Put the nut in the hole that matches its size.", [goal(N, None, None, "pocket")], False),
    ("Seat the nut in its pocket after inserting the M24x70 bolt into its hole.",
     [goal(B, "M24", None, "hole"), goal(N, None, None, "pocket")], True),
    ("Put both bolts in the tray.", [goal(B, None, "all", "tray")], False),
    ("Place each nut in its hex pocket.", [goal(N, None, "all", "pocket")], False),
    ("Put the medium bolt in its hole.", [goal(B, "middle", None, "hole")], False),
    ("Place the washer over the M24 hole, then insert the M24 bolt into its hole.",
     [goal(W, None, None, "hole", "M24"), goal(B, "M24", None, "hole")], True),
    ("Insert the larger bolt into its hole, then place the washer on the bolt.",
     [goal(B, "largest", None, "hole"), goal(W, None, None, "on_bolt")], True),
    ("Put the M30 nut and the M24 nut in the tray.", [goal(N, "M30", None, "tray"), goal(N, "M24", None, "tray")], False),
    ("Move the smallest nut to the tray and the largest nut to its hex pocket.",
     [goal(N, "smallest", None, "tray"), goal(N, "largest", None, "pocket")], False),
    ("Before placing the washer in the tray, put the nut nearest the robot in its pocket.",
     [goal(N, None, "nearest robot", "pocket"), goal(W, None, None, "tray")], True),
    ("Put the M16x50 bolt, then the M30x100 bolt, into their holes.",
     [goal(B, "M16", None, "hole"), goal(B, "M30", None, "hole")], True),
]
HAND_TEST = [
    ("The M24 nut belongs in its hexagon.", [goal(N, "M24", None, "pocket")], False),
    ("Stow the washer in the tray once the smaller bolt is seated in its bore.",
     [goal(B, "smallest", None, "hole"), goal(W, None, None, "tray")], True),
    ("Park the bolt that sits nearest the tray in the hole of its own size.", [goal(B, None, "nearest tray", "hole")], False),
    ("Drop every nut into the hex recess of its own size.", [goal(N, None, "all", "pocket")], False),
    ("Bolts first: seat each bolt in its bore. Then put the nut in its hex seat.",
     [goal(B, None, "all", "hole"), goal(N, None, None, "pocket")], True),
    ("Neither the biggest nor the smallest bolt: put the one in between into its hole.", [goal(B, "middle", None, "hole")], False),
    ("Nut to hex pocket, smaller bolt to hole.", [goal(N, None, None, "pocket"), goal(B, "smallest", None, "hole")], False),
    ("M30x100 bolt -> its hole; M36 nut -> its pocket.", [goal(B, "M30", None, "hole"), goal(N, "M36", None, "pocket")], False),
    ("Seat the nut, in its hex pocket, only after the bolt nearer the fixture has gone into its hole.",
     [goal(B, None, "nearest fixture", "hole"), goal(N, None, None, "pocket")], True),
    ("Tidy up: washer and M16 bolt both go in the tray.", [goal(W, None, None, "tray"), goal(B, "M16", None, "tray")], False),
    ("Place the 100 mm long bolt, the M30 one, in the tray.", [goal(B, "M30", None, "tray")], False),
    ("Slip the washer over the bore meant for the M30 bolt.", [goal(W, None, None, "hole", "M30")], False),
    ("Lay the washer on top of the largest hole, and after that drop the largest bolt through it into the hole.",
     [goal(W, None, None, "hole", "largest"), goal(B, "largest", None, "hole")], True),
    ("Insert the M24 bolt into its hole, then put the washer over it.",
     [goal(B, "M24", None, "hole"), goal(W, None, None, "on_bolt", "M24")], True),
    ("put the big nut in the tray", [goal(N, "largest", None, "tray")], False),
    ("PLACE THE SMALLER BOLT IN THE TRAY.", [goal(B, "smallest", None, "tray")], False),
    ("Hex nut M30 into the pocket that fits it, please.", [goal(N, "M30", None, "pocket")], False),
    ("The tray is where the longest bolt should end up.", [goal(B, "largest", None, "tray")], False),
    ("Into its matching hole goes the shorter bolt, and into its hex pocket goes the nut.",
     [goal(B, "smallest", None, "hole"), goal(N, None, None, "pocket")], False),
    ("Take the nut farthest from the tray and press it into the hexagonal seat of matching size.",
     [goal(N, None, "farthest tray", "pocket")], False),
    ("Finish by putting the washer in the tray; begin by seating the M24 nut in its pocket.",
     [goal(N, "M24", None, "pocket"), goal(W, None, None, "tray")], True),
    ("Return the two nuts to the tray.", [goal(N, None, "all", "tray")], False),
    ("Seat the M16 bolt in its hole. The M24 bolt goes in its hole as well.",
     [goal(B, "M16", None, "hole"), goal(B, "M24", None, "hole")], False),
    ("Put the smaller nut where it belongs in the fixture.", [goal(N, "smallest", None, "pocket")], False),
    ("Stand the M16x50 bolt up in the fixture hole of its size.", [goal(B, "M16", None, "hole")], False),
    ("Put the nut in its hex pocket, having first inserted the smaller bolt in its hole.",
     [goal(B, "smallest", None, "hole"), goal(N, None, None, "pocket")], True),
    ("Drop the 36 mm nut in the bin and the 24 mm nut in its hexagon.",
     [goal(N, "M36", None, "tray"), goal(N, "M24", None, "pocket")], False),
    ("The medium nut needs to sit in its hex-shaped recess.", [goal(N, "middle", None, "pocket")], False),
]


def build():
    rng = random.Random(20261128)
    kinds = [B, N, W]
    seats_of = {B: ["tray", "hole"], N: ["tray", "pocket"], W: ["tray", "hole", "on_bolt"]}
    pairs = [(B, N), (N, B), (B, B), (N, N), (B, W), (W, B), (N, W), (W, N)]
    data = {"dev": [], "test": []}
    seen = set()

    def add(split, cat, text, gold):
        if text.lower() in seen:
            return False
        seen.add(text.lower())
        data[split].append({"id": f"{split}-{len(data[split]):03d}", "cat": cat, "instruction": text, "gold": gold})
        return True

    pub = list(PUBLIC)
    rng.shuffle(pub)
    for i, (t, c) in enumerate(pub):
        add("dev" if i % 2 == 0 else "test", "public", t, public_gold(c))
    for t, g, o in HAND_DEV:
        add("dev", "hand", t, {"goals": g, "ordered": o})
    for t, g, o in HAND_TEST:
        add("test", "hand", t, {"goals": g, "ordered": o})
    for split, tiers, n_single, n_two in (("dev", "d", 9, 5), ("test", "dt", 16, 10)):
        for k in kinds:
            for seat in seats_of[k]:
                got = tries = 0
                while got < n_single and tries < 2000:
                    tries += 1
                    text, gold, used_t = gen_single(rng, tiers, k, seat)
                    if split == "test" and not used_t:
                        continue
                    got += add(split, "single", text, gold)
        for pr in pairs:
            for ordered in (False, True):
                got = tries = 0
                while got < n_two and tries < 2000:
                    tries += 1
                    text, gold, used_t = gen_two(rng, tiers, pr, ordered)
                    if split == "test" and not used_t:
                        continue
                    got += add(split, "two_ordered" if ordered else "two_unordered", text, gold)
    for split, rows in data.items():
        with open(HERE / f"dataset_{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cats = {}
        for r in rows:
            cats[r["cat"]] = cats.get(r["cat"], 0) + 1
        print(split, len(rows), cats)


if __name__ == "__main__":
    build()
