"""Instruction -> goal list over detected parts.

Phrasings name parts by kind, size or position ("the smaller bolt", "the bolt nearer the tray"); seats by kind
("the tray", "the hole that matches its size", "its hex pocket", "on the bolt"). Every hole/pocket goal uses the
seat that matches the part's size (one seat per bolt / nut size).
"""
from __future__ import annotations

import os
import re

import numpy as np

from . import geometry as G

PART_WORDS = {"bolt": "bolt", "bolts": "bolt", "screw": "bolt", "screws": "bolt", "nut": "nut", "nuts": "nut",
              "washer": "washer", "washers": "washer", "ring": "washer",
              "parts": "any", "pieces": "any", "fasteners": "any", "items": "any", "everything": "any",
              "objects": "any", "things": "any"}
KEEP_VERBS = ("leave", "keep", "ignore", "skip", "untouched")
TRAY_WORDS = ("tray", "bin", "box", "container", "dish")
HOLE_WORDS = ("hole", "holes", "bore", "bores", "opening", "socket", "sockets", "slot")
POCKET_WORDS = ("pocket", "pockets", "hex", "hexagonal", "hexagon", "hexagons", "recess", "recesses", "cavity",
                "seat", "nest")
MID = ("middle", "medium", "mid", "intermediate", "midsize", "midsized")
PLURAL = {"bolts": "bolt", "nuts": "nut", "washers": "washer", "screws": "bolt"}
COUNT = {"both": 2, "two": 2, "three": 3, "all": 9, "each": 9, "every": 9}
ORDER_WORDS = ("then", "first", "after", "before", "finally", "next", "afterwards", "followed", "second", "last")
SMALL = ("smaller", "smallest", "shorter", "shortest", "thinner", "thinnest", "little", "small", "short", "tiny",
         "narrower", "lighter")
LARGE = ("larger", "largest", "longer", "longest", "bigger", "biggest", "thicker", "thickest", "large", "big",
         "long", "heavier", "wider", "huge", "giant")
SIZE_WORDS = {"m16": 16, "m24": 24, "m30": 30, "m36": 36, "m33": 33, "16": 16, "24": 24, "30": 30, "36": 36,
              "33": 33}


def _size(pid: str) -> float:
    k = G.KIT[pid]
    return {"bolt": k.get("L", 0) + k.get("hh", 0), "nut": k.get("af", 0), "washer": k.get("od", 0)}[k["shape"]]


def parse(instruction: str) -> list[dict]:
    """Mentions from the team's rule normaliser (C_llm_parse, rules mode: 93.9 % on 312 held-out paraphrases);
    our own keyword parser when it finds more goals (e.g. washer on / bolt through)."""
    mine = parse_kw(instruction)
    try:
        # the LLM reader is on only when its model folder is in the weights; without it this is the rules, as before
        have_llm = os.path.isdir(os.environ.get("RC_LLM_DIR", "/weights/llm_parse")) and \
            os.environ.get("RC_LLM_DISABLE") != "1"
        os.environ.setdefault("RC_LLM_MODE", "assist" if have_llm else "rules")
        os.environ.setdefault("RC_LLM_TIMEOUT", "6")  # seconds of the 90 s /act budget, once per episode at most
        from .normalise import parse as nparse
        out = nparse(instruction)
    except Exception:  # noqa: BLE001
        return mine
    conv = []
    for i, g in enumerate(out.get("goals", [])):
        size = g.get("size")
        mod = {"smallest": "small", "largest": "large", "middle": "mid"}.get(size)
        if mod is None and isinstance(size, str) and size.upper().startswith("M"):
            mod = int(size[1:])
        sel = g.get("selector")
        count = 1
        if sel == "all":
            count = 9
        elif sel and sel.split()[0] in ("nearest", "farthest"):
            mod = ("near_" if sel.startswith("nearest") else "far_") + sel.split()[1]
        dest = {"tray": "tray", "hole": "hole", "pocket": "pocket", "on_bolt": "on"}.get(g.get("seat"))
        m = dict(kind=g["part_kind"], mod=mod, dest=dest, idx=i, count=count, ordered=bool(out.get("ordered")))
        ss = g.get("seat_size")
        if ss:
            m["hole_mod"] = {"smallest": "small", "largest": "large", "middle": "mid"}.get(ss) or \
                (int(ss[1:]) if ss.upper().startswith("M") else None)
        if dest == "on":
            m["on_kind"] = "bolt"
        conv.append(m)
    if any(m.get("dest") == "through" or m.get("standing") for m in mine):
        return mine
    if len(mine) > len(conv) and out.get("source") != "llm":  # an LLM answer is not outvoted by a longer keyword list
        return mine
    return conv


def parse_kw(instruction: str) -> list[dict]:
    """Ordered list of {kind, mod, dest, raw} mentions (keyword parser)."""
    text = instruction.lower().replace(",", " ,").replace("-", " ")
    text = re.sub(r"\bm(\d+)\s*x\s*\d+", r"m\1", text)  # M24x70 -> m24
    text = re.sub(r"(\d+)\s*mm\b", r"\1", text)
    toks = re.findall(r"[a-z0-9]+|,", text)
    mentions = []
    for i, t in enumerate(toks):
        if t in PART_WORDS:
            # skip 'its' references like 'the bolt's hole'? keep simple
            prev = toks[max(0, i - 4):i]
            if prev and prev[-1] in ("standing",) and PART_WORDS[t] == "bolt" and mentions:
                # "on the standing bolt" is a destination, handled below
                pass
            mod = None
            for w in reversed(prev):
                if w in SMALL:
                    mod = "small"
                    break
                if w in LARGE:
                    mod = "large"
                    break
                if w in SIZE_WORDS:
                    mod = SIZE_WORDS[w]
                    break
                if w in MID:
                    mod = "mid"
                    break
                if w in PART_WORDS or w in (",", "then", "and"):
                    break
            nxt = toks[i + 1:i + 5]
            near = any(w in ("nearer", "nearest", "closer", "closest", "next", "beside") for w in nxt)
            far = any(w in ("farther", "further", "farthest") for w in nxt)
            ref = next((w for w in toks[i + 1:i + 8] if w in TRAY_WORDS or w in ("fixture", "block", "robot", "arm")), None)
            if near or far:
                key = "tray" if ref in TRAY_WORDS else ("robot" if ref in ("robot", "arm") else "fixture")
                mod = ("near_" if near else "far_") + key
            if any(w in KEEP_VERBS for w in toks[max(0, i - 4):i]) or (toks[i - 1:i] == ["other"] and
                                                                      any(w in KEEP_VERBS for w in toks[max(0, i - 6):i])):
                continue
            count = 1
            if PART_WORDS[t] == "any":
                count = 9
            if t in PLURAL:
                for w in toks[max(0, i - 3):i]:
                    if w in COUNT:
                        count = COUNT[w]
            mentions.append(dict(kind=PART_WORDS[t], mod=mod, idx=i, count=count))
    # destinations: first seat word after each mention, before the next mention
    goals = []
    for j, m in enumerate(mentions):
        end = mentions[j + 1]["idx"] if j + 1 < len(mentions) else len(toks)
        seg = list(toks[m["idx"] + 1:end])
        # drop modifier phrases that mention seats: "nearer the tray", "on its head"
        for k, w in enumerate(seg):
            if w in ("nearer", "nearest", "closer", "closest", "farther", "further", "farthest", "next", "beside"):
                for t in range(k + 1, min(k + 6, len(seg))):
                    if seg[t] in TRAY_WORDS or seg[t] in ("fixture", "robot", "block", "arm"):
                        seg[k:t + 1] = ["_"] * (t + 1 - k)
                        break
            if w == "on" and k + 2 < len(seg) and seg[k + 1] in ("its", "his", "the") and seg[k + 2] in ("head", "side", "end"):
                seg[k:k + 3] = ["_"] * 3
        dest = None
        for k, w in enumerate(seg):
            if w == "through":
                dest = "through"
                break
            if w in TRAY_WORDS:
                dest = "tray"
                break
            if w in HOLE_WORDS:
                dest = "hole" if m["kind"] != "nut" else "pocket"  # a nut only seats in a pocket
                # which hole (for a washer): size words just before the hole word
                for x in reversed(seg[max(0, k - 3):k]):
                    if x in SMALL:
                        m["hole_mod"] = "small"
                    elif x in LARGE:
                        m["hole_mod"] = "large"
                    elif x in MID:
                        m["hole_mod"] = "mid"
                    elif x in SIZE_WORDS:
                        m["hole_mod"] = SIZE_WORDS[x]
                if m.get("hole_mod") is not None:
                    m["seat_mod"] = m["hole_mod"]
                break
            if w in POCKET_WORDS:
                dest = "pocket" if m["kind"] != "bolt" else "hole"
                for x in reversed(seg[max(0, k - 3):k]):
                    if x in SMALL or x in LARGE or x in MID or x in SIZE_WORDS:
                        m["seat_mod"] = x
                break
            if w in ("on", "onto", "over", "around") and not any(x in TRAY_WORDS + HOLE_WORDS + POCKET_WORDS
                                                                    for x in seg[k:]) \
                    and not any(x in ("table", "bench", "floor", "desk") for x in seg[k:k + 3]):
                dest = "on"
                break
        m["dest"] = dest
        m["standing"] = ("stand" in toks or "standing" in toks or "upright" in toks) and dest == "tray"
        goals.append(m)
    # order: "A after B" / "before A, B" reverse the textual order; any order word marks the task ordered
    ordered = any(w in ORDER_WORDS for w in toks)
    if len(goals) == 2:
        between = toks[goals[0]["idx"]:goals[1]["idx"]]
        if "after" in between or (toks and toks[0] == "before"):
            goals = [goals[1], goals[0]]
    for g in goals:
        g["ordered"] = ordered
    # a mention with no destination of its own may be the destination of the previous one ("on the bolt")
    out = []
    skip = set()
    for j, m in enumerate(goals):
        if j in skip:
            continue
        if m["dest"] == "on" and j + 1 < len(goals):
            out.append(dict(m, on_kind=goals[j + 1]["kind"], on_mod=goals[j + 1]["mod"]))
            skip.add(j + 1)
            continue
        if m["dest"] == "through":
            out.append(dict(m, dest="through"))
            continue
        if m["dest"] is None:
            # e.g. "Insert the bolt ... through the washer": a mention without destination is a base
            continue
        out.append(m)
    return out


def _pick(cands, key, alt: bool, reverse: bool = False):
    """Best candidate by key; with alt (E5 memory variant 1) the runner-up when there is one."""
    srt = sorted(cands, key=key, reverse=reverse)
    return srt[1] if alt and len(srt) > 1 else srt[0]


def resolve(mentions: list[dict], parts: dict, fixture, alt: bool = False) -> list[tuple[str, str]]:
    """Map mentions to (part_name, seat_id) using the detected parts {name: PartState}."""
    seats = G.seats(fixture)
    goals = []
    used = set()
    for m in mentions:
        cands = [n for n, p in parts.items() if p.part_id in G.TARGET_PARTS and n not in used
                 and (m["kind"] == "any" or G.KIT[p.part_id]["shape"] == m["kind"])]
        if not cands:
            # nothing classified as this kind: take the unused target-size part closest in size (the close-up
            # refine view then measures it)
            others = [n for n, p in parts.items() if p.part_id in G.TARGET_PARTS and n not in used]
            if not others:
                continue
            if m["kind"] == "any":
                continue
            want = {"bolt": "bolt_m24x70", "nut": "nut_m30", "washer": "washer_m33"}[m["kind"]]
            n0 = min(others, key=lambda n: abs(_size(parts[n].part_id) - _size(want)))
            parts[n0].part_id = want
            cands = [n0]
        if m.get("count", 1) > 1 and m["mod"] is None:
            # "both bolts", "each nut": every candidate of the kind (up to the count), largest first
            for n in sorted(cands, key=lambda n: -_size(parts[n].part_id))[:m["count"]]:
                used.add(n)
                goals.extend(_goal_for(m, n, parts[n].part_id))
            continue
        if m["mod"] == "small":
            name = _pick(cands, lambda n: _size(parts[n].part_id), alt)
        elif m["mod"] == "large":
            name = _pick(cands, lambda n: _size(parts[n].part_id), alt, reverse=True)
        elif m["mod"] == "mid":
            srt = sorted(cands, key=lambda n: _size(parts[n].part_id))
            name = srt[len(srt) // 2]
        elif isinstance(m["mod"], str) and m["mod"].split("_")[0] in ("near", "far"):
            ref = m["mod"].split("_", 1)[1]
            t = seats["tray"].xy if ref == "tray" else (np.zeros(2) if ref == "robot" else np.array(fixture[:2]))
            name = _pick(cands, lambda n: float(np.linalg.norm(parts[n].pos[:2] - t)), alt,
                         reverse=not m["mod"].startswith("near"))
        elif isinstance(m["mod"], int):
            name = min(cands, key=lambda n: abs(int(re.findall(r"m(\d+)", parts[n].part_id)[0]) - m["mod"]))
        else:
            name = _pick(cands, lambda n: parts[n].conf, alt, reverse=True)
        used.add(name)
        goals.extend(_goal_for(m, name, parts[name].part_id))
    return goals


def _goal_for(m: dict, name: str, pid: str) -> list:
    goals = []
    if True:
        if m["dest"] == "tray":
            goals.append((name, "tray:standing" if m.get("standing") and m["kind"] == "bolt" else "tray"))
        elif m["dest"] == "hole" and m["kind"] == "bolt":
            goals.append((name, G.PART_SEAT[pid]))
        elif m["dest"] == "hole" and m["kind"] == "washer":
            hm = m.get("hole_mod")
            bore = {"small": "bore_m16", "mid": "bore_m24", "large": "bore_m30", 16: "bore_m16", 24: "bore_m24",
                    30: "bore_m30"}.get(hm, "bore_m30")
            goals.append((name, bore + ("?" if hm is None else "")))
        elif m["dest"] == "pocket" and m["kind"] == "nut":
            goals.append((name, G.PART_SEAT[pid]))
        elif m["dest"] == "on":
            goals.append((name, "on"))
        elif m["dest"] == "through" and m["kind"] == "bolt":
            goals.append((name, G.PART_SEAT[pid] + "+washer"))
    return goals


def explicit_seat_size(instruction: str) -> bool:
    """The text names WHICH hole / pocket by size ("the middle hex pocket", "the largest hole") for a bolt or
    nut, instead of 'its matching' one: then the seat may not match the part's own size."""
    return any(m.get("seat_mod") is not None and m["kind"] in ("bolt", "nut") for m in parse_kw(instruction))


_SEAT_BY_WORD = {"pocket": {"small": "hex_m24", "mid": "hex_m30", "large": "hex_m36", 24: "hex_m24", 30: "hex_m30",
                            36: "hex_m36"},
                 "hole": {"small": "bore_m16", "mid": "bore_m24", "large": "bore_m30", 16: "bore_m16", 24: "bore_m24",
                          30: "bore_m30"}}


def _word_mod(x):
    if x in SMALL:
        return "small"
    if x in LARGE:
        return "large"
    if x in MID:
        return "mid"
    return SIZE_WORDS.get(x, x)


def apply_seat_words(instruction: str, goals: list, parts: dict) -> list:
    """'the middle hex pocket', 'the largest hole': the text picks the seat itself (it may not match the part)."""
    kw = [m for m in parse_kw(instruction) if m.get("seat_mod") is not None and m["kind"] in ("bolt", "nut")]
    if not kw:
        return goals
    out = []
    for n, seat in goals:
        p = parts.get(n)
        kind = G.KIT[p.part_id]["shape"] if p is not None and p.part_id in G.KIT else None
        m = next((m for m in kw if m["kind"] == kind), None)
        if m is not None and seat in G.SEAT_PART:
            table = _SEAT_BY_WORD["hole" if seat.startswith("bore") else "pocket"]
            seat = table.get(_word_mod(m["seat_mod"]), seat)
        out.append((n, seat))
    return out
