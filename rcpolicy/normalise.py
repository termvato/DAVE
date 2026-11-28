"""Offline instruction normaliser: any task instruction -> canonical goal list.

    from normalise import parse
    out = parse("Fit the M36 nut into its matching hexagon.")
    # {"goals": [{"part_kind": "nut", "size": "M36", "selector": None, "seat": "pocket", "seat_size": None}],
    #  "ordered": False, "source": "llm"}

A small instruct LLM (Qwen3, Apache-2.0) loaded from a local folder does the rewrite: few-shot prompt, greedy
decoding, strict JSON checked against the schema. Invalid output, a missing model folder, a load error or a timeout
all fall back to the deterministic rule parser in this file (`rule_parse`). Default mode "hybrid": wording made only
of words the rules were developed on goes to the rules (no LLM call); any new word sends it to the LLM. At most one
LLM call per distinct instruction (cached). No network is used: the folder is read with local_files_only.

Schema
  goals[i].part_kind  bolt | nut | washer
  goals[i].size       M16 | M24 | M30 | M33 | M36 | smallest | largest | middle | None   (the part's own size)
  goals[i].selector   nearest|farthest tray|fixture|robot, leftmost, rightmost, all | None
  goals[i].seat       tray | hole | pocket | on_bolt
  goals[i].seat_size  only for a washer (which hole, or which bolt): M16 | M24 | M30 | smallest | largest | middle | None
  ordered             True when the instruction fixes the order; goals are then listed in the order to DO them
Canonical seats: a bolt's fixture seat is always "hole", a nut's is always "pocket", whatever word was used.

Mode "assist" (what the policy uses when the model folder is present): the rules run first. If they return a goal
list, the LLM sees the instruction WITH that guess and confirms or corrects it; if they return nothing, the LLM reads
the instruction alone. Invalid LLM output keeps the rules' answer. Measured on 460 held-out / off-pool instructions
(Qwen3-4B, text only): rules 393, LLM alone 425, LLM with the guess 447; on sentence shapes the rules return nothing
for, LLM alone 28/30.

Model folder: env RC_LLM_DIR, else /weights/llm_parse. RC_LLM_MODE = hybrid (default) | llm | rules | assist.
RC_LLM_DISABLE=1 forces the rule parser. The result carries "source": rules | llm | rules_fallback.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

KINDS = ("bolt", "nut", "washer")
M_SIZES = {"bolt": ("M16", "M24", "M30"), "nut": ("M24", "M30", "M36"), "washer": ("M33",)}
REL = ("smallest", "largest", "middle")
SELECTORS = ("nearest tray", "farthest tray", "nearest fixture", "farthest fixture", "nearest robot",
             "farthest robot", "leftmost", "rightmost", "all")
SEATS = ("tray", "hole", "pocket", "on_bolt")
DEFAULT_DIR = os.environ.get("RC_LLM_DIR", "/weights/llm_parse")
TIMEOUT_S = float(os.environ.get("RC_LLM_TIMEOUT", "20"))
MAX_NEW_TOKENS = 200


# ------------------------------------------------------------------------------------------------ schema
def _norm_null(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in ("", "none", "null", "any"):
        return None
    return v


def _syn_size(v):
    """Harmless spelling variants of a size value: "smaller" -> "smallest", "medium" -> "middle", "m24x70" -> "M24"."""
    if not isinstance(v, str):
        return v
    w = v.strip().lower()
    m = re.fullmatch(r"m\s?(\d+)(\s*x\s*\d+)?", w)
    return "M" + m.group(1) if m else (_rel(w) or v)


def _syn_seat(v):
    if not isinstance(v, str):
        return v
    w = v.strip().lower().replace(" ", "_")
    return {"hex_pocket": "pocket", "hexagon": "pocket", "bore": "hole", "bin": "tray", "bolt": "on_bolt"}.get(w, w)


def _syn_sel(v):
    if not isinstance(v, str):
        return v
    w = v.strip().lower().replace("_", " ")
    w = re.sub(r"\b(closest|nearer|closer|near)\b", "nearest", w)
    w = re.sub(r"\b(furthest|further|farther|far)\b", "farthest", w)
    w = re.sub(r"\b(to|from|the)\b", "", w)
    w = re.sub(r"\b(arm|base|robot base)\b", "robot", w)
    w = {"left": "leftmost", "right": "rightmost", "both": "all", "each": "all", "every": "all"}.get(w.strip(), w)
    return " ".join(w.split())


ORDER_CUES = ("then", "first", "after", "before", "finally", "next", "afterwards", "afterward", "followed", "second",
              "last", "once", "step", "begin", "start", "finish", "end", "later", "prior", "until", "subsequently",
              "lastly", "firstly", "secondly", "order", "sequence", "when", "having", "followed")


def validate(obj, instruction: str | None = None) -> dict | None:
    """Strict check + canonical form. Returns None when the object does not fit the schema."""
    if not isinstance(obj, dict) or not isinstance(obj.get("goals"), list) or not isinstance(obj.get("ordered"), bool):
        return None
    if not 1 <= len(obj["goals"]) <= 4:
        return None
    digits = set(re.findall(r"\d+", instruction)) if instruction is not None else None
    words = set(re.findall(r"[a-z]+", instruction.lower())) if instruction is not None else None
    goals = []
    for g in obj["goals"]:
        if not isinstance(g, dict) or set(g) - {"part_kind", "size", "selector", "seat", "seat_size"}:
            return None
        kind, size, sel = g.get("part_kind"), _norm_null(g.get("size")), _norm_null(g.get("selector"))
        seat, ssz = g.get("seat"), _norm_null(g.get("seat_size"))
        size, ssz, seat, sel = _syn_size(size), _syn_size(ssz), _syn_seat(seat), _syn_sel(sel)
        if kind not in KINDS or seat not in SEATS:
            return None
        if size is not None and size not in M_SIZES[kind] + REL:
            return None
        if sel is not None and sel not in SELECTORS:
            return None
        if ssz is not None and ssz not in M_SIZES["bolt"] + REL:
            return None
        if digits is not None:  # an M-size the instruction never mentions is made up
            for s in (size, ssz):
                if s and s.startswith("M") and s[1:] not in digits:
                    return None
        # canonical seats
        if kind == "bolt":
            if seat == "on_bolt":
                return None
            seat = "tray" if seat == "tray" else "hole"
        elif kind == "nut" and seat == "hole":
            seat = "pocket"
        elif kind == "washer" and seat == "pocket":
            seat = "hole"
        if kind != "washer" or seat == "tray":
            ssz = None
        if words is not None and seat == "on_bolt" and not words & {"bolt", "bolts", "screw", "screws", "it"}:
            seat = "hole"  # no bolt is mentioned, so the washer goes over a hole
        goals.append({"part_kind": kind, "size": size, "selector": sel, "seat": seat, "seat_size": ssz})
    ordered = bool(obj["ordered"]) and len(goals) > 1
    if ordered and words is not None and not words & set(ORDER_CUES):
        ordered = False  # no order word anywhere in the instruction: plain "and" never fixes an order
    return {"goals": goals, "ordered": ordered}


# ------------------------------------------------------------------------------------------------ rules
_PART = {"bolt": "bolt", "bolts": "bolt", "screw": "bolt", "screws": "bolt", "nut": "nut", "nuts": "nut",
         "washer": "washer", "washers": "washer"}
_PLURALS = ("bolts", "nuts", "washers", "screws")
_TRAY = ("tray", "bin", "box", "container", "dish")
_HOLE = ("hole", "holes", "bore", "bores", "opening", "openings", "socket", "sockets", "slot", "slots", "fixture")
_POCKET = ("pocket", "pockets", "hex", "hexagonal", "hexagon", "hexagons", "recess", "recesses", "cavity", "nest",
           "seat", "seats")
_SMALL = ("smaller", "smallest", "shorter", "shortest", "thinner", "thinnest", "little", "littlest", "small",
          "short", "tiny", "tiniest", "narrower", "narrowest")
_LARGE = ("larger", "largest", "longer", "longest", "bigger", "biggest", "thicker", "thickest", "large", "big",
          "long", "wider", "widest")
_MID = ("middle", "medium", "mid", "intermediate", "midsize", "midsized")
_NEAR = ("nearer", "nearest", "closer", "closest")
_FAR = ("farther", "further", "farthest", "furthest")
_ALL = ("both", "two", "three", "all", "each", "every")
_ORDER = ("then", "first", "after", "before", "finally", "next", "afterwards", "followed", "second", "last", "once",
          "step")
_REFS = {"tray": "tray", "bin": "tray", "fixture": "fixture", "block": "fixture", "robot": "robot", "arm": "robot"}


def _rel(w):
    return "smallest" if w in _SMALL else "largest" if w in _LARGE else "middle" if w in _MID else None


def rule_parse(instruction: str) -> dict:
    """Deterministic keyword parser (the fallback). Always returns a dict; goals may be empty."""
    text = instruction.lower().replace("×", "x").replace("-", " ")
    text = re.sub(r"\bm\s?(\d+)\s*x\s*\d+", r"m\1", text)
    text = re.sub(r"\b(\d+)\s*mm\b", r"m\1", text)
    text = re.sub(r"\bsize m(\d+)", r"m\1", text)
    toks = re.findall(r"[a-z0-9]+|[,;.:]", text)
    ments = []
    for i, t in enumerate(toks):
        if t not in _PART:
            continue
        kind = _PART[t]
        size = sel = None
        prev = toks[max(0, i - 4):i]
        for w in reversed(prev):
            if w in _PART or w in (",", ";", ".", ":", "then", "and"):
                break
            if _rel(w):
                size = _rel(w)
                break
            m = re.fullmatch(r"m(\d+)", w)
            if m and "M" + m.group(1) in M_SIZES[kind]:
                size = "M" + m.group(1)
                break
            if w in ("leftmost", "left"):
                sel = "leftmost"
                break
            if w in ("rightmost", "right"):
                sel = "rightmost"
                break
        nxt = toks[i + 1:i + 6]
        span = 0  # tokens after the part word that belong to its position phrase
        for k, w in enumerate(nxt):
            if w in _NEAR or w in _FAR or (w == "next" and nxt[k + 1:k + 2] == ["to"]):
                ref = next(((j, _REFS[x]) for j, x in enumerate(toks[i + 2 + k:i + 8 + k]) if x in _REFS), None)
                if ref:
                    sel = ("farthest " if w in _FAR else "nearest ") + ref[1]
                    span = k + 2 + ref[0]
                break
            if w == "on" and nxt[k + 1:k + 3] in (["the", "left"], ["the", "right"]):
                sel = nxt[k + 2] + "most"
                span = k + 3
                break
            if w in _PART or w in (",", ";", "."):
                break
        if size is None and sel is None and (
                (t in _PLURALS and any(w in _ALL for w in toks[max(0, i - 4):i]))
                or toks[max(0, i - 1):i] in (["each"], ["every"])):
            sel = "all"
        ments.append({"kind": kind, "size": size, "sel": sel, "idx": i, "end": i + span})
    # a part word right after a seat preposition is a destination ("onto the M24 bolt"), not a part to move
    goals = []
    skip = set()
    pending = []
    for j, m in enumerate(ments):
        if j in skip:
            continue
        end = ments[j + 1]["idx"] if j + 1 < len(ments) else len(toks)
        seg = toks[m["end"] + 1:end]
        seat = ssz = None
        for k, w in enumerate(seg):
            if w in _TRAY:
                seat = "tray"
                break
            if w in _HOLE or w in _POCKET:
                seat = "pocket" if m["kind"] == "nut" else "hole"
                if m["kind"] == "washer":
                    for x in reversed(seg[max(0, k - 3):k]):
                        mm = re.fullmatch(r"m(\d+)", x)
                        ssz = _rel(x) or ("M" + mm.group(1) if mm else None)
                        if ssz:
                            break
                    if ssz is None and j + 1 < len(ments) and ments[j + 1]["kind"] == "bolt" and \
                            "for" in toks[m["idx"]:ments[j + 1]["idx"]][-4:]:
                        ssz = ments[j + 1]["size"]  # "the hole for the M16 bolt"
                        skip.add(j + 1)
                break
        if seat is None and m["kind"] in ("washer", "nut") and j + 1 < len(ments) and ments[j + 1]["kind"] == "bolt":
            between = toks[m["end"] + 1:ments[j + 1]["idx"]]
            on = [k for k, w in enumerate(between) if w in ("on", "onto", "over", "around")]
            if on and len(between) - on[-1] <= 5 and not any(
                    w in ("and", "then", ",", ";", ".") for w in between[on[-1]:]):
                seat, ssz = "on_bolt", ments[j + 1]["size"]
                # the bolt mention is consumed only if it has no seat of its own before the next part
                end2 = ments[j + 2]["idx"] if j + 2 < len(ments) else len(toks)
                if not any(w in _TRAY + _HOLE for w in toks[ments[j + 1]["idx"] + 1:end2]):
                    skip.add(j + 1)
        if seat is None:
            pending.append(m)
            continue
        for q in pending:  # "the M30 nut and the M24 nut in the tray": earlier parts share this seat
            qs = seat if seat == "tray" else "pocket" if q["kind"] == "nut" else "hole" if seat != "on_bolt" else None
            if qs:
                goals.append({"part_kind": q["kind"], "size": q["size"], "selector": q["sel"], "seat": qs,
                              "seat_size": None, "_idx": q["idx"]})
        pending = []
        goals.append({"part_kind": m["kind"], "size": m["size"], "selector": m["sel"], "seat": seat,
                      "seat_size": ssz if m["kind"] == "washer" else None, "_idx": m["idx"]})
    ordered = any(w in _ORDER for w in toks) and len(goals) > 1
    if len(goals) == 2:
        between = toks[goals[0]["_idx"]:goals[1]["_idx"]]
        once_rev = False
        if "once" in between:
            k = between.index("once")
            # "A. Once that is done, B" keeps the order; "B once A is in" reverses it
            once_rev = not any(w in ("that", "this", "it", "done", "finished", "complete", "completed")
                               for w in between[k + 1:k + 3])
        if "after" in between or once_rev or (toks and toks[0] == "before") or \
                ("first" in toks[goals[1]["_idx"]:] and "last" in between):
            goals.reverse()
    for g in goals:
        g.pop("_idx")
    return {"goals": goals, "ordered": ordered}


# ------------------------------------------------------------------------------------------------ LLM
SYSTEM = """You convert a robot task instruction into JSON. Reply with one JSON object only, no other text.

The cell has bolts (M16x50, M24x70, M30x100), nuts (M24, M30, M36), one M33 washer, and a fixture with a tray, three vertical holes (one per bolt size) and three hex pockets (one per nut size).

Format: {"ordered": true|false, "goals": [{"part_kind": ..., "size": ..., "selector": ..., "seat": ..., "seat_size": ...}]}
- One goal per part that must be moved. A bolt named only as the place for a washer is not a goal.
- part_kind: "bolt" (also screw), "nut", "washer".
- size, the part's own size: "M16", "M24", "M30", "M33", "M36" when a number is given (M24x70 or 24 mm -> "M24"); "smallest" (smaller, shorter, little, tiny, thinner); "largest" (larger, bigger, longer, thicker, wider); "middle" (medium, mid-sized, intermediate); else null.
- selector, a position: "nearest tray", "farthest tray", "nearest fixture", "farthest fixture", "nearest robot" (robot, arm, base), "farthest robot", "leftmost", "rightmost"; "all" for both / each / every / all / the two parts of that kind; else null.
- seat: "tray" (tray, bin, container); "hole" for a bolt going into the fixture (hole, bore, opening, socket, slot, where it belongs); "pocket" for a nut going into the fixture (hex pocket, hexagon, hex seat, recess, slot, even if it says hole); for a washer: "tray", "hole" (laid over a hole or bore) or "on_bolt" (put over or onto a bolt).
- seat_size: only for a washer with seat "hole" or "on_bolt": the size of that hole or bolt ("M16", "M24", "M30", "smallest", "largest", "middle"); else null.
- ordered: true only if the instruction fixes an order (then, first, before, after, once, next, followed by, steps). With plain "and" it is false.
- List goals in the order they must be DONE. "Do B after doing A" and "Before doing B, do A" both mean A first."""


def _g(kind, size=None, selector=None, seat="tray", seat_size=None):
    return {"part_kind": kind, "size": size, "selector": selector, "seat": seat, "seat_size": seat_size}


FEWSHOT = [
    ("Pick up the bolt and place it in the tray.", False, [_g("bolt")]),
    ("Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
     True, [_g("bolt", "smallest", None, "hole"), _g("nut", None, None, "pocket")]),
    ("Seat the nut in its hex pocket and the smaller bolt in its hole.", False,
     [_g("nut", None, None, "pocket"), _g("bolt", "smallest", None, "hole")]),
    ("Put the nut in the hole that matches its size.", False, [_g("nut", None, None, "pocket")]),
    ("Seat the M30 nut in its pocket after inserting the M24x70 bolt into its hole.", True,
     [_g("bolt", "M24", None, "hole"), _g("nut", "M30", None, "pocket")]),
    ("Put both bolts in the tray.", False, [_g("bolt", None, "all", "tray")]),
    ("Before placing the washer in the tray, put the nut nearest the robot in its pocket.", True,
     [_g("nut", None, "nearest robot", "pocket"), _g("washer", None, None, "tray")]),
    ("Drop the M33 washer on the middle hole.", False, [_g("washer", "M33", None, "hole", "middle")]),
    ("First put the M24 bolt in the tray, then place the washer over the standing bolt.", True,
     [_g("bolt", "M24", None, "tray"), _g("washer", None, None, "on_bolt")]),
    ("Insert the longer bolt into its hole, then place the washer onto the M16 bolt.", True,
     [_g("bolt", "largest", None, "hole"), _g("washer", None, None, "on_bolt", "M16")]),
    ("Move the middle nut to the tray and put the bolt farthest from the tray in its matching hole.", False,
     [_g("nut", "middle", None, "tray"), _g("bolt", None, "farthest tray", "hole")]),
    ("First drop the leftmost bolt into the tray, then set each nut in its hex pocket.", True,
     [_g("bolt", None, "leftmost", "tray"), _g("nut", None, "all", "pocket")]),
    ("Put the washer onto the bolt and the larger nut in the tray.", False,
     [_g("washer", None, None, "on_bolt"), _g("nut", "largest", None, "tray")]),
    ("Seat the longer bolt in its hole and place the nut closest to the fixture in the tray.", False,
     [_g("bolt", "largest", None, "hole"), _g("nut", None, "nearest fixture", "tray")]),
]


def _dump(ordered, goals):
    return json.dumps({"ordered": ordered, "goals": goals}, separators=(",", ":"))


# Sentence shapes the rule parser returns nothing (or one goal of two) for; used by the "extra" and "hint" prompts.
EXTRA_SHOTS = [
    ("Make sure the hex pocket ends up with the larger nut in it.", False, [_g("nut", "largest", None, "pocket")]),
    ("In the tray is where I want the smaller of the bolts.", False, [_g("bolt", "smallest", None, "tray")]),
    ("Its hole is waiting for the bolt, and so is the hex pocket for the nut.", False,
     [_g("bolt", None, None, "hole"), _g("nut", None, None, "pocket")]),
    ("What I need on top of the standing bolt is the washer.", False, [_g("washer", None, None, "on_bolt")]),
]
HINT_NOTE = ("\n\nEach instruction comes with the guess of a simple keyword parser. The guess is often right, but it "
             "can be empty, miss a goal or miss a size word. Use the instruction to confirm or correct it.")


def rule_guess(instruction: str) -> str:
    r = validate(rule_parse(instruction))
    return "none" if r is None else _dump(r["ordered"], r["goals"])


def build_messages(instruction: str, variant: str = "base") -> list[dict]:
    """variant "base": the original prompt. "extra": + EXTRA_SHOTS. "hint": + EXTRA_SHOTS, and every instruction
    (examples too) is shown with the rule parser's guess."""
    shots = list(FEWSHOT)
    if variant != "base":
        for i, x in enumerate(EXTRA_SHOTS):  # spread through the examples
            shots.insert(3 + 4 * i, x)

    def user(t):
        return t.strip() if variant != "hint" else f"Instruction: {t.strip()}\nParser guess: {rule_guess(t)}"

    msgs = [{"role": "system", "content": SYSTEM + (HINT_NOTE if variant == "hint" else "")}]
    for text, ordered, goals in shots:
        msgs += [{"role": "user", "content": user(text)}, {"role": "assistant", "content": _dump(ordered, goals)}]
    msgs.append({"role": "user", "content": user(instruction)})
    return msgs


def extract_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except Exception:
        return None


def _vocab_tokens(instruction: str) -> list[str]:
    text = instruction.lower().replace("\u00d7", "x").replace("-", " ")
    return re.findall(r"[a-z0-9]+", text)


_VOCAB = None


def in_vocab(instruction: str) -> bool:
    """True when every word of the instruction is one the rule parser was developed on (rule_vocab.json: the
    words of the dev set, the public pools and the prompt examples). Such wording goes to the rules; anything
    with a new word goes to the LLM."""
    global _VOCAB
    if _VOCAB is None:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rule_vocab.json")) as f:
                _VOCAB = set(json.load(f))
        except Exception:
            _VOCAB = set()
    return bool(_VOCAB) and all(t in _VOCAB for t in _vocab_tokens(instruction))


def combine(instruction: str, llm_fn, mode: str = "hybrid") -> dict:
    """mode "hybrid": known wording -> rules; new wording -> LLM, rules if the LLM output is invalid.
    mode "llm": always LLM, rules if invalid. mode "rules": rules only. mode "assist": the LLM confirms or corrects
    the rules' guess (prompt "hint"), or reads the instruction alone when the rules return nothing (prompt "extra");
    rules if the LLM output is invalid. llm_fn(text[, variant]) -> validated dict or None."""
    rules = validate(rule_parse(instruction))
    if mode == "assist":
        res = llm_fn(instruction, "extra" if rules is None else "hint")
        if res is not None:
            return dict(res, source="llm")
        return dict(rules or {"goals": [], "ordered": False}, source="rules_fallback")
    if mode == "rules" or (mode == "hybrid" and rules is not None and in_vocab(instruction)):
        res = rules or {"goals": [], "ordered": False}
        return dict(res, source="rules")
    res = llm_fn(instruction)
    if res is not None:
        return dict(res, source="llm")
    return dict(rules or {"goals": [], "ordered": False}, source="rules_fallback")


class Normaliser:
    def __init__(self, model_dir: str | None = None, device: str | None = None, timeout_s: float = TIMEOUT_S,
                 mode: str | None = None):
        self.mode = mode or os.environ.get("RC_LLM_MODE", "hybrid")
        self.model_dir = model_dir or DEFAULT_DIR
        self.device = device
        self.timeout_s = timeout_s
        self.model = self.tok = None
        self.load_error = None
        self.load_s = None
        self.cache: dict[str, dict] = {}
        self.stats = {"llm": 0, "rules": 0, "rules_fallback": 0, "last_s": None}
        self._lock = threading.Lock()
        self._prefix = None
        self.use_prefix_cache = os.environ.get("RC_LLM_PREFIX_CACHE", "1") == "1"
        self.cache_error = None

    def load(self) -> bool:
        """Load once. False (and load_error set) when the LLM cannot be used; parse() then uses the rules."""
        if self.model is not None:
            return True
        if self.load_error is not None:
            return False
        if os.environ.get("RC_LLM_DISABLE") == "1" or not os.path.isdir(self.model_dir):
            self.load_error = f"no model folder at {self.model_dir}"
            return False
        try:
            t = time.time()
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.tok = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_dir, local_files_only=True,
                dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
            self.device = dev
            self.load_s = round(time.time() - t, 2)
            return True
        except Exception as e:  # any load problem -> rules
            self.model = self.tok = None
            self.load_error = f"{type(e).__name__}: {e}"
            return False

    def _render(self, instruction: str, variant: str = "base") -> str:
        try:
            return self.tok.apply_chat_template(build_messages(instruction, variant), tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(build_messages(instruction, variant), tokenize=False,
                                                add_generation_prompt=True)

    def _prefix_cache(self, variant: str = "base"):
        """Key/value cache of the fixed part of the prompt (system text + few-shot examples), computed once.
        Each call then only runs the new instruction and the answer through the model."""
        import torch

        if self._prefix is None:
            self._prefix = {}
        if variant not in self._prefix:
            a = self.tok(self._render("Put the bolt in the tray.", variant), return_tensors="pt")["input_ids"][0]
            b = self.tok(self._render("Seat each nut.", variant), return_tensors="pt")["input_ids"][0]
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            ids = a[:n].unsqueeze(0).to(self.device)
            with torch.inference_mode():
                pkv = self.model(input_ids=ids, use_cache=True).past_key_values
            self._prefix[variant] = (ids, pkv)
        return self._prefix[variant]

    def generate(self, instruction: str, variant: str = "base") -> str:
        import copy

        import torch

        enc = self.tok(self._render(instruction, variant), return_tensors="pt").to(self.device)
        kw = dict(do_sample=False, max_new_tokens=MAX_NEW_TOKENS, max_time=self.timeout_s,
                  pad_token_id=self.tok.eos_token_id, temperature=None, top_p=None, top_k=None)
        out = None
        if self.use_prefix_cache:
            try:
                ids, pkv = self._prefix_cache(variant)
                n = ids.shape[1]
                if enc["input_ids"].shape[1] > n and torch.equal(enc["input_ids"][:, :n], ids):
                    with torch.inference_mode():
                        out = self.model.generate(**enc, past_key_values=copy.deepcopy(pkv), **kw)
            except Exception as e:  # cache path not supported by this transformers build: plain call
                self.use_prefix_cache = False
                self.cache_error = f"{type(e).__name__}: {e}"
                out = None
        if out is None:
            with torch.inference_mode():
                out = self.model.generate(**enc, **kw)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _llm(self, instruction: str, variant: str = "base") -> dict | None:
        if not self.load():
            return None
        box = {}

        def run():
            try:
                box["text"] = self.generate(instruction, variant)
            except Exception as e:
                box["err"] = f"{type(e).__name__}: {e}"

        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(self.timeout_s + 5)  # generate() stops itself at timeout_s; this is the hard backstop
        if th.is_alive() or "text" not in box:
            return None
        res = validate(extract_json(box["text"]), instruction)
        if res is not None:
            res["raw"] = box["text"]
        return res

    def parse(self, instruction: str, scene_parts=None) -> dict:
        key = " ".join(instruction.split())
        with self._lock:
            if key not in self.cache:
                t = time.time()
                res = combine(key, self._llm, self.mode)
                res.pop("raw", None)
                self.stats[res["source"]] += 1
                self.stats["last_s"] = round(time.time() - t, 3)
                self.cache[key] = res
            res = json.loads(json.dumps(self.cache[key]))
        return resolve_sizes(res, scene_parts) if scene_parts else res


def resolve_sizes(res: dict, scene_parts) -> dict:
    """Optional: scene_parts = part ids seen in the scene, e.g. ["bolt_m16x50", "bolt_m30x100", "nut_m24"].
    Turns smallest / largest / middle into an M-size when the sizes of that kind are known. Deterministic."""
    by = {}
    for p in scene_parts:
        m = re.match(r"(bolt|nut|washer)\D*(\d+)", str(p).lower())
        if m:
            by.setdefault(m.group(1), set()).add(int(m.group(2)))
    for g in res["goals"]:
        sizes = sorted(by.get(g["part_kind"], ()))
        if g["size"] in REL and sizes:
            pick = {"smallest": sizes[0], "largest": sizes[-1], "middle": sizes[len(sizes) // 2]}[g["size"]]
            g["size_rel"], g["size"] = g["size"], f"M{pick}"
    return res


_DEFAULT: Normaliser | None = None


def parse(instruction: str, scene_parts=None) -> dict:
    """Module-level entry point: one shared Normaliser, model loaded on first call (or call warmup() at start)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Normaliser()
    return _DEFAULT.parse(instruction, scene_parts)


def warmup() -> dict:
    """Load the model and run one instruction, so the first real call is fast. Returns load info."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Normaliser()
    ok = _DEFAULT.load()
    t = time.time()
    r = _DEFAULT._llm("Stow the hex nut in the bin.") if ok else None  # goes through the model, not the rules
    if ok and _DEFAULT.mode == "assist":  # build both prompts' prefix caches now, not inside the first episode
        _DEFAULT._llm("Stow the hex nut in the bin.", "hint")
        r = _DEFAULT._llm("The bin is where the hex nut belongs.", "extra")
    return {"llm": ok, "load_s": _DEFAULT.load_s, "load_error": _DEFAULT.load_error,
            "first_call_s": round(time.time() - t, 3), "llm_output_valid": r is not None, "mode": _DEFAULT.mode}


if __name__ == "__main__":
    import sys

    print(json.dumps(warmup()))
    for s in sys.argv[1:]:
        print(json.dumps(parse(s)))
