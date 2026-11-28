"""Off-pool instruction wordings for the phrasing test (open problem 5).

Writes phrasings.json: {"mild": {task key: [wordings]}, "hard": {task key: [wordings]}} for the 2 public tasks and
the 16 dev tasks. The engine's eval profile swaps a task's pool for these (`instructions`, variation.py:83).

mild = the public sentence shapes with verbs and nouns the public pools do not use (what RULES.md promises:
       "Hidden tasks phrase instructions the same way").
hard = other sentence shapes: destination before the part, "the smaller one", passive, "goes in / belongs in".
       An upper bound, not a forecast.
Every wording names parts by kind, size or order only (RULES.md), keeps the task's meaning, and adds no order
word to an unordered task.
"""
import json
from pathlib import Path


def tray(p):
    return {
        "mild": [f"Transfer the {p} to the tray.", f"Lift the {p} and deposit it in the tray.",
                 f"Take the {p} and leave it in the tray.", f"Get the {p} into the tray."],
        "hard": [f"The tray is where the {p} belongs; put it there.", f"Into the tray goes the {p}.",
                 f"The {p} should end up resting inside the tray.",
                 f"Clear the {p} off the table by placing it in the tray."],
    }


def seat(p, seat_, size=None):
    """One part into its own seat. size: None, 'smaller' or 'larger' (a second part of the kind is a decoy)."""
    s = f"{size} " if size else ""
    alt = {"smaller": "littler", "larger": "bigger", None: ""}[size]
    a = f"{alt} " if alt else ""
    mild = [f"Fit the {s}{p} into the {seat_} that matches its size.", f"Slot the {a}{p} into its matching {seat_}.",
            f"Push the {s}{p} into its {seat_}.", f"Lower the {s}{p} into the {seat_} of its size."]
    if size:
        hard = [f"Of the two {p}s, the {size} one goes in the {seat_} of its size.",
                f"The {seat_} that matches the {size} {p} is where it goes.",
                f"There are two {p}s; take the {size} and insert it in its {seat_}.",
                f"The {size} {p} belongs in its {seat_}."]
    else:
        hard = [f"The {seat_} of its size is where the {p} goes.", f"Find the {seat_} that fits the {p} and insert it.",
                f"The {p} belongs in its {seat_}.", f"Its matching {seat_} should end up holding the {p}."]
    return {"mild": mild, "hard": hard}


def two(bolt="bolt"):
    """Bolt into its hole and nut into its pocket, no order."""
    return {
        "mild": [f"Fit the {bolt} into the hole that matches its size and set the nut into the hex pocket that matches its size.",
                 f"Slot the {bolt} into its matching hole and drop the nut into its matching hex pocket.",
                 f"Push the {bolt} into its hole and lay the nut in its hex pocket.",
                 f"Lower the nut into its hex pocket and the {bolt} into its hole."],
        "hard": [f"The nut belongs in its hex pocket, and the {bolt} in its hole.",
                 f"Find the hole that fits the {bolt} and insert it, and find the hex pocket that fits the nut and seat it.",
                 f"Both the nut and the {bolt} need seating: the nut in its hex pocket, the bolt in its hole.",
                 f"The hole of its size takes the {bolt}; the hex pocket of its size takes the nut."],
    }


def ordered(first, f_seat, second, s_seat):
    return {
        "mild": [f"Fit the {first} into its {f_seat} first, then set the {second} into its {s_seat}.",
                 f"Start by slotting the {first} into its {f_seat}, then lower the {second} into its {s_seat}.",
                 f"Push the {first} into its {f_seat} first, then drop the {second} into its {s_seat}."],
        "hard": [f"Seat the {second} in its {s_seat} only after the {first} is in its {f_seat}.",
                 f"Before putting the {second} in its {s_seat}, put the {first} in its {f_seat}.",
                 f"The {first} goes into its {f_seat} first; the {second} follows into its {s_seat}."],
    }


TASKS = {
    "bolt_to_tray#0": tray("bolt"),
    "bolt_to_tray#1": tray("washer"),
    "bolt_and_nut_to_fixture": two("smaller bolt"),
    "g_b16_tray": tray("bolt"),
    "g_n30_tray": tray("nut"),
    "g_b24_hole": seat("bolt", "hole"),
    "g_b16_hole_d24": seat("bolt", "hole", "smaller"),
    "g_b30_hole_d16": seat("bolt", "hole", "larger"),
    "syn_two_bolts": seat("bolt", "hole", "larger"),
    "g_n30_pocket": seat("nut", "hex pocket"),
    "syn_nut24_pocket": seat("nut", "hex pocket"),
    "g_n24_pocket_d36": seat("nut", "hex pocket", "smaller"),
    "g_n36_pocket_d24": seat("nut", "hex pocket", "larger"),
    "g_b16n24": two(),
    "syn_bolt_nut_big": two(),
    "g_b24n36_bf": ordered("bolt", "hole", "nut", "hex pocket"),
    "g_b30n30_nf": ordered("nut", "hex pocket", "bolt", "hole"),
    "g_w33_on_b30": {
        "mild": ["Drop the washer onto the bolt.", "Fit the washer over the upright bolt.",
                 "Thread the washer onto the standing bolt.", "Lower the washer onto the bolt."],
        "hard": ["The bolt needs the washer on it; put it there.", "The washer goes over the shank of the standing bolt.",
                 "The standing bolt should end up wearing the washer.", "Onto the bolt goes the washer."],
    },
    "syn_washer_hole": {
        "mild": ["Lay the washer flat over the biggest hole.", "Set the washer down flat on top of the largest hole.",
                 "Rest the washer flat over the largest hole.", "Leave the washer lying flat over the largest hole."],
        "hard": ["The largest hole should have the washer lying flat over it.",
                 "Find the largest hole and rest the washer flat on it.",
                 "Cover the largest hole with the washer, lying flat.",
                 "Over the largest hole is where the washer goes, flat."],
    },
}

if __name__ == "__main__":
    out = {arm: {t: v[arm] for t, v in TASKS.items()} for arm in ("mild", "hard")}
    Path(__file__).with_name("phrasings.json").write_text(json.dumps(out, indent=1) + "\n")
    print({arm: sum(len(v) for v in d.values()) for arm, d in out.items()}, "wordings,", len(TASKS), "task keys")
