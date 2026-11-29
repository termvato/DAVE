"""Draws the two diagrams in SYSTEM.md (how the submitted policy works).

Usage: python3 tools/system_diagram.py [OUT_DIR]     (default: assets/)
Writes system_policy_loop.svg and system_replay_checks.svg. The replay figure computes its chunk and check
positions with the same rule as Agent.twin_script, so change the constants here if that rule changes.
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- shared diagram classes
# Colours come from --d-* variables: the page maps them to its tokens, the standalone files define them.
DIAGRAM_CSS = """
.d-box{fill:var(--d-panel);stroke:var(--d-line);stroke-width:1.2}
.d-eval{fill:var(--d-panel2);stroke:var(--d-line);stroke-width:1.2}
.d-bound{fill:none;stroke:var(--d-muted);stroke-width:1.2;stroke-dasharray:6 5}
.d-t{fill:var(--d-fg);font-family:var(--d-head);font-size:14px;font-weight:600}
.d-n{fill:var(--d-muted);font-family:var(--d-head);font-size:14px;font-weight:600}
.d-l{fill:var(--d-fg);font-family:var(--d-body);font-size:11.5px}
.d-s{fill:var(--d-muted);font-family:var(--d-body);font-size:11px}
.d-m{fill:var(--d-muted);font-family:var(--d-mono);font-size:10.5px}
.d-a{fill:none;stroke:var(--d-fg);stroke-width:1.5}
.d-ah{fill:var(--d-fg)}
.d-dash{fill:none;stroke:var(--d-muted);stroke-width:1.2;stroke-dasharray:3 4}
.d-loop{fill:none;stroke:var(--d-accent);stroke-width:2.2}
.d-ahl{fill:var(--d-accent)}
.d-lt{fill:var(--d-accent);font-family:var(--d-body);font-size:12px;font-weight:600}
.d-pill{fill:var(--d-learnsoft);stroke:var(--d-learn);stroke-width:1}
.d-pt{fill:var(--d-learn);font-family:var(--d-body);font-size:10.5px;font-weight:600}
.d-free{fill:var(--d-panel);stroke:var(--d-line);stroke-width:1.2}
.d-guard{fill:var(--d-accentsoft);stroke:var(--d-accent);stroke-width:1.2}
.d-tick{stroke:var(--d-fg);stroke-width:1.2}
.d-chk{fill:var(--d-accent);stroke:none}
"""

LIGHT = dict(bg="#f4f6f8", panel="#ffffff", panel2="#e7edf3", fg="#18212b", muted="#586675", line="#c0cad5",
             accent="#bd3f0b", accentsoft="#fde6d8", learn="#0d6b67", learnsoft="#d8f0ed")
DARK = dict(bg="#12161b", panel="#1a2027", panel2="#232c36", fg="#e6ebf0", muted="#9aa7b4", line="#3b4653",
            accent="#ff9f5a", accentsoft="#4a2a16", learn="#5fd4c8", learnsoft="#143a37")


def vars_css(pal):
    return ";".join(f"--d-{k}:{v}" for k, v in pal.items())


STANDALONE_FONTS = ("--d-head:system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;"
                    "--d-body:system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;"
                    "--d-mono:ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace")


def standalone(body, w, h, label):
    style = (f"svg{{{vars_css(LIGHT)};{STANDALONE_FONTS}}}"
             f"@media (prefers-color-scheme:dark){{svg{{{vars_css(DARK)}}}}}"
             f".d-bg{{fill:var(--d-bg)}}" + DIAGRAM_CSS.replace("\n", ""))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{label}">\n<title>{label}</title>\n<style>{style}</style>\n'
            f'<rect class="d-bg" x="0" y="0" width="{w}" height="{h}"/>\n{body}\n</svg>\n')


def inline(body, w, h, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}">\n{body}\n</svg>'


# ---------------------------------------------------------------- figure 1: the loop
W1, H1 = 1084, 530
BX = [22, 302, 582, 862]      # stage box left edges
BW, BY, BH = 200, 190, 184    # box width, top, height
ARROW_Y = BY + 92


def stage(i, title, files, lines, extra=""):
    x = BX[i]
    out = [f'<rect class="d-box" x="{x}" y="{BY}" width="{BW}" height="{BH}" rx="8"/>',
           f'<text x="{x + 14}" y="{BY + 27}"><tspan class="d-n">{i + 1}</tspan>'
           f'<tspan class="d-t" dx="7">{title}</tspan></text>']
    y = BY + 46
    for f in files:
        out.append(f'<text class="d-m" x="{x + 14}" y="{y}">{f}</text>')
        y += 14
    for ly, text, cls in lines:
        out.append(f'<text class="{cls}" x="{x + 14}" y="{BY + ly}">{text}</text>')
    return "\n".join(out) + extra


def gap_label(cx, lines):
    y = ARROW_Y - 14 - 14 * (len(lines) - 1)
    out = []
    for t in lines:
        out.append(f'<text class="d-s" x="{cx}" y="{y}" text-anchor="middle">{t}</text>')
        y += 14
    return "\n".join(out)


def fig1():
    p = []
    p.append('<defs>'
             '<marker id="ah1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path class="d-ah" d="M0,0 L10,5 L0,10 z"/></marker>'
             '<marker id="ah1l" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
             'orient="auto-start-reverse"><path class="d-ahl" d="M0,0 L10,5 L0,10 z"/></marker>'
             '</defs>')
    # evaluator
    p.append('<rect class="d-eval" x="22" y="16" width="1040" height="54" rx="8"/>')
    p.append('<text class="d-t" x="38" y="39">Organisers\' evaluator</text>')
    p.append('<text class="d-s" x="38" y="57">MuJoCo cell, 20 steps a second, 1,200 steps (60 s) per run. '
             'It calls /act and applies the moves it gets back.</text>')
    # boundary of our code
    p.append('<rect class="d-bound" x="8" y="146" width="1068" height="368" rx="10"/>')
    p.append('<text class="d-s" x="22" y="500">Our submission, rcpolicy/: policy.py passes each /act call '
             'to agent.py.</text>')
    # observation arrows down, action arrow up
    for x in (122, 402, 902):
        p.append(f'<line class="d-a" x1="{x}" y1="70" x2="{x}" y2="{BY - 2}" marker-end="url(#ah1)"/>')
    p.append(f'<line class="d-a" x1="1022" y1="{BY}" x2="1022" y2="72" marker-end="url(#ah1)"/>')
    p.append('<text class="d-l" x="132" y="100">instruction,</text><text class="d-l" x="132" y="115">goal image</text>')
    p.append('<text class="d-l" x="412" y="100">wrist, left, right</text>'
             '<text class="d-l" x="412" y="115">camera images</text>')
    p.append('<text class="d-l" x="892" y="100" text-anchor="end">joint angles,</text>'
             '<text class="d-l" x="892" y="115" text-anchor="end">gripper reading</text>')
    p.append('<text class="d-l" x="1012" y="93" text-anchor="end">up to 16</text>'
             '<text class="d-l" x="1012" y="108" text-anchor="end">joint moves</text>'
             '<text class="d-l" x="1012" y="123" text-anchor="end">+ gripper</text>')
    # stages
    p.append(stage(0, "Read the task", ["task_parse.py, normalise.py"], [
        (84, "instruction → wanted moves", "d-l"),
        (103, "(rules, no language model)", "d-s"),
        (128, "goal image → seats to fill", "d-l"),
    ]))
    pill = (f'<rect class="d-pill" x="{BX[1] + 14}" y="{BY + 95}" width="150" height="19" rx="9.5"/>'
            f'<text class="d-pt" x="{BX[1] + 89}" y="{BY + 108}" text-anchor="middle">learned net, 11 classes</text>')
    p.append(stage(1, "See the scene", ["segnet.py, perception.py,", "sidecam.py, r2c.py"], [
        (88, "wrist image → part masks", "d-l"),
        (136, "masks + geometry → 3D poses", "d-l"),
        (155, "side cameras, mesh fit refine", "d-l"),
    ], pill))
    p.append(stage(2, "Plan in the twin", ["twin.py, bexpert/,", "vendor_engine/"], [
        (88, "twin = our simulator copy,", "d-l"),
        (105, "set to the seen world", "d-l"),
        (126, "scripted expert does the job", "d-l"),
        (147, "tested in 3 shifted twins", "d-l"),
        (168, "then retimed for speed", "d-l"),
    ]))
    p.append(stage(3, "Replay and compare", ["agent.py, motion.py"], [
        (84, "send the plan in chunks:", "d-l"),
        (101, "16 steps, 4 near contact", "d-l"),
        (126, "after each chunk: do joints", "d-l"),
        (143, "and gripper match the twin?", "d-l"),
        (168, "yes → next chunk", "d-l"),
    ]))
    # stage to stage arrows with what flows
    for i in range(3):
        x1, x2 = BX[i] + BW, BX[i + 1] - 2
        p.append(f'<line class="d-a" x1="{x1}" y1="{ARROW_Y}" x2="{x2}" y2="{ARROW_Y}" marker-end="url(#ah1)"/>')
    p.append(gap_label(262, ["wanted", "moves"]))
    p.append(gap_label(542, ["world:", "fixture,", "part poses,", "goals"]))
    p.append(gap_label(822, ["plan:", "moves +", "expected", "readings"]))
    # the loop back
    yb = BY + BH
    p.append(f'<path class="d-loop" d="M962,{yb} V{yb + 50} H402 V{yb + 3}" marker-end="url(#ah1l)"/>')
    p.append(f'<text class="d-lt" x="682" y="{yb + 40}" text-anchor="middle">no match, or plan done but the run '
             f'is not over: lift, look again, re-plan</text>')
    # fixer
    p.append(f'<line class="d-dash" x1="682" y1="{yb + 51}" x2="682" y2="{yb + 70}"/>')
    p.append(f'<rect class="d-box" x="522" y="{yb + 70}" width="320" height="50" rx="8"/>')
    p.append(f'<text x="536" y="{yb + 90}"><tspan class="d-m">fixer.py</tspan>'
             f'<tspan class="d-l" dx="8">counts stalls; after repeated ones it</tspan></text>')
    p.append(f'<text class="d-l" x="536" y="{yb + 107}">changes how the next look and read are done</text>')
    return "\n".join(p)


# ---------------------------------------------------------------- figure 2: replay checks, drawn from the rule
PHASES = [("approach", 44, False), ("descend", 12, True), ("close", 10, False), ("transit", 60, False),
          ("insert", 28, True), ("release", 8, True), ("retreat", 30, False)]
TRANSIT_TAIL = 20     # agent.py: last 20 steps of a transit are guarded
CHECK_AFTER = 8       # agent.py: grasp check 8 steps after the gripper is told to close
W2, H2 = 1084, 206
X0, X1 = 22, 1062


def chunking():
    n = sum(s for _, s, _ in PHASES)
    guard = [False] * n
    starts, a = [], 0
    close_at = None
    for name, s, g in PHASES:
        starts.append((name, a, a + s))
        if g:
            guard[a:a + s] = [True] * s
        if name == "transit":
            guard[a + s - TRANSIT_TAIL:a + s] = [True] * TRANSIT_TAIL
        if name == "close":
            close_at = a
        a += s
    checks = {close_at + CHECK_AFTER}
    bounds, i = [0], 0
    while i < n:                      # same rule as Agent.twin_script
        k = min(16, n - i)
        if any(guard[i:i + k]):
            k = min(k, 4)
        cut = [c for c in checks if i < c <= i + k]
        if cut:
            k = min(cut) - i
        i += k
        bounds.append(i)
    return n, guard, starts, bounds, close_at + CHECK_AFTER


def fig2():
    n, guard, starts, bounds, check = chunking()
    sx = lambda s: X0 + (X1 - X0) * s / n
    p = []
    p.append(f'<text class="d-s" x="{X0}" y="24">Example plan for one part: {n} steps = {n / 20:.1f} s. '
             f'Phase lengths are made up; the chunk and check positions follow the code\'s rule.</text>')
    ys, hs = 66, 34
    # free / guarded runs
    run_start = 0
    for s in range(1, n + 1):
        if s == n or guard[s] != guard[run_start]:
            cls = "d-guard" if guard[run_start] else "d-free"
            p.append(f'<rect class="{cls}" x="{sx(run_start):.1f}" y="{ys}" width="{sx(s) - sx(run_start):.1f}" '
                     f'height="{hs}"/>')
            run_start = s
    # phase names and separators
    for name, a, b in starts:
        p.append(f'<text class="d-l" x="{(sx(a) + sx(b)) / 2:.1f}" y="{ys - 9}" text-anchor="middle">{name}</text>')
        if a:
            p.append(f'<line class="d-dash" x1="{sx(a):.1f}" y1="{ys - 4}" x2="{sx(a):.1f}" y2="{ys + hs}"/>')
    # chunk boundaries = points where the arm's readings are compared with the twin
    for b in bounds[1:]:
        p.append(f'<line class="d-tick" x1="{sx(b):.1f}" y1="{ys + hs}" x2="{sx(b):.1f}" y2="{ys + hs + 12}"/>')
    yl = ys + hs + 30
    p.append(f'<text class="d-s" x="{sx(16):.1f}" y="{yl}" text-anchor="middle">16 steps per chunk</text>')
    mid_guard = (106 + 162) / 2
    p.append(f'<text class="d-s" x="{sx(mid_guard):.1f}" y="{yl}" text-anchor="middle">near contact (tinted): '
             f'4 steps per chunk, tighter joint limit</text>')
    # grasp check
    cx, cy = sx(check), ys + hs + 6
    p.append(f'<path class="d-chk" d="M{cx:.1f},{cy - 7} l7,7 l-7,7 l-7,-7 z"/>')
    p.append(f'<line class="d-dash" x1="{cx:.1f}" y1="{cy + 8}" x2="{cx:.1f}" y2="{yl + 22}"/>')
    p.append(f'<text class="d-lt" x="{cx - 8:.1f}" y="{yl + 38}">grasp check, {CHECK_AFTER} steps after closing: '
             f'did the gripper stop on a part, or close on air?</text>')
    p.append(f'<text class="d-s" x="{X1}" y="{yl + 38}" text-anchor="end">each tick = one comparison with the twin</text>')
    return "\n".join(p), bounds


FIG1 = fig1()
FIG2, BOUNDS = fig2()
L1 = ("One run inside the DAVE policy: read the task, see the scene, plan in a copy of the simulator, replay the "
      "plan while comparing readings with the copy, and look again when they stop matching.")
L2 = ("How a plan is replayed: chunks of 16 steps in free motion, 4 steps near contact, a comparison with the "
      "twin after every chunk and a grasp check 8 steps after the gripper closes.")

(OUT / "system_policy_loop.svg").write_text(standalone(FIG1, W1, H1, L1))
(OUT / "system_replay_checks.svg").write_text(standalone(FIG2, W2, H2, L2))
print("wrote", OUT / "system_policy_loop.svg", "and", OUT / "system_replay_checks.svg")
