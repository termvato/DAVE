"""Watch other Reality Check teams' public GitHub and Hugging Face repos. Read-only.

Re-runs the searches, diffs against state.json, and for each NEW relevant repo, NEW commit or NEW model/dataset
revision appends a line to rivals_log.md and posts a one-line summary to Discord (notifier.notify, who="intel").
Uses only the standard library, the logged-in `gh` CLI (GET requests only) and urllib against the public HF API.
Never stars, forks, comments or writes anywhere except the three local files next to this script.

  python tracks/D_eval/intel/watch_rivals.py              # one pass
  python tracks/D_eval/intel/watch_rivals.py --loop 900   # every 15 min until killed
  python tracks/D_eval/intel/watch_rivals.py --quiet      # update state and log, no Discord
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from notifier import notify  # noqa: E402

STATE = HERE / "state.json"
LOG = HERE / "rivals_log.md"
SINCE = "2026-11-20"  # ignore anything created before this on HF searches

OURS = re.compile(r"^(termvato/DAVE(-policy)?|DAVE-realityhack/.*)$", re.I)
# found by the searches but not Reality Check entries (checked by hand 28 Nov)
IGNORE = {"686f6c61/radar-huggingface-dataset", "EsisarProjects/CommandePredictiveRobotique", "Ezzaim02/Robotique",
          "GaelL-33/Vision_robotique_final_project", "Jhidown/Projet-Bras-robotique",
          "JithinLalPradeepK/fr3-duo-gello-teleop", "Odia14/Connect-4", "Robopoly/kit_bras_robotique",
          "aryapandey0622-ctrl/-Screenshot-Reality-Checker", "aryapandey0622-ctrl/ProofLens-AI-Screenshot-Reality-Checker",
          "aryapandey0622-ctrl/Reality-Checker", "bmouale03/IA-Robotique", "fataAmD/projet_robotique_mobile",
          "kszeto-projects/ur5e-lerobot", "lisa-boulard/Projet-Robotique-Lidar",
          "liuxjerry/awesome-frontier-models-as-robot-policies", "marceaubilger/ProjetRobotique",
          "maritahajj/ROB5_Robotique_Mobile", "oueslati-wala/zenith-projet-robotique",
          "parimelazhaganes2026cse-create/sip-reality-checker-", "raphaelcherney/ur7e_robotiq",
          "yassinekh36/projet-c-robotique", "youchouxl/Supermarket_robotic_picking", "theGcmd/reality-check",
          "qualcomm/qai-appbuilder", "seung-lab/SEAMLeSS", "seahyinghang8/cs230-ternary",
          "mamdaliof/Battery-Cell-Anomaly-Detection---Foundation-Model", "Qhuy204/DETR-Training",
          "Prathesha207/sequence_detection"}
ORGANISERS = {"lucasucal", "lucaslim", "shashankdurgad", "whistlerobotics"}
ORG_AFFILIATED = {"w3joe"}  # owns the event dataset; its policy repo reports judged-runner scores

CODE_QUERIES = ['"RC_WEIGHTS_DIR"', '"bolt_and_nut_to_fixture"', '"rc_sdk.contract"', '"bolt_to_tray"',
                '"w3joe/reality-check-dataset"']
REPO_QUERIES = [f"reality-check created:>{SINCE}", f"realitycheck created:>{SINCE}",
                f"reality_check created:>{SINCE}", "ur12e pushed:>2026-11-26",
                f"ur12e in:readme created:>{SINCE}", f"rc_sdk created:>{SINCE}",
                f'"reality check" hackathon in:readme created:>{SINCE}']
FORK_SOURCES = ["lucasucal/reality-check-contestants", "whistlerobotics/ai-engine-hackathon-2026"]
ISSUE_REPOS = ["lucasucal/reality-check-contestants", "whistlerobotics/ai-engine-hackathon-2026",
               "lucasucal/ai-engine-hackathon-2026"]
SEED_REPOS = ["tng4480/reality-check-submission", "w3joe/rc-qwen-visionik-policy", "FHL-08/reality_check_learn",
              "FHL-08/reality_check_brain", "lukaschudy/reality-check-policy", "EddieSemenov/aiengine-nov26",
              "Harrishayy/tomandethan", "Harrishayy/rc-policy",
              "krishnanefx/reality-check-hack-2026", "Ice-Citron/Reality-Check-Hackathon", "EddieSemenov/cre-a-team-policy",
              "AhmedZekry04/Zero-Shot-Reality-Check-Hack", "AshuMaths1729/RealityCheck",
              "DanielBryars/reality-check-robotics", "Zakee47/reality-check-contestants",
              "desmondzee/ai-engine-hackathon-2026", "w3joe/ai-engine-hackathon-2026"]
HF_MODEL_SEARCH = ["reality-check", "realitycheck", "reality_check", "ur12e", "rc-policy", "rc-ur12e", "rc_sdk",
                   "robotiq", "fastener", "rc-smolvla", "rc-pi05", "realitycheck-policy"]
HF_DATASET_SEARCH = ["reality-check", "reality_check", "ur12e", "fastener", "rc-public", "robotiq"]
HF_EVENT_DATASETS = ["w3joe/reality-check-dataset", "w3joe/rc-public-sim-episodes",
                     "azarath-faisal/reality-check-ur12e-fasteners-4img"]
RELEVANT_TEXT = re.compile(r"reality[ _-]?check|ur12e|robotiq(?!ue)|rc_sdk|RC_WEIGHTS_DIR|bolt_and_nut|bolt_to_tray|"
                           r"ai[ -]?engine.*hackathon|2f-140", re.I)
# evidence inside a repo (paths, README) that it is a robotics entry, not just something called "reality check"
STRONG_TEXT = re.compile(r"ur12e|robotiq(?!ue)|rc_sdk|RC_WEIGHTS_DIR|bolt_and_nut|bolt_to_tray|2f-140|fastener|lerobot|"
                         r"smolvla|pi0|isaac|gr00t|mujoco|aiengine|ai engine", re.I)
UNRELATED_TEXT = re.compile(r"\bDS ?2002\b|backtest|iEEG|screen time|readme-reality|white's reality check|"
                            r"vaksms|side hustle|even realities|napkin|claim verification|multi-agent platform|"
                            r"change detection|context utilisation|LLMEval|time-series|forecast", re.I)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def gh(path: str, params: dict | None = None):
    """GET via the gh CLI. Returns parsed JSON or None on error."""
    cmd = ["gh", "api", "-X", "GET", path]
    for k, v in (params or {}).items():
        cmd += ["-f", f"{k}={v}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        if "rate limit" in (r.stdout + r.stderr).lower():
            print(f"[watch] rate limited on {path}", flush=True)
        return None
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return None


def hf(path: str):
    url = "https://huggingface.co/api/" + path
    req = urllib.request.Request(url, headers={"User-Agent": "rc-watch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except Exception:
        return None


def owner(full: str) -> str:
    return full.split("/")[0]


def label(full: str) -> str:
    o = owner(full)
    if o in ORGANISERS:
        return "organiser"
    if o in ORG_AFFILIATED:
        return "organiser-affiliated?"
    return "team"


# ---------------------------------------------------------------- GitHub
def gh_candidates() -> dict[str, str]:
    """full_name -> how it was found."""
    found: dict[str, str] = {r: "seed" for r in SEED_REPOS}
    for q in REPO_QUERIES:
        res = gh("search/repositories", {"q": q, "per_page": "100", "sort": "updated"})
        for it in (res or {}).get("items", []):
            text = f"{it['full_name']} {it.get('description') or ''}"
            # broad name searches return lots of unrelated "reality check" repos: keep only plausible ones
            if UNRELATED_TEXT.search(text):
                continue
            if RELEVANT_TEXT.search(text) or any(k in q for k in ("ur12e", "robotiq", "rc_sdk", "hackathon")):
                found.setdefault(it["full_name"], f"repo-search: {q}")
        time.sleep(2.5)
    for q in CODE_QUERIES:
        res = gh("search/code", {"q": q, "per_page": "100"})
        for it in (res or {}).get("items", []):
            found.setdefault(it["repository"]["full_name"], f"code-search: {q}")
        time.sleep(7)  # code search: 10 requests per minute
    for src in FORK_SOURCES:
        for it in gh(f"repos/{src}/forks", {"per_page": "100", "sort": "newest"}) or []:
            found.setdefault(it["full_name"], f"fork of {src}")
    return {k: v for k, v in found.items() if not OURS.match(k) and k not in IGNORE}


def gh_relevant(full: str, meta: dict) -> str:
    """'yes', 'no' or 'pending' (empty repo)."""
    if meta.get("size", 0) == 0 and not meta.get("pushed_at"):
        return "pending"
    text = f"{full} {meta.get('description') or ''}"
    if UNRELATED_TEXT.search(text):
        return "no"
    tree = gh(f"repos/{full}/git/trees/{meta.get('default_branch', 'main')}", {"recursive": "1"})
    if tree is None:
        return "pending"  # empty or unreadable
    paths = [t["path"] for t in tree.get("tree", []) if t.get("type") == "blob"]
    if any(p.endswith("rc_sdk/contract.py") or "/rc_sdk/" in f"/{p}" for p in paths):
        return "yes"
    if "manifest.json" in paths:
        man = gh(f"repos/{full}/contents/manifest.json")
        try:
            import base64
            body = base64.b64decode(man["content"]).decode(errors="replace") if man else ""
        except Exception:
            body = ""
        if '"contract"' in body:
            return "yes"
    if STRONG_TEXT.search(text) or STRONG_TEXT.search(" ".join(paths[:400])):
        return "yes"
    readme = subprocess.run(["gh", "api", f"repos/{full}/readme", "-H", "Accept: application/vnd.github.raw"],
                            capture_output=True, text=True, timeout=60).stdout[:20000]
    return "yes" if STRONG_TEXT.search(readme) and not UNRELATED_TEXT.search(readme) else "no"


def gh_pass(state: dict, events: list[str]) -> None:
    repos = state.setdefault("github", {})
    for full, how in sorted(gh_candidates().items()):
        meta = gh(f"repos/{full}")
        if not meta:
            continue
        pushed = meta.get("pushed_at")
        rec = repos.get(full)
        if rec and rec.get("status") == "no" and rec.get("pushed_at") == pushed:
            continue
        if rec and rec.get("status") == "yes" and rec.get("pushed_at") == pushed:
            continue
        status = gh_relevant(full, meta)
        commits = gh(f"repos/{full}/commits", {"per_page": "10"}) or []
        head = commits[0]["sha"] if commits else None
        if status == "no":
            repos[full] = {"status": "no", "pushed_at": pushed, "found": how}
            continue
        first = rec is None or rec.get("status") in (None, "no", "pending") and status == "yes"
        new_msgs = []
        old_head = (rec or {}).get("head")
        for c in commits:
            if c["sha"] == old_head:
                break
            new_msgs.append(f"{c['commit']['author']['date']} {c['commit']['message'].splitlines()[0][:90]}")
        repos[full] = {"status": status, "pushed_at": pushed, "head": head, "found": how, "label": label(full),
                       "desc": (meta.get("description") or "")[:150], "size_kb": meta.get("size"),
                       "first_seen": (rec or {}).get("first_seen", now())}
        url = f"https://github.com/{full}"
        if status == "pending":
            if rec is None:
                events.append(f"NEW empty GitHub repo ({label(full)}) {url}")
            continue
        if first:
            last = new_msgs[0] if new_msgs else "no commits"
            events.append(f"NEW GitHub repo ({label(full)}) {url} : {meta.get('description') or ''} | last: {last}")
        elif head != old_head and new_msgs:
            more = f" (+{len(new_msgs) - 1} more)" if len(new_msgs) > 1 else ""
            events.append(f"NEW commit {url} : {new_msgs[0]}{more}")


def issues_pass(state: dict, events: list[str]) -> None:
    iss = state.setdefault("issues", {})
    for repo in ISSUE_REPOS:
        for it in gh(f"repos/{repo}/issues", {"state": "all", "per_page": "100", "sort": "updated"}) or []:
            key = f"{repo}#{it['number']}"
            old = iss.get(key)
            if old == it["updated_at"]:
                continue
            iss[key] = it["updated_at"]
            kind = "PR" if "pull_request" in it else "issue"
            verb = "NEW" if old is None else "UPDATED"
            events.append(f"{verb} {kind} {it['html_url']} by {it['user']['login']}: {it['title'][:100]} "
                          f"[{it['state']}, {it['comments']} comments]")


# ---------------------------------------------------------------- Hugging Face
def hf_list(kind: str, query: str) -> list[dict]:
    res = hf(f"{kind}?{query}&sort=lastModified&direction=-1&limit=100&full=true")
    return res if isinstance(res, list) else []


def hf_pass(state: dict, events: list[str]) -> None:
    for kind, searches in (("models", HF_MODEL_SEARCH), ("datasets", HF_DATASET_SEARCH)):
        store = state.setdefault(f"hf_{kind}", {})
        cands: dict[str, dict] = {}
        for s in searches:
            for it in hf_list(kind, "search=" + urllib.parse.quote(s)):
                if (it.get("createdAt") or "9999") >= SINCE:
                    cands[it["id"]] = it
        if kind == "models":
            for d in HF_EVENT_DATASETS:
                for it in hf_list(kind, "filter=" + urllib.parse.quote(f"dataset:{d}")):
                    cands[it["id"]] = it
        authors = {i.split("/")[0] for i, r in store.items() if r.get("status") == "yes"}
        for a in sorted(authors):
            for it in hf_list(kind, "author=" + urllib.parse.quote(a)):
                if (it.get("createdAt") or "9999") >= SINCE:
                    cands[it["id"]] = it
        for mid in list(store):  # re-check tracked ones that fell out of the searches
            if mid not in cands and store[mid].get("status") == "yes":
                it = hf(f"{kind}/{mid}")
                if it:
                    cands[mid] = it
        for mid, it in sorted(cands.items()):
            if OURS.match(mid):
                continue
            text = f"{mid} {' '.join(it.get('tags') or [])}"
            # author listings widen the net; each item still needs event-related words in its id or tags
            status = "yes" if RELEVANT_TEXT.search(text) or STRONG_TEXT.search(text) else "no"
            if UNRELATED_TEXT.search(text):
                status = "no"
            sha, mod = it.get("sha"), it.get("lastModified")
            rec = store.get(mid)
            if rec and rec.get("sha") == sha and rec.get("lastModified") == mod:
                continue
            store[mid] = {"status": status, "sha": sha, "lastModified": mod, "createdAt": it.get("createdAt"),
                          "first_seen": (rec or {}).get("first_seen", now())}
            if status != "yes":
                continue
            pre = "" if kind == "models" else "datasets/"
            url = f"https://huggingface.co/{pre}{mid}"
            tag = "organiser" if mid.split("/")[0] in ORGANISERS else "team"
            if rec is None or rec.get("status") != "yes":
                events.append(f"NEW HF {kind[:-1]} ({tag}) {url} created {it.get('createdAt', '')[:16]}")
            else:
                events.append(f"NEW HF {kind[:-1]} revision {url} sha {str(sha)[:8]} at {str(mod)[:16]}")


# ---------------------------------------------------------------- main
def one_pass(quiet: bool) -> int:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    seeding = not STATE.exists()
    events: list[str] = []
    for fn in (gh_pass, issues_pass, hf_pass):
        try:
            fn(state, events)
        except Exception as e:  # keep going; one source failing must not stop the others
            print(f"[watch] {fn.__name__} failed: {e!r}", flush=True)
    state["last_run"] = now()
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
    tmp.replace(STATE)
    if events:
        new_log = not LOG.exists()
        with open(LOG, "a") as f:
            if new_log:
                f.write("# Rival watch log\n\nAppended by watch_rivals.py. Times UTC.\n")
            f.write(f"\n## {now()}{' (first run: baseline)' if seeding else ''}\n")
            for e in events:
                f.write(f"- {e}\n")
    print(f"[watch] {now()} {len(events)} change(s)", flush=True)
    for e in events:
        print("  ", e, flush=True)
    if events and not quiet:
        if seeding:
            notify(f"Rival watch baseline: {len(events)} items recorded (see tracks/D_eval/intel/rivals_log.md).",
                   title="rival watch", who="intel")
        elif len(events) <= 5:
            for e in events:
                notify(e[:1900], title="rival watch", who="intel")
        else:
            notify("\n".join(f"- {e[:300]}" for e in events[:15])[:3900]
                   + (f"\n... +{len(events) - 15} more in rivals_log.md" if len(events) > 15 else ""),
                   title=f"rival watch: {len(events)} changes", who="intel")
    return len(events)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loop", type=int, default=0, help="seconds between passes (0 = one pass)")
    ap.add_argument("--quiet", action="store_true", help="no Discord messages")
    a = ap.parse_args()
    while True:
        one_pass(a.quiet)
        if not a.loop:
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
