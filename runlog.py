"""Shared run record for the team: ONE JSON file per run in runs/, so four people never edit the same file and git
never has a merge conflict on it. Every start, finish, failure and approval request also posts to Discord
(notifier.py). Standard library only, so it also works inside Modal containers.

A run = anything that costs compute or produces a number: train, eval, datagen, submission, bench.

CLI (prefix with `env -u PYTHONPATH .venv/bin/python` or any python >= 3.10):
  runlog.py start --track A --kind train --owner vato --what "pi0.5 full FT, provided data" --device H100 \
      --data provided@v1 --config steps=12000 batch=32 lr=2.5e-5          # prints the run id
  runlog.py update RUN_ID --metric success=47/50 --checkpoint 008000 --note "still rising"
  runlog.py finish RUN_ID --gpu-hours 6.1 --cost 24 --metric success=47/50 --summary "best so far, 94 %"
  runlog.py fail RUN_ID --summary "OOM at step 2k, batch 32 too big with 4 cameras"
  runlog.py approval RUN_ID --summary "Ready to submit ckpt 008000? 47/50 local"
  runlog.py submit RUN_ID --leaderboard 81.4 --summary "Submitted ckpt 008000"
  runlog.py table                   # markdown table of every run + total cost; also written to RUNS.md
In code:
  from runlog import Run
  with Run(track="A", kind="train", owner="vato", what="pi0.5 r1", device="H100") as run:
      ...train...
      run.metric(success="47/50")                 # "k/n" also stores the rate and a Wilson 95 % interval
      run.set(gpu_hours=6.1, cost_usd=24.0, checkpoint="008000")
  An exception inside the block marks the run failed and posts it, then re-raises.

Schema rules (see docs/team/TEAM.md): only ADD optional fields, never rename or remove; readers ignore unknown fields.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

from notifier import notify

SCHEMA_VERSION = 1
HERE = Path(__file__).resolve().parent
TRACKS = ("A", "B", "C", "D", "X")  # A model, B data, C code-as-policy, D eval+packaging, X shared/other
KINDS = ("train", "eval", "datagen", "submission", "bench", "other")
STATUSES = ("planned", "running", "done", "failed", "killed", "needs_approval", "submitted")


def runs_dir() -> Path:
    return Path(os.environ.get("RC_RUNS_DIR", HERE / "runs"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def parse_metric(value):
    """'47/50' -> {'k':47,'n':50,'rate':0.94,'wilson95':[..]}; numbers -> float; anything else stays a string."""
    if isinstance(value, str):
        m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", value)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            if k > n:
                raise ValueError(f"metric {value}: k > n")
            return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": list(wilson(k, n))}
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _git() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True,
                             timeout=5).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
        return {"commit": sha or None, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _slug(s: str, n: int = 32) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n] or "run"


@dataclass
class RunRecord:
    run_id: str
    track: str
    kind: str
    owner: str
    what: str
    status: str = "running"
    device: str | None = None            # e.g. "H100 x1", "A10G", "RTX 4070 laptop"
    data: str | None = None              # dataset name@version or path, so nobody trains on a stale copy
    config: dict = field(default_factory=dict)
    parent: str | None = None            # run this one starts from or evaluates (e.g. the train run of a ckpt)
    started: str | None = None
    ended: str | None = None
    gpu_hours: float | None = None
    cost_usd: float | None = None
    checkpoint: str | None = None
    metrics: dict = field(default_factory=dict)
    leaderboard: float | None = None
    summary: str | None = None           # one plain sentence for humans; posted to Discord
    notes: list = field(default_factory=list)
    git: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # unknown fields from newer writers are kept here
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        if self.track not in TRACKS:
            raise ValueError(f"track must be one of {TRACKS}, got {self.track!r}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        for name in ("gpu_hours", "cost_usd"):
            v = getattr(self, name)
            if v is not None and v < 0:
                raise ValueError(f"{name} must be >= 0")

    @property
    def path(self) -> Path:
        return runs_dir() / f"{self.run_id}.json"

    def save(self) -> None:
        self.validate()
        d = runs_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1, default=str) + "\n")
        os.replace(tmp, self.path)  # atomic: a reader never sees half a file

    @classmethod
    def load(cls, run_id_or_path: str | Path) -> "RunRecord":
        p = Path(run_id_or_path)
        if not p.suffix:
            p = runs_dir() / f"{run_id_or_path}.json"
        raw = json.loads(p.read_text())
        known = {f.name for f in fields(cls)}
        rec = cls(**{k: v for k, v in raw.items() if k in known})
        rec.extra.update({k: v for k, v in raw.items() if k not in known})
        return rec


def _key_metrics(r: RunRecord) -> str:
    out = []
    for k, v in r.metrics.items():
        if isinstance(v, dict) and "k" in v:
            lo, hi = v.get("wilson95", [None, None])
            out.append(f"{k} {v['k']}/{v['n']} ({100 * v['rate']:.0f} %, {100 * lo:.0f}-{100 * hi:.0f})"
                       if v.get("rate") is not None else f"{k} {v['k']}/{v['n']}")
        else:
            out.append(f"{k} {v}")
    return "; ".join(out)


def _post(r: RunRecord, status: str, text: str) -> None:
    fl = {}
    if r.device:
        fl["device"] = r.device
    if r.gpu_hours is not None:
        fl["GPU-h"] = r.gpu_hours
    if r.cost_usd is not None:
        fl["cost $"] = r.cost_usd
    km = _key_metrics(r)
    if km:
        fl["metrics"] = km
    if r.leaderboard is not None:
        fl["leaderboard"] = r.leaderboard
    if r.checkpoint:
        fl["ckpt"] = r.checkpoint
    notify(text, status=status, title=f"{r.track}/{r.kind} {r.run_id}", fields=fl, who=r.owner)


def start(track: str, kind: str, owner: str, what: str, device: str | None = None, data: str | None = None,
          config: dict | None = None, parent: str | None = None, post: bool = True) -> RunRecord:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rec = RunRecord(run_id=f"{stamp}_{track}_{_slug(owner, 12)}_{_slug(what)}", track=track, kind=kind,
                    owner=owner, what=what, device=device, data=data, config=config or {}, parent=parent,
                    started=_now(), git=_git())
    rec.save()
    if post:
        _post(rec, "started", f"{owner} started {kind}: {what}")
    return rec


def update(run_id: str, metrics: dict | None = None, note: str | None = None, post: bool = False,
           **kw) -> RunRecord:
    rec = RunRecord.load(run_id)
    for k, v in (metrics or {}).items():
        rec.metrics[k] = parse_metric(v)
    for k, v in kw.items():
        if v is None:
            continue
        if k not in {f.name for f in fields(RunRecord)}:
            raise ValueError(f"unknown field {k}")
        setattr(rec, k, v)
    if note:
        rec.notes.append(f"{_now()} {note}")
    rec.save()
    if post:
        _post(rec, "running", note or f"update on {rec.what}")
    return rec


def close(run_id: str, status: str, summary: str | None = None, metrics: dict | None = None, **kw) -> RunRecord:
    rec = update(run_id, metrics=metrics, summary=summary, **kw)
    rec.status = status
    if status in ("done", "failed", "killed", "submitted"):
        rec.ended = rec.ended or _now()
    rec.save()
    default = {"done": f"finished: {rec.what}", "failed": f"FAILED: {rec.what}", "killed": f"stopped: {rec.what}",
               "needs_approval": f"needs a decision: {rec.what}", "submitted": f"submitted: {rec.what}"}[status]
    _post(rec, {"killed": "failed"}.get(status, status), summary or default)
    return rec


class Run:
    """Context manager: start on enter, done on clean exit, failed (and re-raise) on exception."""

    def __init__(self, track: str, kind: str, owner: str, what: str, **kw):
        self.rec = start(track, kind, owner, what, **kw)
        self.run_id = self.rec.run_id
        self.summary: str | None = None

    def metric(self, **m) -> None:
        self.rec = update(self.run_id, metrics=m)

    def set(self, **kw) -> None:
        self.rec = update(self.run_id, **kw)

    def note(self, text: str, post: bool = False) -> None:
        self.rec = update(self.run_id, note=text, post=post)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if et is None:
            self.rec = close(self.run_id, "done", self.summary)
        elif et is KeyboardInterrupt:
            self.rec = close(self.run_id, "killed", "stopped by hand (Ctrl-C)")
        else:
            self.rec = close(self.run_id, "failed", f"{et.__name__}: {str(ev)[:300]}")
        return False


def all_runs() -> list[RunRecord]:
    d = runs_dir()
    out = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            out.append(RunRecord.load(p))
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            print(f"skipping unreadable {p.name}: {e}")
    return out


def table(write: bool = True) -> str:
    rows = all_runs()
    lines = ["| run | track | owner | kind | status | what | device | GPU-h | $ | metrics | leaderboard |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) if x is not None else "" for x in (
            r.run_id, r.track, r.owner, r.kind, r.status, r.what.replace("|", "/"), r.device, r.gpu_hours,
            r.cost_usd, _key_metrics(r).replace("|", "/"), r.leaderboard)) + " |")
    gpu = sum(r.gpu_hours or 0 for r in rows)
    cost = sum(r.cost_usd or 0 for r in rows)
    text = (f"# Runs ({len(rows)}), generated by runlog.py table; do not edit by hand\n\n"
            f"Total GPU-hours {gpu:.2f}, total cost ${cost:.2f}\n\n" + "\n".join(lines) + "\n")
    if write:
        (runs_dir().parent / "RUNS.md").write_text(text)
    return text


def _kv(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--track", required=True, choices=TRACKS)
    s.add_argument("--kind", required=True, choices=KINDS)
    s.add_argument("--owner", required=True)
    s.add_argument("--what", required=True)
    s.add_argument("--device")
    s.add_argument("--data")
    s.add_argument("--parent")
    s.add_argument("--config", nargs="*", help="key=value ...")
    s.add_argument("--quiet", action="store_true", help="do not post to Discord")
    for name in ("update", "finish", "fail", "kill", "approval", "submit"):
        p = sub.add_parser(name)
        p.add_argument("run_id")
        p.add_argument("--metric", nargs="*", help="name=value, e.g. success=47/50")
        p.add_argument("--gpu-hours", type=float)
        p.add_argument("--cost", type=float)
        p.add_argument("--checkpoint")
        p.add_argument("--leaderboard", type=float)
        p.add_argument("--summary")
        p.add_argument("--note")
        p.add_argument("--post", action="store_true", help="(update only) also post to Discord")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    if a.cmd == "start":
        try:
            rec = start(a.track, a.kind, a.owner, a.what, a.device, a.data, _kv(a.config), a.parent,
                        post=not a.quiet)
        except ValueError as e:
            raise SystemExit(str(e))
        print(rec.run_id)
    elif a.cmd == "table":
        print(table())
    else:
        kw = dict(metrics=_kv(a.metric), gpu_hours=a.gpu_hours, cost_usd=a.cost, checkpoint=a.checkpoint,
                  leaderboard=a.leaderboard)
        try:
            if a.cmd == "update":
                rec = update(a.run_id, note=a.note, post=a.post, summary=a.summary, **kw)
            else:
                status = {"finish": "done", "fail": "failed", "kill": "killed", "approval": "needs_approval",
                          "submit": "submitted"}[a.cmd]
                rec = close(a.run_id, status, a.summary, note=a.note, **kw)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(str(e))
        print(f"{rec.run_id}: {rec.status}")


if __name__ == "__main__":
    main()
