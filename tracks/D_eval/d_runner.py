"""The organisers' practice runner (rc_runner.practice, run with --judged) plus per-episode engine options, as the
judged runner sends them: DAVE_EPISODE_OPTIONS='{"profile": "eval"}' plays the episode with the mounted eval profile
(judging plays 1 of every task's 4 repetitions with the organisers' private "eval" profile). Same CLI otherwise."""
import json
import os
import sys

import rc_runner.practice as P

_orig = P.practice
_opts = json.loads(os.environ.get("DAVE_EPISODE_OPTIONS") or "null")


def _patched(*a, **k):
    if _opts:
        k["episode_options"] = {**(k.get("episode_options") or {}), **_opts}
    return _orig(*a, **k)


P.practice = _patched

# Which safety limit ended a repetition: the engine says so in /step info.protective_stop ({limit, value, step}),
# but the runner's episode summary keeps only end_reason. Print it on stderr for dave_eval to collect.
import rc_runner.episode as _E  # noqa: E402

_orig_capture = _E._capture_metrics


def _capture(result, payload, *a, **k):
    ps = (payload.get("info") or {}).get("protective_stop") if isinstance(payload, dict) else None
    if isinstance(ps, dict):
        print("DAVE_PSTOP " + json.dumps(ps), file=sys.stderr, flush=True)
    return _orig_capture(result, payload, *a, **k)


_E._capture_metrics = _capture
sys.exit(P.main())
