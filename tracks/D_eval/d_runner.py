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
sys.exit(P.main())
