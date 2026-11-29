"""Start the engine with Isaac physics for the parts (cosim.py), in place of `python -m rc_engine`, same arguments.
COSIM_TARGET=/photoreal/closed_loop.py runs the photoreal cameras in front (that script also applies vary.py);
unset, the plain engine runs, with vary.py when DAVE_VARIATION is set (DAVE_VARY_DIR: where vary.py is)."""
import json
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosim  # noqa: E402,F401  (patches the engine)

target = os.environ.get("COSIM_TARGET", "")
if target:
    sys.path.insert(0, str(Path(target).parent))
    sys.argv[0] = target
    runpy.run_path(target, run_name="__main__")
else:
    if os.environ.get("DAVE_VARIATION") or os.environ.get("DAVE_VARIATION_LOG"):
        sys.path.insert(0, os.environ.get("DAVE_VARY_DIR", ""))
        import vary
        vary.configure(json.loads(os.environ.get("DAVE_VARIATION") or "{}"), os.environ.get("DAVE_VARIATION_LOG"))
    from rc_engine.__main__ import main
    sys.argv[0] = "rc_engine"
    raise SystemExit(main())
