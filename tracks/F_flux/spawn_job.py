"""Start a training job that does NOT depend on this laptop.

`modal run --detach` with `fn.remote()` in a local entrypoint ties the remote call to the local process: when the
process dies (session ends, network drops) Modal cancels the call ("Received a cancellation signal ... Runner
terminated"). That killed our runs at 19:13 and 22:47 on 28 Nov. Here the app is DEPLOYED once
(`modal deploy tracks/F_flux/modal_f.py`) and the function is spawned by name, so it runs to completion on its own.

  ~/.local/share/uv/tools/modal/bin/python tracks/F_flux/spawn_job.py train_full_4 '{"data": "...", "run": "...", ...}'
Prints the function-call id; stop a job with:  modal container list / modal container stop <id>, or
  python -c "import modal; modal.FunctionCall.from_id('fc-...').cancel()"
"""
import json
import sys

import modal

APP = "rc-f-flux"

if __name__ == "__main__":
    fn_name, kwargs = sys.argv[1], json.loads(sys.argv[2])
    call = modal.Function.from_name(APP, fn_name).spawn(**kwargs)
    print(json.dumps({"function": fn_name, "call_id": call.object_id, "run": kwargs.get("run")}))
