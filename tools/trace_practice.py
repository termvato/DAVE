"""Run rc_runner.practice with a JSONL decision and action trace alongside its usual results.

Usage: trace_practice.py TRACE.jsonl POLICY.log [practice arguments...]
The log must be the policy process's unbuffered stdout/stderr. The clock is monotonic
wall time relative to runner start. Frame 0 is the reset image. Frame N is the image
after the command sent at step N-1, at N/20 seconds of simulator time.
"""
import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

from rc_runner import practice


def run(trace_path, log_path, args):
    started = time.monotonic()
    write_lock = threading.Lock()
    decision_steps = {}
    reset_row = {}

    def clock():
        return round(time.monotonic() - started, 6)

    def targets(reply):
        state = reply.get("simulator_state") or {}
        return {"joint_target": state.get("target"), "gripper_target": state.get("gripper_target")}

    with trace_path.open("w", buffering=1) as stream, log_path.open("rb") as log:
        def emit(event, **fields):
            with write_lock:
                stream.write(json.dumps({"event": event, "wall_s": clock(), **fields}) + "\n")

        class Policy(practice.PolicyClient):
            def act(self, body, *, episode_id, step, **kwargs):
                if episode_id.startswith("warmup-"):
                    return super().act(body, episode_id=episode_id, step=step, **kwargs)
                if reset_row.get("episode_id") == episode_id:
                    emit("reset", **reset_row)
                    reset_row.clear()
                log.seek(0, 2)
                decision_steps[episode_id] = step
                begin = clock()
                details = {}
                try:
                    result = super().act(body, episode_id=episode_id, step=step, **kwargs)
                    details = {"response_ms": result.total_ms, "requested_action": result.action}
                    return result
                except Exception as exc:
                    details = {"error": type(exc).__name__, "held_reason": getattr(exc, "held_reason", None)}
                    raise
                finally:
                    messages = log.read().decode(errors="replace").splitlines()
                    emit("decision", episode_id=episode_id, step=step, begin_wall_s=begin,
                         policy_log=messages, **details)

        class Engine(practice.EngineClient):
            def reset(self, task_id, seed, **kwargs):
                reply = super().reset(task_id, seed, **kwargs)
                obs = reply["observation"]
                reset_row.update(episode_id=reply["episode_id"], wall_s=clock(), frame=0, sim_s=0,
                                 task=task_id, seed=seed, instruction=obs.get("instruction"),
                                 measured=obs.get("proprio"), **targets(reply))
                return reply

            def step(self, episode_id, step, action, **kwargs):
                reply = super().step(episode_id, step, action, **kwargs)
                frame = reply["step"]
                info = reply["info"]
                emit("frame", episode_id=episode_id, frame=frame, sim_s=frame / 20,
                     command_step=step, decision_step=decision_steps.get(episode_id),
                     engine_command=action, applied_count=info.get("applied"), speed_scaled=info.get("speed_scaled"),
                     measured=reply["observation"].get("proprio"), done=reply.get("done"),
                     success=reply.get("success"), score=reply.get("score"), doneness=reply.get("doneness"),
                     quality=reply.get("quality"), quality_limit=reply.get("quality_limit"), **targets(reply))
                return reply

        with patch.object(practice, "PolicyClient", Policy), patch.object(practice, "EngineClient", Engine):
            return practice.main(args)


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]))
