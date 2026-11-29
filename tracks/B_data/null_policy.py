"""Do-nothing policy server (docs/api.md contract) for testing the referee's HTTP path: zero deltas, gripper open."""
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, hdr=None):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (hdr or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/healthz":
            return self._send({})
        return self._send({"ready": True, "contract": "v0", "schema_version": 3})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        act = {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 16}
        self._send({"episode_id": req["episode_id"], "step": req["step"], "action": act},
                   {"X-RC-Episode-Id": str(req["episode_id"]), "X-RC-Step": str(req["step"])})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8092), H).serve_forever()
