"""Cluster-internal file hub on the GPU node, so browser-only CPU nodes can join live play (node-to-node ssh hangs; TCP works).

  GET  /policy.pt            current policy (CPU nodes reload it)
  GET  /weblog               tail of the public web server log (which games are being watched)
  PUT  /frag/<name>.npz      a training fragment -> OUT/frag (written as tmp_, then renamed: the learner never sees half files)
  PUT  /dash/<path>          dashboard files (s/<sid>.jpg|json, actor_<rank>.json)
  POST /episodes             JSON lines appended to OUT/dash/episodes.jsonl
Every request must carry X-Token = contents of OUT/hub_token (chmod 600). Binds the cluster interface only.
"""
import os, re, sys, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

OUT = os.environ.get("LIVE_ROOT", "/tmp/slither/live4")
TOKEN = None


def token():
    global TOKEN
    if TOKEN is None: TOKEN = open(f"{OUT}/hub_token").read().strip()
    return TOKEN
WEBLOG = "/tmp/slither/rl/logs/web.log"
LOCK = threading.Lock()
SAFE = re.compile(r"^(s/\d+\.(jpg|json)|actor_\d+\.json)$")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _ok(self):
        if self.headers.get("X-Token") != token(): self.send_error(403); return False
        return True

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def _done(self, data=b"", code=200):
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if not self._ok(): return
        if self.path == "/policy.pt":
            try: data = open(f"{OUT}/policy.pt", "rb").read()
            except OSError: data = open(f"{OUT}/init_policy.pt", "rb").read()
            return self._done(data)
        if self.path == "/weblog":
            try:
                with open(WEBLOG, "rb") as f: f.seek(0, 2); f.seek(max(0, f.tell() - 65536)); return self._done(f.read())
            except OSError: return self._done(b"")
        self.send_error(404)

    def do_PUT(self):
        if not self._ok(): return
        data = self._body()
        m = re.match(r"^/frag/(f_[\w.]+\.npz)$", self.path)
        if m:
            tmp = f"{OUT}/frag/tmp_{m.group(1)}"; open(tmp, "wb").write(data); os.replace(tmp, f"{OUT}/frag/{m.group(1)}"); return self._done()
        rel = self.path[len("/dash/"):] if self.path.startswith("/dash/") else ""
        if SAFE.match(rel):
            p = f"{OUT}/dash/{rel}"; open(p + ".tmp", "wb").write(data); os.replace(p + ".tmp", p); return self._done()
        self.send_error(404)

    def do_POST(self):
        if not self._ok(): return
        if self.path == "/episodes":
            data = self._body()
            with LOCK, open(f"{OUT}/dash/episodes.jsonl", "ab") as f: f.write(data if data.endswith(b"\n") else data + b"\n")
            return self._done()
        self.send_error(404)


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "0.0.0.0"
    ThreadingHTTPServer((host, 8799), H).serve_forever()
