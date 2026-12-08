"""GPU-node server for the CPU nodes' live games (they only drive browsers): the policy, plus a file hub for their data.

  POST /act        zlib(npz obs [n,9,64,64] f16, sca [n,14] f32, greedy [n]) -> npz a, logp, v (+ X-Ver header)
                   requests from all CPU-node workers are batched together on the GPU every few ms
  GET  /weblog     tail of the public web log (which games are being watched)
  PUT  /frag/..., PUT /dash/..., POST /episodes      their training fragments, pictures, status and episode lines (hub.py)
Token (X-Token) = OUT/hub_token. Started by learn.py as a child process (persistent, port 8799).
"""
import io, os, sys, threading, time, zlib
import numpy as np, torch
from http.server import ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("SP_CODE", "/tmp/slither/sp/code"))
import hub                                    # noqa: E402
from train import Net                         # noqa: E402

OUT = hub.OUT


class Brain:
    def __init__(s):
        s.net = Net().cuda().eval(); s.ver = -1; s.t = 0.0; s.q = []; s.cv = threading.Condition(); s.reload(True)
        threading.Thread(target=s.loop, daemon=True).start()

    def reload(s, force=False):
        if not force and time.time() - s.t < 10: return
        s.t = time.time()
        for p in (f"{OUT}/policy.pt", f"{OUT}/init_policy.pt"):
            try: ck = torch.load(p, map_location="cuda", weights_only=False)
            except Exception: continue
            ver = ck.get("ver", 0) if isinstance(ck, dict) and "sd" in ck else 0
            sd = ck["sd"] if isinstance(ck, dict) and "sd" in ck else ck
            if ver != s.ver and all(torch.isfinite(v).all() for v in sd.values()): s.net.load_state_dict(sd); s.ver = ver
            return

    def act(s, obs, sca, greedy):
        job = dict(obs=obs, sca=sca, greedy=greedy, done=threading.Event())
        with s.cv: s.q.append(job); s.cv.notify()
        job["done"].wait(30); return job.get("res")

    @torch.no_grad()
    def loop(s):
        while True:
            with s.cv:
                while not s.q: s.cv.wait()
            time.sleep(0.002)                                        # gather a batch
            with s.cv: jobs, s.q = s.q, []
            try:
                s.reload()
                o = torch.from_numpy(np.concatenate([j["obs"] for j in jobs])).cuda().float()
                sc = torch.from_numpy(np.concatenate([j["sca"] for j in jobs])).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16): lg, v = s.net(o, sc)
                lp = torch.log_softmax(lg.float(), -1); samp = torch.multinomial(lp.exp(), 1)[:, 0]
                g = torch.from_numpy(np.concatenate([j["greedy"] for j in jobs])).cuda()
                a = torch.where(g, lg.argmax(-1), samp); la = lp.gather(1, a[:, None])[:, 0]
                a, la, v = a.cpu().numpy(), la.cpu().numpy(), v.float().cpu().numpy(); k = 0
                for j in jobs:
                    n = len(j["sca"]); j["res"] = (a[k:k + n], la[k:k + n], v[k:k + n]); k += n
            except Exception as e: print(f"brain: {type(e).__name__}: {e}", flush=True)
            for j in jobs: j["done"].set()


BRAIN = None


class H(hub.H):
    protocol_version = "HTTP/1.1"                              # keep-alive: one connection per worker thread
    def do_POST(self):
        if self.path != "/act": return super().do_POST()
        if not self._ok(): return
        body = self._body(); d = np.load(io.BytesIO(zlib.decompress(body) if body[:1] == b"x" else body))
        res = BRAIN.act(d["obs"], d["sca"], d["greedy"])
        if res is None: return self.send_error(503)
        b = io.BytesIO(); np.savez(b, a=res[0], lp=res[1], v=res[2]); data = b.getvalue()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.send_header("X-Ver", str(BRAIN.ver))
        self.end_headers(); self.wfile.write(data)


if __name__ == "__main__":
    BRAIN = Brain()
    srv = ThreadingHTTPServer(("0.0.0.0", 8799), H); srv.daemon_threads = True
    print("brain on :8799", flush=True); srv.serve_forever()
