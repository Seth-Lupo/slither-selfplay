"""On a CPU node: mirror this node's live play to the hub on the GPU node (hub.py) and (the policy itself runs there: live.py RemotePolicy).

Every second: upload new training fragments (then delete them), changed game pictures/state, actor status and new episode
lines; fetch the watched-games log. Local root: LIVE_ROOT (e.g. /tmp/slither/live4c).
"""
import glob, os, time, urllib.request

OUT = os.environ["LIVE_ROOT"]; HUB = os.environ["HUB"]                     # e.g. http://10.246.224.211:8799
TOKEN = open(f"{OUT}/hub_token").read().strip()


def req(method, path, data=None, timeout=20):
    r = urllib.request.Request(HUB + path, data=data, method=method, headers={"X-Token": TOKEN})
    with urllib.request.urlopen(r, timeout=timeout) as f: return f.read()


def main():
    sent, ep_off, t_pol, pol_len = {}, 0, 0.0, -1
    os.makedirs(f"{OUT}/dash/s", exist_ok=True); os.makedirs(f"{OUT}/frag", exist_ok=True)
    while True:
        t0 = time.time()
        try:
            open(f"{OUT}/weblog.tmp", "wb").write(req("GET", "/weblog")); os.replace(f"{OUT}/weblog.tmp", f"{OUT}/weblog")
            for f in sorted(glob.glob(f"{OUT}/frag/f_*.npz")):              # fragments: upload, then delete
                req("PUT", "/frag/" + os.path.basename(f), open(f, "rb").read(), timeout=60); os.remove(f)
            for f in glob.glob(f"{OUT}/dash/s/*.jpg") + glob.glob(f"{OUT}/dash/s/*.json") + glob.glob(f"{OUT}/dash/actor_*.json"):
                m = os.path.getmtime(f)
                if sent.get(f) == m: continue
                rel = os.path.relpath(f, f"{OUT}/dash"); req("PUT", "/dash/" + rel, open(f, "rb").read()); sent[f] = m
            p = f"{OUT}/dash/episodes.jsonl"                                  # episodes: append new complete lines
            if os.path.exists(p) and os.path.getsize(p) > ep_off:
                with open(p, "rb") as fh: fh.seek(ep_off); chunk = fh.read()
                chunk = chunk[:chunk.rfind(b"\n") + 1]
                if chunk: req("POST", "/episodes", chunk); ep_off += len(chunk)
        except Exception as e: print(f"sync: {type(e).__name__}: {str(e)[:120]}", flush=True); time.sleep(2)
        time.sleep(max(0.0, 1.0 - (time.time() - t0)))


if __name__ == "__main__":
    main()
