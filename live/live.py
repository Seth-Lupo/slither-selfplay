"""Live RL actors: the self-play policy (sp/train.py Net) plays real slither.io, one decision per 0.1 s.

One process per GPU serves a slice of the proxies (4 games each). Sessions with sid % 4 == 3 play greedily (evaluation).
Trajectories -> OUT/frag/*.npz (64-step fragments) for learn.py; finished games -> OUT/dash/episodes.jsonl;
each game's picture (game frame | what the policy sees) -> OUT/dash/s/<sid>.jpg + .json every 0.5 s.
Reward (same as self-play): +1 * dlog length, +KILL per kill, DEATH on death.
"""
import argparse, asyncio, datetime, json, math, os, re, sys, time
import numpy as np
try: import torch                                       # not needed (or installed) on CPU-only driver nodes
except ImportError: torch = None
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("SP_CODE", "/tmp/slither/sp/code"))
sys.path.insert(0, os.environ.get("HARNESS", "/tmp/slither/harness"))
import obs as O                                                                      # noqa: E402
from slither_env.env import SlitherEnv, launch_browser, load_proxies, decode_frame                 # noqa: E402

OUT = os.environ.get("LIVE_ROOT", "/tmp/slither/live")
for d in ("frag", "dash", "dash/s", "logs"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
T_FRAG = 64
GROW, KILL, DEATH = 2.0, O.PROFILE[2], -O.PROFILE[3]     # live: growth source unknown, so one growth weight between graze and remains


def jdump(o, p):
    with open(p + ".tmp", "w") as f: json.dump(o, f)
    os.replace(p + ".tmp", p)


DEV = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"     # CPU nodes: browser-only, the small policy runs on CPU
if DEV == "cpu" and torch is not None: torch.set_num_threads(int(os.environ.get("POLICY_THREADS", "2")))


class Policy:
    def __init__(s):
        from train import Net
        s.net = Net().to(DEV).eval(); s.ver = -1; s.t = 0.0; s.reload(force=True)
    def reload(s, force=False):
        if not force and time.time() - s.t < 10: return
        s.t = time.time()
        for p in (f"{OUT}/policy.pt", f"{OUT}/init_policy.pt"):
            try: ck = torch.load(p, map_location=DEV, weights_only=False)
            except Exception: continue
            ver = ck.get("ver", 0) if isinstance(ck, dict) and "sd" in ck else 0
            sd = ck["sd"] if isinstance(ck, dict) and "sd" in ck else ck
            if ver != s.ver:
                if not all(torch.isfinite(v).all() for v in sd.values()): return      # never load broken weights
                s.net.load_state_dict(sd); s.ver = ver
            return
    @(torch.no_grad() if torch is not None else (lambda f: f))
    def __call__(s, batch):
        s.reload()
        ob, sca, _ = O.build_batch([b["raw"] for b in batch], torch.device(DEV))     # v4 views for all games at once, on the GPU
        lg, v = s.net(ob.float(), torch.from_numpy(sca).to(DEV)); lp = torch.log_softmax(lg, -1)
        obn = ob.cpu().numpy()
        samp = torch.multinomial(lp.exp(), 1)[:, 0]; greedy = lg.argmax(-1)
        out = []
        for i, b in enumerate(batch):
            a = int(greedy[i] if b["greedy"] else samp[i]); out.append((a, float(lp[i, a]), float(v[i]), obn[i], sca[i]))
        return out


class RemotePolicy:
    """CPU nodes: the policy runs on the GPU node (brain.py); one HTTP round trip per batch of this process's games."""
    def __init__(s):
        import http.client, threading, urllib.parse
        s.u = urllib.parse.urlparse(os.environ["HUB"]); s.tok = open(f"{OUT}/hub_token").read().strip(); s.ver = -1
        s.local = threading.local(); s.hc = http.client
    def __call__(s, batch):
        import io, zlib
        b = io.BytesIO(); np.savez(b, obs=np.stack([x["obs"] for x in batch]), sca=np.stack([x["sca"] for x in batch]),
                                   greedy=np.array([bool(x["greedy"]) for x in batch]))
        body = b.getvalue()                                   # raw: cheaper than compressing on a fast cluster network
        for attempt in range(3):
            try:
                c = getattr(s.local, "c", None) or s.hc.HTTPConnection(s.u.hostname, s.u.port, timeout=10); s.local.c = c
                c.request("POST", "/act", body, {"X-Token": s.tok}); r = c.getresponse(); data = r.read()
                if r.status != 200: raise RuntimeError(f"brain {r.status}")
                s.ver = int(r.getheader("X-Ver", "-1")); d = np.load(io.BytesIO(data))
                return [(int(a), float(l), float(v)) for a, l, v in zip(d["a"], d["lp"], d["v"])]
            except Exception:
                s.local.c = None
                if attempt == 2: raise


class Batcher:
    def __init__(s, policy): s.policy, s.pending, s.n, s.t = policy, [], 0, 0.0; s.remote = isinstance(policy, RemotePolicy)
    async def act(s, x):
        f = asyncio.get_running_loop().create_future(); s.pending.append((x, f)); return await f
    async def loop(s):
        while True:
            await asyncio.sleep(0.005)
            if not s.pending: continue
            batch, s.pending = s.pending, []
            if s.remote: asyncio.create_task(s.run(batch))          # remote policy: several batches in flight
            else: await s.run(batch)
    async def run(s, batch):
        t = time.time()
        try: res = await asyncio.to_thread(s.policy, [x for x, _ in batch])
        except Exception as e:
            for _, f in batch:
                if not f.done(): f.set_exception(e)
            return
        s.n += len(batch); s.t += time.time() - t
        for (_, f), r in zip(batch, res): f.set_result(r)


def write_frag(sid, OB, SC, A, LP, V, R, D, ver, last_v):
    if not A: return
    name = f"f_{sid:03d}_{time.time_ns()}.npz"; p = f"{OUT}/frag/{name}"
    np.savez_compressed(f"{OUT}/frag/tmp_{name}", obs=np.stack(OB), sca=np.stack(SC), a=np.array(A, np.int16), logp=np.array(LP, np.float32),
                        v=np.array(V, np.float32), r=np.array(R, np.float32), done=np.array(D, bool), last_v=np.float32(last_v), ver=ver)
    os.replace(f"{OUT}/frag/tmp_{name}", p)


def stream(sid, frame, ob, info):
    from PIL import Image
    im = np.zeros((128, 256, 3), np.uint8)                       # native resolution (the browser scales it up): cheap to encode
    v = O.view_rgb(ob)
    im[:, :128] = frame if frame is not None else v.repeat(2, 0).repeat(2, 1)
    im[:, 128:] = v.repeat(2, 0).repeat(2, 1) if frame is not None else v[16:48, 16:48].repeat(4, 0).repeat(4, 1)
    d = f"{OUT}/dash/s"; Image.fromarray(im).save(f"{d}/{sid}.tmp.jpg", quality=85); os.replace(f"{d}/{sid}.tmp.jpg", f"{d}/{sid}.jpg")
    jdump(info, f"{d}/{sid}.json")


async def world(env):
    return await env.page.evaluate(f"() => window.__rlw ? window.__rlw({O.SPAN}) : null")


# Only watched games render: the game's redraw() and the frame grabber run when window.__rlview is true.
VIEW_JS = """(() => { if (window.__rlview === undefined) window.__rlview = false;
  if (!window.__rlpatched && typeof window.redraw === 'function') { window.__rlpatched = true; const r0 = window.redraw;
    window.redraw = function () { if (window.__rlview) return r0.apply(this, arguments); }; }
  if (!window.__rlthrottle) { window.__rlthrottle = true; const raf0 = window.requestAnimationFrame.bind(window); let last = 0;   // unwatched: game loop at ~15 fps
    window.requestAnimationFrame = (cb) => raf0(function t(ts) { if (window.__rlview || ts - last >= 64) { last = ts; cb(ts); } else raf0(t); }); } })();"""
READ_JS = f"""() => {{ const st = window.__rl.state(), b = window.__rl.pull(); let fr = null;
  for (let i = b.length - 1; i >= 0; i--) if (b[i].frame) {{ fr = b[i].frame; break; }}
  return {{ alive: st.alive, score: st.score, frame: fr, w: window.__rlw ? window.__rlw({O.SPAN}) : null }}; }}"""
WEBLOG = os.environ.get("WEBLOG", "/tmp/slither/rl/logs/web.log")     # CPU nodes: a copy fetched by sync.py
_focus = dict(t=0.0, sids=set())


def focused():
    """sids someone is watching enlarged: the viewer fetches that game's picture ~25x/s (the grid only every 5 s)."""
    if time.time() - _focus["t"] < 1.0: return _focus["sids"]
    _focus["t"] = time.time(); cnt = {}
    try:
        with open(WEBLOG, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 65536)); lines = f.read().decode(errors="ignore").splitlines()[-600:]
        now = time.time()
        for ln in lines:
            m = re.search(r"\[(\d+/\w+/\d+ [\d:]+)\] \"GET /live/data/s/(\d+)\.jpg", ln)
            if not m: continue
            try: t = datetime.datetime.strptime(m.group(1), "%d/%b/%Y %H:%M:%S").timestamp()
            except ValueError: continue
            if now - t <= 3.5: cnt[int(m.group(2))] = cnt.get(int(m.group(2)), 0) + 1
    except OSError: pass
    _focus["sids"] = {k for k, v in cnt.items() if v >= 6}
    return _focus["sids"]


async def episode(env, sid, B, stop, S, greedy):
    """One life. Per decision: one page read (state + world + latest frame), the policy, one page act; paced at 10/s."""
    await asyncio.wait_for(env.reset(), 60)
    await env.page.evaluate(O.PAGE_JS); await env.page.evaluate(VIEW_JS)
    t0 = time.time(); start = env.score; best = env.score; h1 = h2 = NB_MID; n = 0; t_stream = 0.0; kills = 0; frame = None; view = False
    pname = O.LIVE_MIX[sid % len(O.LIVE_MIX)]; prof = O.SWEEP[pname]; grow = None
    OB, SC, A, LP, V, R, D = [], [], [], [], [], [], []
    rd = await env.page.evaluate(READ_JS)
    if not rd["alive"] or rd["w"] is None or not any(o["me"] for o in rd["w"]["sn"]): raise RuntimeError("no world state")
    score = max(rd["score"], 1); k0 = rd["w"]["kills"]; S.update(alive=True, score=score, last_ok=time.time())
    died = False; w = rd["w"]; tn = time.time()
    while not stop.is_set():
        want = sid in focused()
        if want != view: view = want; await env.page.evaluate(f"() => {{ window.__rlview = {'true' if view else 'false'}; }}")
        me = next(o for o in w["sn"] if o["me"]); meat = O.near_remains(w, me)
        a, lp, v, ob, sca = await B.act(dict(raw=(w, score, h1, h2, prof), greedy=greedy))       # view built + policy run on the GPU
        if len(A) == T_FRAG:
            write_frag(sid, OB, SC, A, LP, V, R, D, B.policy.ver, v); OB, SC, A, LP, V, R, D = [], [], [], [], [], [], []
        dturn, boost = O.turn_of(a, me["sc"])
        await env.page.evaluate(f"() => window.__rl.act({-dturn}, {boost})")     # harness: positive = left = decreasing angle
        tn += 0.1; await asyncio.sleep(max(0.0, tn - time.time())); tn = max(tn, time.time() - 0.05)
        rd = await asyncio.wait_for(env.page.evaluate(READ_JS), 10)
        done = not rd["alive"]
        if done:                                                  # death needs confirmation: still not alive 0.5 s later
            for _ in range(5):
                await asyncio.sleep(0.1)
                if await env.page.evaluate("() => window.__rl.state().alive"): done = False; rd = await env.page.evaluate(READ_JS); break
        if not done and (rd["w"] is None or not any(o["me"] for o in rd["w"]["sn"])): done = True   # vanished: treat as death
        if rd.get("frame"): frame = decode_frame(rd["frame"])
        new = score if done else max(rd["score"], 1); rlog = math.log(new) - math.log(score); score = new
        dk = 0 if done else max(0, rd["w"]["kills"] - k0)
        rw = -prof[3] if done else (prof[1] if meat else prof[0]) * max(rlog, 0.0) + min(rlog, 0.0) + prof[2] * dk   # meat pays the remains weight
        kills += dk
        OB.append(ob); SC.append(sca); A.append(a); LP.append(lp); V.append(v); R.append(rw); D.append(done)
        n += 1; h2, h1 = h1, a; best = max(best, score); S.update(score=score, kills=kills, prof=pname, decisions=S["decisions"] + 1, last_ok=time.time())
        if time.time() - t_stream > (0.09 if view else 4.5):
            t_stream = time.time()
            try: stream(sid, frame if view else None, ob, dict(t=time.time(), sid=sid, score=score, best=best, kills=kills, greedy=greedy, alive=not done,
                                             ep_s=round(time.time() - t0, 1), ver=B.policy.ver, a=a, boost=boost, prof=pname, watched=view))
            except Exception: pass
        if done:
            died = True; write_frag(sid, OB, SC, A, LP, V, R, D, B.policy.ver, 0.0)
            try: await env.page.evaluate("() => { window.__rl.release(); window.__rl.stop(); }")
            except Exception: pass
            break
        w = rd["w"]; k0 = w["kills"]
    S["alive"] = False
    rec = dict(t=time.time(), sid=sid, decisions=n, seconds=round(time.time() - t0, 1), start=start, final=score, best=best,
               kills=kills, died=died, greedy=greedy, ver=B.policy.ver, prof=pname)
    with open(f"{OUT}/dash/episodes.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
    S["episodes"] += 1

NB_MID = O.NB // 2


async def actor(env, sid, B, stop, S, greedy):
    while not stop.is_set():
        try: await episode(env, sid, B, stop, S, greedy); S["fails_row"] = 0
        except BaseException as e:
            if isinstance(e, asyncio.CancelledError): raise
            S["fails"] += 1; S["fails_row"] += 1; S["alive"] = False; S["err"] = f"{type(e).__name__}: {str(e)[:80]}"
            print(f"s{sid:03d}: {S['err']}; reloading", flush=True)
            await asyncio.sleep(min(30, 3 * S["fails_row"]))
            try: await asyncio.wait_for(env.close(), 30); await asyncio.wait_for(env.open(), 180)
            except Exception: await asyncio.sleep(10)


async def monitor(states, B, stop, rank):
    t0, n0 = time.time(), 0
    while not stop.is_set():
        await asyncio.sleep(5)
        el = time.time() - t0; dps = (B.n - n0) / el; t0, n0 = time.time(), B.n
        jdump(dict(t=time.time(), rank=rank, dps=dps, policy_ms=1000 * B.t / max(1, B.n), ver=B.policy.ver, sessions=states), f"{OUT}/dash/actor_{rank}.json")


async def watchdog(pw, a, px, sids, envs, browsers, tasks, states, B, stop):
    while not stop.is_set():
        await asyncio.sleep(10)
        for k, sid in enumerate(sids):
            S = states[k]
            if time.time() - S.get("last_ok", time.time()) < a.stale_s: continue
            print(f"watchdog: s{sid} stuck -> rebuilding browser", flush=True)
            S["last_ok"] = time.time(); S["rebuilds"] = S.get("rebuilds", 0) + 1; S["alive"] = False
            tasks[k].cancel()
            try: await asyncio.wait_for(asyncio.gather(tasks[k], return_exceptions=True), 15)
            except Exception: pass
            try: await asyncio.wait_for(browsers[k].close(), 20)
            except Exception: pass
            try:
                browsers[k] = await asyncio.wait_for(launch_browser(pw, proxy=px[k // a.per_proxy]), 60)
                envs[k] = SlitherEnv(browsers[k], nick=a.nick, render_fps=20, fpd=1, actions=[(0, 0)])
                await asyncio.wait_for(envs[k].open(), 120)
            except Exception as ex: print(f"watchdog: s{sid} reopen failed ({type(ex).__name__})", flush=True)
            tasks[k] = asyncio.create_task(actor(envs[k], sid, B, stop, S, S["greedy"]))


async def main(a):
    from playwright.async_api import async_playwright
    px = load_proxies(a.proxies)[a.proxy_lo:a.proxy_hi]
    sids = [(a.proxy_lo + i) * a.per_proxy + j for i in range(len(px)) for j in range(a.per_proxy)]
    B = Batcher(RemotePolicy() if os.environ.get("HUB") else Policy()); stop = asyncio.Event()
    states = [dict(sid=sid, alive=False, score=0, decisions=0, episodes=0, fails=0, fails_row=0, greedy=(sid % 10 == 9), err="") for sid in sids]
    async with async_playwright() as pw:
        envs, browsers = [], []
        for k, sid in enumerate(sids):
            b = await launch_browser(pw, proxy=px[k // a.per_proxy]); browsers.append(b)
            e = SlitherEnv(b, nick=a.nick, render_fps=20, fpd=1, actions=[(0, 0)])
            try: await e.open()
            except Exception as ex: print(f"s{sid} open failed: {ex}", flush=True)
            envs.append(e); await asyncio.sleep(a.stagger)
        print(f"rank {a.rank}: {len(sids)} sessions", flush=True)
        for S in states: S["last_ok"] = time.time()
        tasks = [asyncio.create_task(actor(e, sid, B, stop, states[k], states[k]["greedy"])) for k, (e, sid) in enumerate(zip(envs, sids))]
        await asyncio.gather(B.loop(), monitor(states, B, stop, a.rank), watchdog(pw, a, px, sids, envs, browsers, tasks, states, B, stop))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--proxies", default="/tmp/slither/proxies.txt"); p.add_argument("--per_proxy", type=int, default=4)
    p.add_argument("--proxy_lo", type=int, default=0); p.add_argument("--proxy_hi", type=int, default=20)
    p.add_argument("--rank", type=int, default=0); p.add_argument("--stagger", type=float, default=1.0)
    p.add_argument("--nick", default="sp"); p.add_argument("--stale_s", type=float, default=60)
    asyncio.run(main(p.parse_args()))
