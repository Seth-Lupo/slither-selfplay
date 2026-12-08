"""Watch the policy play real slither.io in a visible browser on this machine (one game, your own connection).

  .venv/bin/python live/watch.py                 # weights/recommended/live_finetuned.pt (scripts/get_weights.sh), 'meat_safe' profile, sampling
  ... watch.py --greedy --profile aggro --policy weights/recommended/selfplay_pretrained.pt
Loops forever (restarts after errors); every game is recorded with the panel to ~/slither/clips/ (--clips '' to turn off).

Profiles (graze, remains, kill, |death|): meat, meat_safe, meat_kill, hunter, aggro (see obs.py SWEEP). Ctrl-C to quit.
"""
import argparse, asyncio, base64, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "sp"), os.path.join(ROOT, "harness")]
import numpy as np, torch
import obs as O
from train import Net
from slither_env.env import SlitherEnv

NAMES = ["other bodies", "other heads", "head speed fwd", "head speed side", "food", "map edge", "own body", "other size", "remains"]
VIZ_JS = """(() => { if (window.__viz) return;
  const W = 420, cv = document.createElement('canvas'); cv.width = W; cv.height = 720;
  cv.style.cssText = 'position:fixed;right:0;top:0;z-index:99999;background:rgba(8,10,16,.88);pointer-events:none';
  document.body.appendChild(cv); const g = cv.getContext('2d'), names = %s;
  const img = (b64, ch, x, y, s) => { const raw = atob(b64), n = 64 * 64, id = g.createImageData(64, 64);
    for (let i = 0; i < n; i++) { for (let c = 0; c < 3; c++) id.data[4 * i + c] = raw.charCodeAt(ch === 3 ? 3 * i + c : i); id.data[4 * i + 3] = 255; }
    const t = document.createElement('canvas'); t.width = 64; t.height = 64; t.getContext('2d').putImageData(id, 0, 0);
    g.imageSmoothingEnabled = false; g.drawImage(t, x, y, s, s); };
  window.__viz = (d) => { g.clearRect(0, 0, W, 720); g.fillStyle = '#cbd5e1'; g.font = '12px sans-serif';
    // action dial: up = straight ahead, left/right = turn; inner bars = cruise, outer (orange) = boost
    const cx = W / 2, cy = 182, r0 = 30, L = 128, p = d.p; let mx = 1e-9; for (let t = 0; t < 32; t++) mx = Math.max(mx, p[t] + p[32 + t]);
    g.fillText('action probabilities (up = straight, sides = turn; orange = boost)', 12, 18);
    g.strokeStyle = '#334155'; g.beginPath(); g.arc(cx, cy, r0, Math.PI, 2 * Math.PI); g.stroke();
    for (let t = 0; t < 32; t++) { const f = (t - 15.5) / 15.5, a = -Math.PI / 2 + f * 1.4, c = Math.cos(a), s = Math.sin(a);
      const l0 = L * p[t] / mx, l1 = L * p[32 + t] / mx;
      g.lineWidth = 5; g.strokeStyle = '#60a5fa'; g.beginPath(); g.moveTo(cx + r0 * c, cy + r0 * s); g.lineTo(cx + (r0 + l0) * c, cy + (r0 + l0) * s); g.stroke();
      g.strokeStyle = '#f59e0b'; g.beginPath(); g.moveTo(cx + (r0 + l0) * c, cy + (r0 + l0) * s); g.lineTo(cx + (r0 + l0 + l1) * c, cy + (r0 + l0 + l1) * s); g.stroke();
      if (t === d.a %% 32) { g.fillStyle = d.a >= 32 ? '#f59e0b' : '#60a5fa'; g.beginPath(); g.arc(cx + (r0 - 10) * c, cy + (r0 - 10) * s, 5, 0, 7); g.fill(); } }
    if (d.sh) for (let t = 0; t < 32; t++) { const f = (t - 15.5) / 15.5, a = -Math.PI / 2 + f * 1.4, c = Math.cos(a), s = Math.sin(a);
      const ok0 = d.sh[t], ok1 = d.sh[32 + t]; if (ok0 && ok1) continue;
      g.lineWidth = 3; g.strokeStyle = !ok0 ? '#ef4444' : '#fca5a5'; g.beginPath(); g.moveTo(cx + (r0 - 6) * c, cy + (r0 - 6) * s); g.lineTo(cx + (r0 - 1) * c, cy + (r0 - 1) * s); g.stroke(); }
    if (d.sh) { g.fillStyle = d.ovr ? '#ef4444' : '#22c55e'; g.font = 'bold 12px sans-serif';
      g.fillText(d.ovr ? 'SHIELD: OVERRIDE' : 'shield on', W - 200, 18 + 18); g.font = '12px sans-serif';
      g.fillStyle = '#cbd5e1'; g.fillText(`shield overrides this game ${d.vet}`, W - 200, 18 + 34); }
    g.lineWidth = 1; g.fillStyle = '#cbd5e1';
    g.fillText(`boost ${(100 * d.pb).toFixed(0)}%%   value ${d.v.toFixed(2)}   profile ${d.prof}`, 12, cy + 26);
    // what the policy sees
    g.fillText('policy view (heading up)', 12, 232); img(d.rgb, 3, 12, 240, 150);
    g.fillText(d.info, 175, 252);
    for (let k = 0; k < 9; k++) { const x = 12 + (k %% 3) * 134, y = 410 + Math.floor(k / 3) * 102;
      g.fillText(names[k], x, y - 4); img(d.ch[k], 0, x, y, 84); } }; })();""" % json.dumps(NAMES)


def shield(w, me, lg, h1, T=7, HOLD=2, SUB=3, GAIN=0.65):
    """Veto only moves that DOOM the snake, using the self-play sim's physics (sim.py step):
    the command already sent (h1) lands first (1-decision lag), the candidate is held HOLD decisions, then the best of
    three escapes (straight / hard left / hard right, no boost) is tried for the rest of T*0.1 s. A move is vetoed iff
    every escape crashes. Crash = head within r_me + r_other - 6 of another body (rad = 14*sc, as sim.py), within that +10
    of another head (extrapolated along its heading), or past the edge. Turns at GAIN of commanded, speed ramps 0.45/decision.
    All vetoed: hardest turn, no boost, toward the side the policy prefers. Returns (action, safe[64], overridden)."""
    from scipy.spatial import cKDTree
    sc = min(6.0, me["sc"]); rme = 14.0 * sc; boost_ok = me.get("score", 99) > 15
    reach = O.VB * T * O.DT + 400.0
    P, R, H = [], [], []
    for o in w["sn"]:
        if o["me"]: continue
        p = O._path(o); ro = 14.0 * min(6.0, o["sc"]); m = ((p[:, 0] - me["x"]) ** 2 + (p[:, 1] - me["y"]) ** 2) < reach ** 2
        P.append(p[m]); R.append(np.full(m.sum(), rme + ro - 6.0, np.float32))
        v = o["sp"] * O.SP2UPS; H.append((o["x"], o["y"], v * math.cos(o["a"]), v * math.sin(o["a"]), rme + ro + 4.0))
    P = np.concatenate(P) if P else np.zeros((0, 2), np.float32); R = np.concatenate(R) if R else np.zeros(0, np.float32)
    H = np.array(H, np.float32).reshape(-1, 5)
    # command plan per rollout: [K, T] actions; K = 64 candidates x 3 escapes
    esc = np.array([O.NB // 2, 0, O.NB - 1]); K = O.NA * 3
    plan = np.empty((K, T), int); plan[:, 0] = h1
    cand = np.repeat(np.arange(O.NA), 3); plan[:, 1:1 + HOLD] = cand[:, None]; plan[:, 1 + HOLD:] = np.tile(esc, O.NA)[:, None]
    frac = ((plan % O.NB) - (O.NB - 1) / 2) / ((O.NB - 1) / 2)
    dang = frac * O.TURN * O.scang_of(sc) * O.DT * GAIN
    tgt = np.where((plan // O.NB == 1) & boost_ok, O.VB, O.V0)
    x = np.full(K, me["x"], np.float64); y = np.full(K, me["y"], np.float64); h = np.full(K, me["a"]); v = np.full(K, me["sp"] * O.SP2UPS)
    xs = np.empty((K, T * SUB)); ys = np.empty((K, T * SUB))
    for k in range(T):
        v = v + 0.45 * (tgt[:, k] - v)
        for j in range(SUB):
            h = h + dang[:, k] / SUB; x = x + v * O.DT / SUB * np.cos(h); y = y + v * O.DT / SUB * np.sin(h)
            xs[:, k * SUB + j] = x; ys[:, k * SUB + j] = y
    tt = (np.arange(T * SUB) + 1) * O.DT / SUB
    crash = np.hypot(xs - w["grd"], ys - w["grd"]) > w["grd"] * 0.98
    if len(P):
        tree = cKDTree(P); q = np.stack([xs.ravel(), ys.ravel()], 1)
        d, i = tree.query(q, k=8, distance_upper_bound=float(R.max()))
        Rp = np.append(R, 0.0)                                           # missing neighbours -> index len(P), radius 0
        crash |= (d < Rp[i]).any(1).reshape(crash.shape)
    if len(H):
        hx = H[:, 0, None, None] + H[:, 2, None, None] * tt; hy = H[:, 1, None, None] + H[:, 3, None, None] * tt   # [n,1,TS]
        crash |= ((hx - xs[None]) ** 2 + (hy - ys[None]) ** 2 < H[:, 4, None, None] ** 2).any(0)
    ok = ~crash.any(1)                                                   # rollout survives
    safe = ok.reshape(O.NA, 3).any(1)
    pick = int(lg.argmax())
    if safe[pick]: return pick, safe, False
    if safe.any(): return int(np.where(safe, lg, -np.inf).argmax()), safe, True
    pr = np.exp(lg - lg.max()); pr = pr[:O.NB] + pr[O.NB:]
    return (0 if pr[:O.NB // 2].sum() >= pr[O.NB // 2:].sum() else O.NB - 1), safe, True

READ = f"""() => {{ const st = window.__rl.state(); window.__rl.pull();
  return {{ alive: st.alive, score: st.score, w: window.__rlw ? window.__rlw({O.SPAN}) : null }}; }}"""


async def main(a):
    from playwright.async_api import async_playwright
    net = Net().eval(); ck = torch.load(os.path.expanduser(a.policy), map_location="cpu", weights_only=False)
    net.load_state_dict(ck["sd"] if isinstance(ck, dict) and "sd" in ck else ck)
    prof = tuple(a.w) if a.w else O.SWEEP[a.profile]
    if a.w: a.profile = "custom " + ",".join(f"{x:g}" for x in a.w)
    lim = ((0, 0.5), (1, 8), (0.5, 8), (2, 15))
    for x, (lo, hi), nm in zip(prof, lim, ("graze", "remains", "kill", "death")):
        if not lo <= x <= hi: print(f"warning: {nm} {x} is outside what self-play trained ({lo}-{hi}): behaviour unpredictable", flush=True)
    print(f"policy {a.policy} (ver {ck.get('ver', '?') if isinstance(ck, dict) else '?'}), profile {a.profile} {prof}, "
                                     f"{'greedy' if a.greedy else 'sampling'}{', SHIELD on' if a.shield else ''}", flush=True)
    clips = os.path.expanduser(a.clips) if a.clips else None
    if clips: os.makedirs(f"{clips}/.rec", exist_ok=True); print(f"recording every game to {clips}/", flush=True)
    while True:                                                    # loop forever; restart the browser after any error
        try:
            async with async_playwright() as pw:
                b = await pw.chromium.launch(headless=False, args=["--mute-audio", "--disable-background-timer-throttling",
                                                                    "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows"])
                while True: await play_one(a, b, net, prof, clips)
        except KeyboardInterrupt: raise
        except Exception as e: print(f"\n  restarting after {type(e).__name__}: {str(e)[:80]}", flush=True); await asyncio.sleep(3)


async def play_one(a, b, net, prof, clips):
    """One game in a fresh context (so each game is its own recording); saves the clip when it ends."""
    vp = (1600, 760)
    rec = dict(record_video_dir=f"{clips}/.rec", record_video_size=dict(width=vp[0], height=vp[1])) if clips else {}
    env = SlitherEnv(b, nick=a.nick, viewport=vp, render_fps=0, fpd=1, actions=[(0, 0)])
    env.context = await b.new_context(viewport=dict(width=vp[0], height=vp[1]), **rec); env.page = await env.context.new_page()
    stamp = time.strftime("%Y%m%d_%H%M%S"); t0 = time.time(); best = 0; kills = 0
    try:
        await env._load(); await env.page.evaluate("() => { window.__rlview = false; }")     # no frame capture (it stalls in a visible browser)
        print("starting a game...", flush=True); await env.reset(); await env.page.evaluate(O.PAGE_JS)
        if a.viz: await env.page.evaluate(VIZ_JS)
        h1 = h2 = O.NB // 2; vetoes = 0; cal = []; pa = pd = None; t0 = time.time(); n = 0; k0 = None; tn = time.time()
        while True:
            rd = await env.page.evaluate(READ)
            if not rd["alive"] or rd["w"] is None or not any(o["me"] for o in rd["w"]["sn"]):
                await asyncio.sleep(0.5)
                if not await env.page.evaluate("() => window.__rl.state().alive"): break
                continue
            w = rd["w"]; score = max(rd["score"], 1); best = max(best, score)
            if k0 is None: k0 = w["kills"]
            kills = w["kills"] - k0
            ob, sca, me = O.build(w, score, h1, h2, prof)
            with torch.no_grad():
                lg, val = net(torch.from_numpy(ob[None]).float(), torch.from_numpy(sca[None]))
            act = int(lg.argmax(-1)) if a.greedy else int(torch.distributions.Categorical(logits=lg).sample())
            safe, ovr = None, False
            if a.shield:
                lg0 = lg[0].float().numpy() if a.greedy else lg[0].float().numpy() + np.random.gumbel(size=O.NA)
                me['score'] = score; act, safe, ovr = shield(w, me, lg0, h1); vetoes += ovr
            dturn, boost = O.turn_of(act, me["sc"])
            if a.viz and n % 2 == 0:
                p = torch.softmax(lg[0].float(), -1).numpy(); x = ob.astype(np.float32)
                ch = [base64.b64encode((np.clip(np.abs(x[k]), 0, 1) * 255).astype(np.uint8).tobytes()).decode() for k in range(9)]
                d = dict(p=p.tolist(), a=act, pb=float(p[32:].sum()), v=float(val[0]), prof=a.profile, ch=ch,
                         rgb=base64.b64encode(O.view_rgb(ob).tobytes()).decode(), info=f"length {score:.0f}  kills {kills}",
                         sh=None if safe is None else [int(x) for x in safe], ovr=ovr, vet=vetoes)
                try: await env.page.evaluate("d => window.__viz && window.__viz(d)", d)
                except Exception: pass
            await env.page.evaluate(f"() => window.__rl.act({-dturn}, {boost})")
            if a.shield:                                           # geometry check: heading change vs command sent 1-2 decisions ago
                if pa is not None: cal.append((math.remainder(me['a'] - pa, 2 * math.pi), pd))
                pa, pd = me['a'], O.turn_of(h1, me['sc'])[0]
            h2, h1 = h1, act; n += 1
            if a.shot and n == 150: await env.page.screenshot(path=a.shot); print(f"\nscreenshot -> {a.shot}", flush=True)
            if n % 20 == 0: print(f"\r  {time.time() - t0:5.0f} s  length {score:6.0f}  best {best:6.0f}  kills {kills:3d}  {'BOOST' if boost else '     '}", end="", flush=True)
            tn += 0.1; await asyncio.sleep(max(0.0, tn - time.time())); tn = max(tn, time.time() - 0.05)
        await asyncio.sleep(1.5)                                   # keep the death in the clip
        if len(cal) > 50:
            c = np.array(cal); g = (c[:, 0] * c[:, 1]).sum() / max(1e-9, (c[:, 1] ** 2).sum()); print(f"\n  turn calibration: observed/commanded = {g:.2f} (sign + = shield geometry right)", end="")
        print(f"\n  died after {time.time() - t0:.0f} s, best length {best:.0f}, kills {kills}{f', shield overrides {vetoes}' if a.shield else ''}", flush=True)
    finally:
        video = env.page.video if clips else None
        try: await env.context.close()                             # finalises the recording
        except Exception: pass
        if video:
            try:
                src = await video.path(); secs = int(time.time() - t0)
                if best > 0: os.replace(src, f"{clips}/{stamp}_len{int(best)}_kills{kills}_{secs}s.webm"); print(f"  clip saved: {clips}/{stamp}_len{int(best)}_kills{kills}_{secs}s.webm", flush=True)
                else: os.remove(src)
            except Exception as e: print(f"  clip not saved ({type(e).__name__})", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.path.join(ROOT, "weights/recommended/live_finetuned.pt"))
    p.add_argument("--profile", default="meat_safe", choices=list(O.SWEEP))
    p.add_argument("--w", type=float, nargs=4, metavar=("GRAZE", "REMAINS", "KILL", "DEATH"), help="custom profile, e.g. --w 0.3 8 2 15 (death as a positive number)"); p.add_argument("--greedy", action="store_true")
    p.add_argument("--shield", action=argparse.BooleanOptionalAction, default=False, help="veto moves that hit a body or the edge within 0.5 s")
    p.add_argument("--nick", default="rl-agent"); p.add_argument("--no-viz", dest="viz", action="store_false")
    p.add_argument("--clips", default=os.path.join(ROOT, "clips"), help="directory for per-game recordings ('' = off)")
    p.add_argument("--shot", default="")                                          # (testing) screenshot after 15 s of play
    try: asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt: pass
