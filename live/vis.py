import asyncio, math, sys, time, numpy as np
sys.argv = ["x"]; import live as Lv, obs as O
async def main():
    from playwright.async_api import async_playwright
    px = Lv.load_proxies("/tmp/slither/proxies.txt")
    async with async_playwright() as pw:
        b = await Lv.launch_browser(pw, proxy=px[3]); e = Lv.SlitherEnv(b, nick="sp", render_fps=20, fpd=1, actions=[(0, 0)]); await e.open()
        await e.reset()
        for i in range(40):
            r = await e.page.evaluate("""() => { const s = window.slither; let ms = 0, mf = 0, ns = 0;
              for (const o of (window.slithers||[])) { if (!o || o === s) continue; ns++; for (const q of (o.pts||[])) ms = Math.max(ms, Math.hypot(q.xx - s.xx, q.yy - s.yy)); ms = Math.max(ms, Math.hypot(o.xx - s.xx, o.yy - s.yy)); }
              for (const f of (window.foods||[])) if (f) mf = Math.max(mf, Math.hypot(f.xx - s.xx, f.yy - s.yy));
              return [ns, Math.round(ms), Math.round(mf), s.sc, Math.round(window.gsc*1000)/1000]; }""")
            print(r, flush=True)
            e.actions = [(15 if i % 10 < 5 else -15, 0)]; await e.step(0); await asyncio.sleep(0.4)
asyncio.run(main())
