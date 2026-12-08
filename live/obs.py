"""Live slither.io -> the exact observation the self-play policy was trained on (sp/sim.py World.observe, v4 view).

The page returns a compact world (window.__rlw): every visible snake (head, angle, speed, thickness, body points) and
food near our head. We rasterise it on a 20-unit grid aligned to world coordinates and sample it the same way the
simulator does: 64x64 heading-up, zoom by size, 4 max-pooled sub-samples per cell, 8 channels + 8 scalars.
Coordinates are used raw (screen y down): the simulator's geometry is the same in any handedness, and the action
mapping below keeps the convention (positive turn = increasing angle).
"""
import math, numpy as np

CELL, V0, VB, TURN, DT = 20.0, 176.0, 425.0, math.radians(240.0), 0.1
NB, NA, OBS, NCH, NSC = 32, 64, 64, 9, 14
REM_SZ = 13          # pellets this big are remains of dead snakes (sim channel 8)
PROFILE = (0.25, 4.0, 4.0, 6.0)
SWEEP = {'meat': (0.3, 8.0, 0.5, 15.0), 'meat_safe': (0.4, 6.0, 0.5, 15.0), 'meat_kill': (0.3, 8.0, 1.0, 12.0), 'hunter': (0.3, 8.0, 2.0, 15.0), 'aggro': (0.3, 8.0, 5.0, 15.0)}   # live5: meat + survival first, kills second (graze, remains, kill, |death|)
LIVE_MIX = ['aggro', 'aggro', 'meat_safe', 'meat_safe']   # live5 AGGRO phase from v~716 (2026-11-09); was 3x meat_safe + meat
SP2UPS = 30.4            # game sp -> units/s (cruise sp 5.79 = 176 u/s, boost 14 = 425 u/s)
SPAN = 2700              # world units around the head the page sends (view half-diagonal at max zoom ~2260)
L = 2 * int(SPAN / CELL) + 8

PAGE_JS = """(() => { window.__rlw = (span) => {
  const s = window.slither; if (!s) return null; const hx = s.xx, hy = s.yy, S2 = span * span, sn = [], fd = [];
  for (const o of (window.slithers || [])) { if (!o || o.dead) continue; const px = [], py = [];
    for (const q of (o.pts || [])) { if (!q || q.dying) continue; const dx = q.xx - hx, dy = q.yy - hy;
      if (dx * dx + dy * dy < S2) { px.push(Math.round(q.xx)); py.push(Math.round(q.yy)); } }
    const dx = o.xx - hx, dy = o.yy - hy; if (!px.length && dx * dx + dy * dy >= S2) continue;
    sn.push({ me: o === s, x: o.xx, y: o.yy, a: o.ang, sp: o.sp, sc: o.sc || 1, px, py }); }
  for (const f of (window.foods || [])) { if (!f) continue; const dx = f.xx - hx, dy = f.yy - hy;
    if (dx * dx + dy * dy < S2) fd.push(Math.round(f.xx), Math.round(f.yy), f.sz); }
  return { grd: window.grd || 16384, sn, fd, kills: s.kill_count || 0 }; }; })();"""

_o = (np.arange(OBS) + 0.5 - OBS / 2) * CELL
_FI, _RJ = np.meshgrid(-_o, _o, indexing="ij")
OF, ORR = _FI.flatten(), _RJ.flatten()


def sc_of_score(score):  # sim: sc from length (used only for zoom/turn when the page's sc is missing)
    sct = max(2.0, (max(score, 1.0) / 4.2) ** (1 / 1.26)); return min(6.0, 1 + (sct - 2) / 106)
def scang_of(sc): return 0.13 + 0.87 * ((7 - sc) / 6) ** 2
def zoom_of(sc): return min(2.5, max(1.0, 1 + 0.3 * (sc - 1)))


def near_remains(w, me, reach=90.0):
    """Were remains of dead snakes within eating reach of our head? (live growth can't tell pellets apart otherwise)"""
    if not w["fd"]: return False
    f = np.asarray(w["fd"], np.float32).reshape(-1, 3); f = f[f[:, 2] >= REM_SZ]
    return bool(len(f)) and bool((((f[:, 0] - me["x"]) ** 2 + (f[:, 1] - me["y"]) ** 2) < (reach + 14 * me["sc"]) ** 2).any())


def _path(o, step=20.0):
    """Body points plus the head, interpolated to <= 20 units apart, like the sim body (one point per cell)."""
    p = np.stack([np.asarray(o["px"] + [o["x"]], np.float32), np.asarray(o["py"] + [o["y"]], np.float32)], 1)
    if len(p) < 2: return p
    d = np.linalg.norm(np.diff(p, axis=0), axis=1); k = np.maximum(1, np.ceil(d / step)).astype(int)
    seg = np.repeat(np.arange(len(d)), k); t = (np.arange(len(seg)) - np.repeat(np.cumsum(k) - k, k)) / k[seg]   # vectorised (same values)
    return np.concatenate([p[seg] + (p[seg + 1] - p[seg]) * t[:, None], p[-1:]])


def build(w, score, a1, a2, prof=PROFILE):
    """v4 view (as sp/sim.py): bodies and heads at true width as coverage fractions, zoom capped at 1.6.
    w: page world, score: length, a1/a2: last two actions, prof: reward profile -> obs [9,64,64] f16, sca [14] f32, me"""
    from scipy.spatial import cKDTree
    VIEW_R2 = (OBS / 2 * CELL * 1.6 * 1.415 + 6 * CELL) ** 2
    me = next(o for o in w["sn"] if o["me"])
    hx, hy, ang = me["x"], me["y"], me["a"]; sc = min(6.0, me["sc"])
    bx, by = math.floor(hx / CELL) - L // 2, math.floor(hy / CELL) - L // 2
    food = np.zeros((L, L), np.float32); rem = np.zeros((L, L), np.float32)
    rb = lambda s_: min(4, math.floor(14.0 * min(6.0, s_) / CELL))                     # sim disc radius bucket (cells)
    OP, OT, OS, HP, HT, HV, MP = [], [], [], [], [], [], []
    for o in w["sn"]:
        p = _path(o); t = rb(o["sc"])
        p = p[(p[:, 0] - hx) ** 2 + (p[:, 1] - hy) ** 2 < VIEW_R2]               # only what can appear in the view
        if not len(p): continue
        if o["me"]: MP.append(p); mt = t; continue
        OP.append(p); OT.append(np.full(len(p), t, np.float32)); OS.append(np.full(len(p), min(6.0, o["sc"]) / 6, np.float32))
        v = o["sp"] * SP2UPS; HP.append((o["x"], o["y"])); HT.append(t); HV.append((v * math.cos(o["a"]), v * math.sin(o["a"])))
    if w["fd"]:
        f = np.asarray(w["fd"], np.float32).reshape(-1, 3)
        gx = np.floor(f[:, 0] / CELL).astype(np.int64) - bx; gy = np.floor(f[:, 1] / CELL).astype(np.int64) - by
        m = (gx >= 0) & (gx < L) & (gy >= 0) & (gy < L)
        val = (f[:, 2] / 6.0) ** 2; big = f[:, 2] >= REM_SZ       # pellet value ~ (size/6)^2: normal 0.25..2.3, remains 5+
        np.add.at(food, (gy[m & ~big], gx[m & ~big]), val[m & ~big]); np.add.at(rem, (gy[m & big], gx[m & big]), val[m & big])
        np.minimum(food, 50.0, out=food); np.minimum(rem, 50.0, out=rem)
    c, s = math.cos(ang), math.sin(ang); z = min(1.6, zoom_of(sc))
    G, Rm = w["grd"], w["grd"] * 0.98
    X, Y = [], []
    for df, dr in ((-.25, -.25), (-.25, .25), (.25, -.25), (.25, .25)):
        of = (OF + df * CELL) * z; orr = (ORR + dr * CELL) * z
        X.append(hx + of * c - orr * s); Y.append(hy + of * s + orr * c)
    X, Y = np.stack(X), np.stack(Y); Q = np.stack([X.ravel(), Y.ravel()], 1)                 # [4*4096, 2] sample points
    snap = lambda a: (np.floor(a / CELL) + 0.5) * CELL                                  # everything on the sim's 20-unit grid
    Qc = snap(Q)

    def octa(dx, dy, r):                                         # sim: max-pool octagon (2r+1)x(2q+1) U (2q+1)x(2r+1)
        q = (r * 7 + 5) // 10; ax, ay = np.abs(dx) / CELL, np.abs(dy) / CELL
        return ((ax <= r + 1e-3) & (ay <= q + 1e-3)) | ((ax <= q + 1e-3) & (ay <= r + 1e-3))
    b0 = np.zeros(len(Q), np.float32); z0 = np.zeros(len(Q), np.float32); m0 = np.zeros(len(Q), np.float32)
    if OP:
        P = snap(np.concatenate(OP)); T = np.concatenate(OT); S = np.concatenate(OS); P, u = np.unique(np.concatenate([P, T[:, None], S[:, None]], 1), axis=0, return_index=True)
        T, S, P = P[:, 2].astype(int), P[:, 3], P[:, :2]
        d, ix = cKDTree(P).query(Qc, k=12, distance_upper_bound=6.5 * CELL); ok = ix < len(P); ixc = np.minimum(ix, len(P) - 1)
        hit = ok & octa(Qc[:, None, 0] - P[ixc, 0], Qc[:, None, 1] - P[ixc, 1], T[ixc]); b0 = hit.any(1).astype(np.float32); z0 = np.where(hit, S[ixc], 0).max(1)
    if MP:
        Pm = np.unique(snap(np.concatenate(MP)), axis=0)
        d, ix = cKDTree(Pm).query(Qc, k=12, distance_upper_bound=6.5 * CELL); ok = ix < len(Pm); ixc = np.minimum(ix, len(Pm) - 1)
        m0 = (ok & octa(Qc[:, None, 0] - Pm[ixc, 0], Qc[:, None, 1] - Pm[ixc, 1], mt)).any(1).astype(np.float32)
    h1 = np.zeros(len(Q), np.float32); hv = np.zeros((len(Q), 2), np.float32)
    if HP:
        HPa = snap(np.asarray(HP, np.float32)); hit = octa(Qc[:, None, 0] - HPa[None, :, 0], Qc[:, None, 1] - HPa[None, :, 1], np.asarray(HT)[None])
        k = hit.argmax(1); h1 = hit.any(1).astype(np.float32); hv = np.asarray(HV, np.float32)[k] * h1[:, None]
    gx = np.floor(Q[:, 0] / CELL).astype(np.int64) - bx; gy = np.floor(Q[:, 1] / CELL).astype(np.int64) - by
    ok = (gx >= 0) & (gx < L) & (gy >= 0) & (gy < L); gx = gx.clip(0, L - 1); gy = gy.clip(0, L - 1)
    fo = np.log1p(food[gy, gx]) * ok / 2; ro = np.log1p(rem[gy, gx]) * ok / 2
    e1 = ((((Q[:, 0] - G) ** 2 + (Q[:, 1] - G) ** 2) > Rm ** 2) | ~ok).astype(np.float32)
    f1 = (hv[:, 0] * c + hv[:, 1] * s) / VB; r1 = (-hv[:, 0] * s + hv[:, 1] * c) / VB
    R = lambda a: a.reshape(4, OBS * OBS)
    hsel = R(h1).argmax(0)                                       # head speed from a sub-sample that saw the head
    pick = lambda a: R(a)[hsel, np.arange(OBS * OBS)]
    ch = [R(b0).mean(0), R(h1).mean(0), pick(f1), pick(r1), R(fo).max(0), R(e1).max(0), R(m0).mean(0), R(z0).max(0), R(ro).max(0)]
    obs = np.stack(ch).reshape(NCH, OBS, OBS).astype(np.float16)
    boost = me["sp"] > 10
    d = max(1e-3, math.hypot(hx - G, hy - G)); bear = math.atan2(G - hy, G - hx) - ang
    tf = lambda h: ((h % NB) - (NB - 1) / 2) / ((NB - 1) / 2)
    g, wr, wk, wd = prof
    sca = np.array([float(boost), min(1.0, me["sp"] * SP2UPS / VB), math.log(max(score, 1)) / 10, (Rm - d) / Rm, math.sin(bear), math.cos(bear),
                    tf(a1), float(a1 // NB), tf(a2), float(a2 // NB),
                    g / 0.5, math.log(wr) / math.log(8), math.log(wk / 0.5) / math.log(16), math.log(wd / 2) / math.log(7.5)], np.float32)
    return obs, sca, me


def turn_of(a, sc, gain=1.0):   # the sim now models the lag and 60-90% turn gain, so no compensation
    """action -> (heading change in radians, positive = increasing angle, boost). gain: the game lags commanded targets."""
    frac = ((a % NB) - (NB - 1) / 2) / ((NB - 1) / 2)
    return frac * TURN * scang_of(min(6.0, sc)) * DT * gain, int(a // NB)


def view_rgb(o):
    """[8,64,64] -> [64,64,3] uint8, same colours as the self-play dashboard."""
    o = o.astype(np.float32); rgb = np.zeros((OBS, OBS, 3), np.float32)
    rgb += o[4, ..., None].clip(0, 1) * np.array([90, 70, 140])
    rgb += o[8, ..., None].clip(0, 1) * np.array([200, 170, 40])
    rgb = np.where((o[5] > 0)[..., None], np.array([90, 30, 30]), rgb)
    rgb = np.where((o[6] > 0)[..., None], np.array([60, 110, 200]), rgb)
    b = 0.5 + 0.5 * o[7]
    rgb = np.where((o[0] > 0)[..., None], np.stack([b * 80, b * 220, b * 140], -1), rgb)
    rgb = np.where((o[1] > 0)[..., None], np.array([255, 255, 255]), rgb)
    rgb[OBS // 2 - 1:OBS // 2 + 1, OBS // 2 - 1:OBS // 2 + 1] = (255, 220, 0)
    return rgb.clip(0, 255).astype(np.uint8)


def scalars(w, me, score, a1, a2, prof=PROFILE):
    """The 14 numbers: boosting, speed, log length, edge distance, bearing to centre, last two actions, reward profile."""
    hx, hy, ang = me["x"], me["y"], me["a"]; G, Rm = w["grd"], w["grd"] * 0.98
    boost = me["sp"] > 10
    d = max(1e-3, math.hypot(hx - G, hy - G)); bear = math.atan2(G - hy, G - hx) - ang
    tf = lambda h: ((h % NB) - (NB - 1) / 2) / ((NB - 1) / 2)
    g, wr, wk, wd = prof
    sca = np.array([float(boost), min(1.0, me["sp"] * SP2UPS / VB), math.log(max(score, 1)) / 10, (Rm - d) / Rm, math.sin(bear), math.cos(bear),
                    tf(a1), float(a1 // NB), tf(a2), float(a2 // NB),
                    g / 0.5, math.log(wr) / math.log(8), math.log(wk / 0.5) / math.log(16), math.log(wd / 2) / math.log(7.5)], np.float32)
    return sca


def build_batch(items, dev):
    """GPU v4 views for a batch of games, exactly as sp/sim.py: points stamped on a 20-unit grid around each head, grown to
    their snake's octagon (max-pools by radius bucket), sampled 4x per view cell (coverage = mean, others = max).
    items: list of (w, score, a1, a2, prof) -> obs [B,9,64,64] float16 (on dev), sca [B,14] numpy, mes"""
    import torch, torch.nn.functional as F
    B = len(items); LL = L * L; mes, base = [], []
    oP, oB, oR, oS, mP, mB, mR, hP, hB, hR, hK, vel, fP, fB, fV, fRm = ([] for _ in range(16))
    for b, (w, score, a1, a2, prof) in enumerate(items):
        me = next(o for o in w["sn"] if o["me"]); mes.append(me)
        bx, by = math.floor(me["x"] / CELL) - L // 2, math.floor(me["y"] / CELL) - L // 2; base.append((bx, by))
        V = [(0.0, 0.0)]
        for o in w["sn"]:
            p = _path(o); r = min(4, math.floor(14.0 * min(6.0, o["sc"]) / CELL))
            if o["me"]: mP.append(p); mB.append(np.full(len(p), b)); mR.append(np.full(len(p), r)); continue
            oP.append(p); oB.append(np.full(len(p), b)); oR.append(np.full(len(p), r)); oS.append(np.full(len(p), min(6.0, o["sc"]) / 6, np.float32))
            v = o["sp"] * SP2UPS; V.append((v * math.cos(o["a"]), v * math.sin(o["a"])))
            hP.append((o["x"], o["y"])); hB.append(b); hR.append(r); hK.append(len(V) - 1)
        vel.append(np.asarray(V, np.float32))
        if w["fd"]:
            f = np.asarray(w["fd"], np.float32).reshape(-1, 3); fP.append(f[:, :2]); fB.append(np.full(len(f), b))
            fV.append((f[:, 2] / 6.0) ** 2); fRm.append(f[:, 2] >= REM_SZ)
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    bxy = T(base)                                                              # [B,2] grid origin (cells)

    def flat(P, bi):                                                          # world points -> flat cell index in [B*L*L], valid mask
        g = torch.floor(P / CELL) - bxy[bi]; ok = (g >= 0).all(1) & (g < L).all(1); g = g.clamp(0, L - 1).long()
        return bi * LL + g[:, 1] * L + g[:, 0], ok

    def disc(P, bi, r, val):                                                  # amax-stamp val, grow each point to its octagon
        out = torch.zeros(B, 1, L, L, device=dev)
        if P is None: return out
        fl, ok = flat(P, bi)
        for k in range(5):
            m = ok & (r == k)
            if not bool(m.any()): continue
            g = torch.zeros(B * LL, device=dev); g.scatter_reduce_(0, fl[m], val[m], "amax"); g = g.view(B, 1, L, L)
            if k:
                q = (k * 7 + 5) // 10
                g = torch.maximum(F.max_pool2d(g, (2 * k + 1, 2 * q + 1), 1, (k, q)), F.max_pool2d(g, (2 * q + 1, 2 * k + 1), 1, (q, k)))
            out = torch.maximum(out, g)
        return out
    cat = lambda xs, dt=torch.float32: T(np.concatenate(xs), dt) if xs else None
    oPt, oBt, oRt = cat(oP), cat(oB, torch.long), cat(oR, torch.long)
    occ = disc(oPt, oBt, oRt, torch.ones(len(oPt), device=dev)) if oP else disc(None, 0, 0, 0)
    osz = disc(oPt, oBt, oRt, cat(oS)) if oP else occ
    mPt = cat(mP); own = disc(mPt, cat(mB, torch.long), cat(mR, torch.long), torch.ones(len(mPt), device=dev)) if mP else disc(None, 0, 0, 0)
    hid = disc(T(hP), T(hB, torch.long), T(hR, torch.long), T(hK)) if hP else disc(None, 0, 0, 0)
    food = torch.zeros(B * LL, device=dev); rem = torch.zeros(B * LL, device=dev)
    if fP:
        fl, ok = flat(cat(fP), cat(fB, torch.long)); fv = cat(fV); rm = T(np.concatenate(fRm), torch.bool)
        food.index_add_(0, fl[ok & ~rm], fv[ok & ~rm]); rem.index_add_(0, fl[ok & rm], fv[ok & rm])
        food.clamp_(max=50.0); rem.clamp_(max=50.0)
    # sample points: [B, 4, 4096]
    hx = T([m["x"] for m in mes]); hy = T([m["y"] for m in mes]); an = T([m["a"] for m in mes])
    z = torch.clamp(1 + 0.3 * (torch.clamp(T([m["sc"] for m in mes]), max=6.0) - 1), 1.0, 1.6)
    c, s_ = torch.cos(an)[:, None, None], torch.sin(an)[:, None, None]
    off = T([(-.25, -.25), (-.25, .25), (.25, -.25), (.25, .25)]); OFt, ORt = T(OF), T(ORR)
    of = (OFt[None, None] + off[None, :, :1] * CELL) * z[:, None, None]; orr = (ORt[None, None] + off[None, :, 1:] * CELL) * z[:, None, None]
    X = hx[:, None, None] + of * c - orr * s_; Y = hy[:, None, None] + of * s_ + orr * c
    gx = torch.floor(X / CELL) - bxy[:, 0, None, None]; gy = torch.floor(Y / CELL) - bxy[:, 1, None, None]
    ok = (gx >= 0) & (gx < L) & (gy >= 0) & (gy < L)
    fi = torch.arange(B, device=dev)[:, None, None] * LL + gy.clamp(0, L - 1).long() * L + gx.clamp(0, L - 1).long()
    get = lambda g: g.reshape(-1)[fi] * ok
    b0, z0, m0 = get(occ), get(osz), get(own); hk = get(hid).long(); h1 = (hk > 0).float()
    VT = torch.zeros(B, max(len(v) for v in vel), 2, device=dev)
    for b, v in enumerate(vel): VT[b, :len(v)] = T(v)
    hv = VT[torch.arange(B, device=dev)[:, None, None], hk]                    # [B,4,4096,2]
    f1 = (hv[..., 0] * c + hv[..., 1] * s_) / VB; r1 = (-hv[..., 0] * s_ + hv[..., 1] * c) / VB
    sel = h1.argmax(1, keepdim=True); pick = lambda a: a.gather(1, sel).squeeze(1)
    G = T([w["grd"] for w, *_ in items])[:, None, None]
    e1 = (((X - G) ** 2 + (Y - G) ** 2 > (0.98 * G) ** 2) | ~ok).float()
    ch = [b0.mean(1), h1.mean(1), pick(f1), pick(r1), (torch.log1p(get(food)) / 2).amax(1), e1.amax(1), m0.mean(1), z0.amax(1), (torch.log1p(get(rem)) / 2).amax(1)]
    obs = torch.stack(ch, 1).view(B, NCH, OBS, OBS).half()
    sca = np.stack([scalars(w, mes[b], score, a1, a2, prof) for b, (w, score, a1, a2, prof) in enumerate(items)])
    return obs, sca, mes
