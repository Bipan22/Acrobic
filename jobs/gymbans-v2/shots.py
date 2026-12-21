# Banned Gymnastics Moves — shot engine. usage: main.py s e out.mp4 [scale]   |  main.py stills f1,f2,... outdir
import sys, os, json, math, subprocess, functools
sys.path.insert(0, os.environ['ENGINE_DIR'])
import numpy as np, cv2
from styles import arena as G
import core as C
from styles.arena import W, H, FPS, clamp, lerp, ease_io, ease_out, ease_in, back_out, smooth, damp, fr
D = os.environ['JOB_DIR'].rstrip('/') + '/'
WORDS = json.load(open(D + 'words.json'))
OFF = 1.0
def wd(w, after=0.):
    for x in WORDS:
        if x['word'].lower().strip(".,:'") == w.lower() and x['start'] + OFF >= after - 1e-6: return x['start'] + OFF
    raise KeyError(w)
NFR = 1786; T_END = NFR / FPS; LOOP = .40
RIGS = json.load(open(D + 'rigs.json'))
YS, XS = np.mgrid[0:1920, 0:1080].astype(np.float32)

# ---------------------------------------------------------------- helpers
def pv(n): return C.plate_arr(n)
def anchor(n, geom, px, py, ox=0., oy=0., par=0., dolly=0., dref=.5, pc=(W / 2, H * .55)):
    """plate pixel -> screen, including the depth parallax / dolly of view()."""
    P, Dm = pv(n); s, x0, y0 = geom
    Sx, Sy = px * s - x0, py * s - y0
    k = float(Dm[int(clamp(py, 0, P.shape[0] - 1)), int(clamp(px, 0, P.shape[1] - 1))]) - dref
    f = 1. / (1. + dolly * k); cx, cy = pc
    X = cx + (Sx - cx + (par + .9 * ox) * k + .25 * ox) / f
    Y = cy + (Sy - cy + .9 * oy * k + .25 * oy) / f
    return X, Y
def plate_pt(n, fx_, fy_):
    P, _ = pv(n); return fx_ * P.shape[1], fy_ * P.shape[0]
def cam_shake(f, t, hits, z=1.0, cx=W / 2, cy=H / 2):
    dx, dy, rr = C.shake_at(t, hits, decay=8.)
    if abs(dx) + abs(dy) + abs(rr) > .05 or abs(z - 1) > 1e-4:
        G.zoom_frame(f, z * (1.012 if abs(dx) + abs(dy) > .05 else 1.), cx, cy, dx, dy, rr)
    return f

@functools.lru_cache(64)
def SP(name, height, flip=False, key=.30, rim=.45, ao=.30, sun=(-1., -1.)):
    return G.sprite(name, height=height, flip=flip, key=key, rim=rim, ao=ao, sun=sun)
@functools.lru_cache(32)
def PUP(name, height, flip=False, rim=.45):
    return G.Puppet(name, RIGS[name], height, flip=flip, rim=rim)
def dark_fg(img, k=.32, blur=6.):
    im = img.copy(); im[..., :3] *= k
    p = int(blur * 3) + 2; im = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    pre = np.dstack([im[..., :3] * im[..., 3:4], im[..., 3:4]]); pre = cv2.GaussianBlur(pre, (0, 0), blur)
    return np.dstack([pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4), pre[..., 3]]).astype(np.float32)
@functools.lru_cache(16)
def FAN(name, height, k=.30, blur=5.):
    P = G.Puppet(name, RIGS[name], height, rim=.6)
    return P, k, blur
def fan_put(f, t, name, height, x, y, ph=0., k=.30, blur=5., rate=2.6, amp=4., on=True):
    P, k_, b_ = FAN(name, height, k, blur)
    c = (math.sin((t * rate + ph) * 2 * math.pi) * .5 + .5) ** 2 if on else .5
    a = amp * (c - .5) * 2
    comp = P.render({'foreL': -a, 'foreR': a})
    comp = dark_fg(comp, k, blur)
    hh, ww = comp.shape[:2]
    C.put(f, comp, x, y + 6 * math.sin(t * 1.7 + ph), 1., 0, anchor=(.5, (P.pad + P.h) / hh))
    return c

MOTES = C.Motes(110, seed=4, col=(1., .95, .85), vx=6, vy=-3, size=(1.0, 2.4), alpha=(.25, .5))
CHALKM = C.Motes(90, seed=9, col=(.95, .96, 1.), vx=3, vy=5, size=(1.0, 2.6), alpha=(.2, .45))
HAZE_CACHE = {}
def cone(key, apex, bl, br, soft=80):
    if key not in HAZE_CACHE: HAZE_CACHE[key] = G.cone_mask(apex, bl, br, soft)
    return HAZE_CACHE[key]

# ---------------------------------------------------------------- headlines (global list, VO-word anchored)
HL = []
def hl(text, t_in, t_out, row): HL.append((text, t_in, t_out, row))

# ======================================================================== SHOTS
# CO 0.00-1.00 cold open: Korbut standing on the high bar, crowd, flashbulbs, snap pull-back
def s_co(t):
    n = 'p_bars_munich'
    z = lerp(1.95, 1.62, ease_out(t / .5)); fx_, fy_ = .47, .50
    ox, oy = C.float_cam(t, 4, 3)
    f, geom, dep = C.view(n, z, fx_, fy_, ox, oy, par=lerp(-14, 6, t), dolly=.04)
    G.haze(f, t, cone('co', (60, -200), (-200, 1500), (900, 1500), 120), .10)
    bx, by = anchor(n, geom, *plate_pt(n, .47, .518), ox, oy, lerp(-14, 6, t), .04)
    P = PUP('k_stand', 470)
    P.put(f, bx, by + 4, anchor=(.52, .985), angles={'armL': 3 * math.sin(t * 3), 'armR': -3 * math.sin(t * 3 + .5)},
          breath=.006 * math.sin(t * 2 * math.pi * .45), shadow=None)
    G.flashbulbs(f, t, (0, 560, W, 1150), rate=4, seed=2, size=22)
    fan_put(f, t, 'fan2', 780, 170, H + 330, ph=.1, k=.20, blur=7.); fan_put(f, t, 'fan1', 860, 930, H + 380, ph=.45, k=.20, blur=7.)
    return f, 'gold'

# A1 1.00-2.90 hook: strobe fan of the flip in a single spotlight
def s_a1(t):
    n = 'p_spot_dark'; u = (t - 1.0) / 1.9
    z = lerp(1.06, 1.16, ease_io(u)); par = lerp(-34, 30, ease_io(u))
    ox, oy = C.float_cam(t, 5, 4, 1.)
    f, geom, dep = C.view(n, z, .5, .55, ox, oy, par=par, dolly=.06 * u)
    G.haze(f, t, cone('a1', (W / 2, -100), (260, 1700), (820, 1700), 90), .14)
    cx, cy, r = W / 2 + 10, 1130, 300
    arc = np.array([(cx + r * math.cos(a_), cy + r * .95 * math.sin(a_)) for a_ in np.linspace(math.radians(70), math.radians(70 - 330), 90)], np.float32)
    G.ink(f, t, arc, 1.04, 16, thick=7, dash=(22, 14), alpha=.9, head=30)
    G.rot_arrow(f, t, cx, cy, 70, 1.5, 8, cw=False, thick=6)
    pos = lambda deg: (cx + r * math.cos(math.radians(deg)), cy + r * .95 * math.sin(math.radians(deg)))
    items = [(1.06, SP('k_takeoff', 400), *pos(62), 1., (0, -14)),
             (1.30, SP('k_air1', 290, True), *pos(-20), 1., (12, -12)),
             (1.54, SP('k_air2', 400), *pos(-95), 1., (-14, -4)),
             (1.78, SP('k_hang', 420), *pos(-175), 1., (-8, 14))]
    G.strobe(f, t, items, ghost=.40)
    MOTES.draw(f, t, (ox, oy), .8)
    return f, 'gold'

# A2 2.90-5.65 rule book: FIG page slides up, crash push on "wiped", strike on "out", BANNED stamp in the gap
PAGE_HOOK = None
def s_a2(t):
    global PAGE_HOOK
    n = 'p_desk_rules'; u = (t - 2.9) / 2.75
    z = lerp(1.05, 1.12, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 2.)
    f, geom, dep = C.view(n, z, .45, .6, ox, oy, par=lerp(-12, 12, u), dolly=.05 * u)
    G.rack(f, dep, .9, .9)
    if PAGE_HOOK is None: PAGE_HOOK = G.page_card('hook', 800)
    img, anch, s = PAGE_HOOK
    px, py = 540, 1200
    G.card_slide(f, t, img, px, py, 2.98, None, rot=(-8., -3.), blur=6., dur=10)
    th = math.radians(-3.); c_, s_ = math.cos(th), math.sin(th)
    def pp(x, y):
        dx, dy = x - img.shape[1] / 2, y - img.shape[0] / 2
        return px + dx * c_ - dy * s_, py + dx * s_ + dy * c_
    x0, y0, x1, y1 = anch['KORBUT']
    a, b = pp(x0, y0 + 4), pp(x1 + 40, y1 - 2)
    G.strike(f, t, a[0], a[1], b[0], b[1], wd('out', 4) , dur=4, thick=12)
    G.circle(f, t, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 230, 70, wd('rule', 4) + .05, dur=6, thick=8)
    kx, ky = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2          # struck KORBUT row
    G.stamp(f, t, 'BANNED', kx + 40, ky + 6, T_STAMP1, rot=-8., size=170)
    z2 = G.crash(t, wd('wiped', 3), 1.10, 7) if t < 5.0 else 1.10
    cam_shake(f, t, [(T_STAMP1, 9)], z2, 540, 1150)
    return f, 'gold'

# B1 5.65-8.25 Munich 1972 arena: crane down + push; timeline lands on 1972
def s_b1(t):
    n = 'p_arena_1972'; u = (t - 5.65) / 2.6
    z = lerp(1.18, 1.06, ease_out(u)); fy_ = lerp(.40, .52, ease_io(u))
    ox, oy = C.float_cam(t, 5, 3, 3.)
    f, geom, dep = C.view(n, z, .5, fy_, ox, oy, par=lerp(26, -20, ease_io(u)), dolly=.07 * u)
    G.flashbulbs(f, t, (0, 500, W, 1500), rate=5, seed=5, size=18)
    G.haze(f, t, cone('b1', (W * .3, -100), (-300, 1600), (1200, 1400), 120), .08)
    G.timeline(f, t, 5.80, 1972, y=1720)
    return f, 'gold'

# B2 8.25-10.05 Korbut chalking (puppet: hands rub + claps, head tilt), rack focus to her
def s_b2(t):
    n = 'p_chalk'; u = (t - 8.25) / 1.8
    z = lerp(1.04, 1.10, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 4.)
    f, geom, dep = C.view(n, z, .55, .55, ox, oy, par=lerp(-20, 14, u), dolly=.04)
    G.rack(f, dep, lerp(.95, .2, ease_io(u * 1.6)), 1.0)
    P = PUP('k_chalk', 2050)
    rub = math.sin(t * 2 * math.pi * 2.6)
    claps = [8.62, 9.12, 9.62]
    cl = 0.
    for tc in claps:              # small, eased clap accent (the hinge stays within the seam's overlap)
        k = (t - tc) * FPS
        if -4 <= k < 0: cl = -2.5 * ease_io(1 + k / 4)
        elif 0 <= k < 5: cl = -2.5 * ease_io(1 - k / 5)
    head = 3.5 * ease_io(clamp((t - wd('olga', 9)) / .4)) - 1.5
    P.put(f, 360 + ox * 1.3, H + 260 + oy, anchor=(.5, 1.), angles={'hands': 1.8 * rub + cl, 'head': head},
          breath=.005 * math.sin(t * 2 * math.pi * .4))
    for i, tc in enumerate(claps): G.chalk_puff(f, t, tc, 820, 760, n=9, spread=170, rise=90, size=1.2, alpha=.55, seed=11 + i)
    CHALKM.draw(f, t, (ox, oy), 1.)
    return f, 'gold'

# B3 10.05-12.00 low-angle bars: hanging -> crouched on top of the high bar ("climbs on top"); HIGH BAR label
def bars_low_cam(t, z0, z1, t0, T, fx_=.56, fy_=.47, parA=(-16, 12)):
    u = (t - t0) / T; z = lerp(z0, z1, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 5.)
    par = lerp(parA[0], parA[1], ease_io(u))
    f, geom, dep = C.view('p_bars_low', z, fx_, fy_, ox, oy, par=par, dolly=.05 * u)
    G.haze(f, t, cone('bl', (W * .35, -200), (-200, 1300), (1000, 1300), 110), .09)
    return f, geom, dep, ox, oy, par, .05 * u
def bar_y(px):           # high bar line in plate fractions (.31,.42)->(.82,.50)
    return .42 + (px - .31) / .51 * .08
def bar_front(f, base, bx, by, x0, x1, slope=.28, thr=.30):
    """re-composite the plate's high bar over a figure between screen x0..x1 (bar rows found per column in the clean plate)."""
    X0, X1 = int(max(0, x0)), int(min(W, x1)); m = np.zeros((H, X1 - X0), np.float32)
    L = base[..., :3].mean(axis=2)
    for i, x in enumerate(range(X0, X1)):
        yc = by + 8 + slope * (x - bx); ya, yb = int(yc - 40), int(yc + 40)
        col = L[ya:yb, x] > thr
        rr = np.where(col)[0]
        if len(rr): m[ya + rr.min():ya + rr.max() + 1, i] = 1.
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    ramp = np.clip((X1 - 1 - np.arange(X0, X1)) / 5., 0, 1)[None]        # soft end at the hands
    m *= ramp
    f[:, X0:X1] = f[:, X0:X1] * (1 - m[..., None]) + base[:, X0:X1] * m[..., None]
def s_b3(t):
    """hang -> FRONT SUPPORT (real in-between pose: hips up over the bar, arms straight) -> crouch on top.
    Each change is a 3-frame pose swap with an upward motion smear; no sprite rotation."""
    f, geom, dep, ox, oy, par, dl = bars_low_cam(t, 1.22, 1.30, 10.05, 1.95)
    n = 'p_bars_low'
    bx, by = anchor(n, geom, *plate_pt(n, .56, bar_y(.56)), ox, oy, par, dl)
    tsw = wd('top', 10.3) - .08                 # crouch lands just before "top"
    tsp = wd('climbs', 10.0) + .19              # front support mid-"climbs"
    HANG, SUP, CRO = SP('k_hang', 470), SP('k_support', 440), SP('k_crouch', 300)
    def hang(a, lift, sm=None): C.put(f, HANG, bx + 6, by - 28 - lift, 1., 0, anchor=(.55, .0), alpha=a, motion=sm)
    def sup(a, rise, sm=None): C.put(f, SUP, bx + 2, by - 6 - rise, 1., 0, anchor=(.46, .49), alpha=a, motion=sm)
    def cro(a, sm=None, sc=1.): C.put(f, CRO, bx - 10, by + 6, sc, 0, anchor=(.62, .985), alpha=a, motion=sm)
    base = f.copy()
    if t < tsp:
        lift = ease_in(clamp((t - 10.12) / (tsp - 10.12))) * 34          # pull-up starts on "climbs"
        hang(1., lift)
    elif t < tsw:
        k = fr(t, tsp) / 3.; rise = 10 * ease_out(clamp(fr(t, tsp) / 6.))
        if k < 1: hang(1 - k * k, 34 + 30 * k, (0, -10 * (1 - k)))
        sup(clamp(k), rise, (0, -12 * (1 - k)) if k < 1 else None)
    else:
        k = fr(t, tsw) / 3.
        if k < 1: sup(1 - k * k, 10 + 14 * k, (0, -10 * (1 - k)))
        cro(clamp(k), (0, 8 * (1 - k)) if k < 1 else None, 1. + .03 * damp(t - tsw, 20, 9))
    if tsp <= t < tsw + 3 / FPS:      # the near part of the bar passes IN FRONT of her hips in the front support
        bar_front(f, base, bx, by, bx - 190, bx - 9)
    G.chalk_puff(f, t, tsp, bx, by, n=5, spread=70, rise=24, size=.5, alpha=.4, seed=20)
    G.chalk_puff(f, t, tsw, bx, by, n=7, spread=90, rise=30, size=.6, alpha=.5, seed=21)
    G.ink(f, t, [(bx + 260, by - 300), (bx + 170, by - 120), (bx + 80, by - 22)], wd('high', 10.8), 6, thick=6, head=26)
    G.label(f, t, 'HIGH BAR', bx + 150, by - 330, wd('high', 10.8), None, size=58, col=G.RED)
    cam_shake(f, t, [(tsp, 2), (tsw, 4)])
    return f, 'gold'

# B4 12.00-12.80 she stands up: crouch -> stand, arms out for balance (T) -> arms swing up to the V (pose swaps, each 3 f
# with a motion smear); after the V lands only a small hinge settle (<= 5 deg) inside the joint overlap
def s_b4(t):
    f, geom, dep, ox, oy, par, dl = bars_low_cam(t, 1.42, 1.48, 12.0, .8, fx_=.56, fy_=.375)
    n = 'p_bars_low'
    bx, by = anchor(n, geom, *plate_pt(n, .56, bar_y(.56)), ox, oy, par, dl)
    ts = wd('stands', 12); tv = ts + .27
    CRO, TST = SP('k_crouch', 390), SP('k_stand_t', 524)
    P = PUP('k_stand', 600)
    if t < ts + .1:
        k = clamp(fr(t, ts) / 3.)
        C.put(f, CRO, bx - 13, by + 8, 1., 0, anchor=(.62, .985), alpha=1 - k * k, motion=(0, -8 * k) if 0 < k < 1 else None)
    if ts <= t < tv + .1:
        k = clamp(fr(t, ts) / 3.); ko = clamp(fr(t, tv) / 3.)
        C.put(f, TST, bx + 2, by + 8, 1., 0, anchor=(.555, .985), alpha=k * (1 - ko * ko),
              motion=(0, -12 * (1 - k)) if k < 1 else ((0, -10 * ko) if ko > 0 else None), sq=(1., lerp(.93, 1., ease_out(k))))
    if t >= tv:
        k = clamp(fr(t, tv) / 3.)
        a = lerp(-5, 0, ease_out(clamp((t - tv) / .2))) + 2.5 * damp(t - tv - .2, 18, 8)
        P.put(f, bx, by + 8, anchor=(.52, .985), angles={'armL': a, 'armR': -a}, breath=.006 * math.sin(t * 2.6),
              alpha=k, motion=(0, -14 * (1 - k)) if k < 1 else None)
    return cam_shake(f, t, [(ts, 3), (tv, 2)], G.pull_in(t, 12.0, 1.06, 8)), 'gold'

# B5 12.80-15.85 trick diagram + strobe backflip, catch on the same bar (cable ping + chalk + shake)
def s_b5(t):
    f, geom, dep, ox, oy, par, dl = bars_low_cam(t, 1.10, 1.16, 12.8, 3.05, fx_=.55, fy_=.40, parA=(10, -14))
    n = 'p_bars_low'
    bx, by = anchor(n, geom, *plate_pt(n, .56, bar_y(.56)), ox, oy, par, dl)
    tc = wd('catches', 13.5)
    arc = G.path_pts('loop', (bx + 30, by - 20), (bx - 40, by + 10), h=560)
    G.ink(f, t, arc, wd('throws', 12.5), 12, thick=7, dash=(22, 14), alpha=.9)
    G.rot_arrow(f, t, bx + 20, by - 300, 80, wd('backflip', 12.8), 8, cw=False)
    items = [(12.84, SP('k_takeoff', 360), bx + 20, by - 170, 1., (0, -10)),
             (wd('backflip', 12.8), SP('k_air1', 250, True), bx + 120, by - 450, 1., (10, -16)),
             (13.62, SP('k_air2', 330), bx - 10, by - 520, 1., (-16, 0)),
             (tc, SP('k_hang', 380), bx + 8, by + 170, 1., (0, 18))]
    G.strobe(f, t, items, ghost=.36)
    if t >= tc:
        G.chalk_puff(f, t, tc, bx + 8, by - 10, n=10, spread=140, rise=40, size=.8, alpha=.6, seed=31)
    G.ink(f, t, G.path_pts('arc', (bx + 230, by - 120), (bx + 40, by - 8), h=90), wd('same', 14.5), 6, thick=6, head=24)
    G.label(f, t, 'SAME BAR', bx + 240, by - 150, wd('same', 14.5), None, size=56)
    return cam_shake(f, t, [(tc, 10)], G.pull_in(t, 12.8, 1.05, 8)), 'gold'

# C1 15.85-18.55 1977: Mukhina salutes the judges (shoulder + elbow rig), timeline 1972 -> 1977, fans clap
def s_c1(t):
    n = 'p_arena_1977'; u = (t - 15.85) / 2.7
    z = lerp(1.12, 1.20, ease_io(u)); ox, oy = C.float_cam(t, 5, 3, 6.)
    f, geom, dep = C.view(n, z, .5, .50, ox, oy, par=lerp(30, -24, ease_io(u)), dolly=.06 * u)
    G.haze(f, t, cone('c1', (W * .5, 300), (-100, 1500), (1180, 1500), 140), .07, (1., .88, .7))
    x, y = anchor(n, geom, *plate_pt(n, .48, .72), ox, oy, lerp(30, -24, ease_io(u)), .06 * u)
    te = wd('elena', 17)
    # salute: at attention, then on "Elena" the arms swing out (T) and up to the V: two pose swaps (3 f each, upward smear);
    # once the V lands only a small hinge settle (<= 5 deg shoulders, 3 deg elbows) inside the joint overlap
    t1, t2 = te - .07, te + .13
    C.contact(f, x, y, 260, 40, .5)
    ATT, MT = SP('m_attention', 747), SP('m_salute_t', 746)
    hd = 2 * math.sin(t * 1.3)
    if t < t1 + .1:
        k = clamp(fr(t, t1) / 3.)
        C.put(f, ATT, x, y, 1., 0, anchor=(.499, .99), alpha=1 - k * k, motion=(0, -6 * k) if 0 < k < 1 else None,
              sq=(1., 1. + .006 * math.sin(t * 2 * math.pi * .4)))
    if t1 <= t < t2 + .1:
        k = clamp(fr(t, t1) / 3.); ko = clamp(fr(t, t2) / 3.)
        C.put(f, MT, x, y, 1., 0, anchor=(.499, .99), alpha=k * (1 - ko * ko),
              motion=(0, -12 * (1 - k)) if k < 1 else ((0, -10 * ko) if ko > 0 else None))
    if t >= t2:
        k = clamp(fr(t, t2) / 3.)
        ua = ease_out(clamp((t - t2) / .25)); a = lerp(-5, 0, ua) + 2. * damp(t - t2 - .25, 16, 8)
        fa = lerp(-3, 0, ease_out(clamp((t - t2 - .04) / .25)))
        P = PUP('m_salute', 860)
        P.put(f, x, y, anchor=(.49, .99), angles={'armL': a, 'armR': -a, 'foreL': fa, 'foreR': -fa, 'head': hd},
              breath=.006 * math.sin(t * 2 * math.pi * .4), alpha=k, motion=(0, -14 * (1 - k)) if k < 1 else None)
    on = t > te
    fan_put(f, t, 'fan1', 980, 170, H + 240, .2, on=on); fan_put(f, t, 'fan3', 1050, 930, H + 260, .7, on=on)
    G.timeline(f, t, 15.95, 1977, t_move=wd('seventy-seven', 16) - .05, prev=1972, y=1720)
    return f, 'amber'

# C2 18.55-21.80 twisting strobe over the bars + twist helix; + FULL TWIST chip
def s_c2(t):
    n = 'p_bars_side'; u = (t - 18.55) / 3.25
    z = lerp(1.40, 1.32, ease_out(u)); ox, oy = C.float_cam(t, 4, 3, 7.)   # tighter: bar sits lower, flips clear the headline zone
    par = lerp(-30, 26, ease_io(u))
    f, geom, dep = C.view(n, z, .45, .31, ox, oy, par=par, dolly=.05)
    bx, by = anchor(n, geom, *plate_pt(n, .45, .43), ox, oy, par, .05)
    G.haze(f, t, cone('c2', (W * .7, -100), (300, 1500), (1300, 1500), 120), .08)
    arc = G.path_pts('loop', (bx + 30, by - 10), (bx - 40, by + 10), h=300)
    G.ink(f, t, arc, wd('harder', 19) - .2, 12, thick=7, dash=(22, 14), alpha=.9)
    items = [(wd('harder', 19), SP('m_twist1', 290), bx + 150, by - 185, 1., (12, -14)),
             (19.95, SP('m_twist2', 330), bx - 10, by - 190, 1., (-14, -4)),
             (wd('full', 20.3), SP('m_twist1', 290, True), bx - 165, by - 140, 1., (-8, 14))]
    G.strobe(f, t, items, ghost=.40)
    G.twist_helix(f, t, arc[8:60], wd('full', 20.3), 14, amp=30, turns=4, thick=5)
    G.chip(f, t, '+ FULL TWIST', 600, 1560, wd('twist', 20.5), None, 'red', 46, 2.5, 'l')
    return cam_shake(f, t, [], G.pull_in(t, 18.55, 1.05, 8)), 'amber'

# D1 21.80-24.90 judges raise score cards (arm rig), fans clap, 1978 champion chip, timeline 1977 -> 1978
def s_d1(t):
    n = 'p_judges'; u = (t - 21.8) / 3.1
    z = lerp(1.04, 1.12, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 8.)
    par = lerp(-20, 16, ease_io(u))
    f, geom, dep = C.view(n, z, .5, .55, ox, oy, par=par, dolly=.04)
    base = f.copy()
    tw = wd('world', 22.5)
    for i, (nm, px, h, d0) in enumerate([('judge1', .20, 560, 0.), ('judge2', .53, 540, .10), ('judge3', .84, 550, .20)]):
        x, y = anchor(n, geom, *plate_pt(n, px, .745), ox, oy, par, .04)
        ua = ease_out(clamp((t - tw - d0) / .32)); a = lerp(-28, 0, ua) + 3 * damp(t - tw - d0 - .32, 18, 9)
        P = PUP(nm, h)
        P.put(f, x, y, anchor=(.55, 1.0), angles={'arm': a}, breath=.004 * math.sin(t * 2.2 + i))
    # table re-composited in front of the judges (plate below the table edge)
    tx, ty = anchor(n, geom, *plate_pt(n, .5, .742), ox, oy, par, .04)
    yy = int(ty); m = np.zeros((H, 1), np.float32); m[yy:] = 1; m = cv2.GaussianBlur(m, (0, 0), 1.5)[..., None]
    f[:] = f * (1 - m) + base * m
    on = t > wd('champion', 22.8)
    fan_put(f, t, 'fan2', 900, 150, H + 220, .3, on=on); fan_put(f, t, 'fan1', 980, 960, H + 250, .8, on=on)
    G.chip(f, t, '1978 · STRASBOURG · ALL-AROUND', 70, 1420, wd('seventy-eight', 23.5) - .1, None, 'gold', 38, 2.6, 'l')
    G.timeline(f, t, 21.9, 1978, t_move=wd('seventy-eight', 23.5), prev=1977, y=1720)
    return f, 'amber'

# D2 24.90-26.50 training hall, tighter two-shot: the coach jabs his pointing finger at Mukhina on "kept" and "pushing"
# (double pump each: arm hinge flick inside the seam overlap + forward lean), each jab accented by a red tick burst at the
# fingertip and a 3 % camera punch toward the finger; Mukhina's head dips on the second; grade cools
D2_JABS = None
def _d2_jabs():
    global D2_JABS
    if D2_JABS is None:
        a, b = wd('kept', 25.2), wd('pushing', 25.5)
        D2_JABS = [a, a + .17, b, b + .17]
    return D2_JABS
def s_d2(t):
    n = 'p_training'; u = (t - 24.9) / 1.6
    z = lerp(1.30, 1.38, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 9.)
    par = lerp(24, -18, ease_io(u)); sc = z / 1.14
    f, geom, dep = C.view(n, z, .55, .56, ox, oy, par=par, dolly=.05)
    G.rack(f, dep, .75, .6)
    mx, my = anchor(n, geom, *plate_pt(n, .30, .86), ox, oy, par, .05)
    cx, cy = anchor(n, geom, *plate_pt(n, .74, .88), ox, oy, par, .05)
    C.contact(f, mx, my, 220 * sc, 34 * sc, .45); C.contact(f, cx, cy, 300 * sc, 40 * sc, .45)
    jabs = _d2_jabs()
    a = -3.; lean = 0.; hit = []
    for tj in jabs:
        k = (t - tj) * FPS
        if -2 <= k < 0: a += 3.5 * ease_io(1 + k / 2); lean += .5 * ease_io(1 + k / 2)        # tiny wind-up
        elif 0 <= k < 7:
            e = math.exp(-k / 2.2) * math.cos(k * .55)
            a += -9. * e; lean += -1.6 * e                                                   # snap toward her, settle
        if 0 <= k < 7: hit.append(tj)
    nod = 3 * ease_io(clamp((t - 25.45) / .3)) - 1.5 + (-2.2 * math.exp(-max(0., t - jabs[2] - .05) * 9) if t > jabs[2] + .05 else 0.)
    PM = PUP('m_listen', 760)
    PM.put(f, mx, my, s=sc, anchor=(.55, .99), angles={'head': nod}, breath=.006 * math.sin(t * 2 * math.pi * .5))
    PC = PUP('coach', 900)
    PC.put(f, cx + lean * 4 * sc, cy, s=sc, anchor=(.55, .99), angles={'arm': a, 'head': 2.5 * math.sin(t * 5.5)},
           breath=.005 * math.sin(t * 2.5), sq=(1., 1. + .004 * lean))
    # fingertip in screen space (arm rotates clockwise + about the shoulder pivot)
    hh, ww = PC.h * sc, PC.w * sc
    bx0, by0 = cx + lean * 4 * sc - .55 * ww, cy - .99 * hh
    px_, py_ = bx0 + .58 * ww, by0 + .20 * hh; fx0, fy0 = bx0 + .011 * ww, by0 + .135 * hh
    th = math.radians(a)
    fx1 = px_ + (fx0 - px_) * math.cos(th) - (fy0 - py_) * math.sin(th)
    fy1 = py_ + (fx0 - px_) * math.sin(th) + (fy0 - py_) * math.cos(th)
    for j, tj in enumerate(jabs):
        k = (t - tj) * FPS
        if 0 <= k < 7:     # red tick burst at the fingertip, pointing at her
            L0, L1 = 30 + 13 * k, 84 + 22 * min(k, 3)
            al = 1. if k < 4 else 1 - (k - 4) / 3
            for d_ in (-28, 0, 28):
                an = math.radians(180 + d_ + (6 if j % 2 else -6))
                pts = [(fx1 + math.cos(an) * L0, fy1 + math.sin(an) * L0), (fx1 + math.cos(an) * L1, fy1 + math.sin(an) * L1)]
                G.ink(f, t, pts, tj, 2, thick=9, alpha=.95 * al)
    CHALKM.draw(f, t, (ox, oy), .6)
    zp = 1.
    for tj in jabs[::2]:
        k = (t - tj) * FPS
        if 0 <= k < 12: zp *= 1 + .05 * (ease_out(clamp(k / 2)) if k < 2 else math.exp(-(k - 2) / 4))
    hits = [(tj, 3) for tj in jabs[::2]]
    dx, dy, rr = C.shake_at(t, hits, decay=8.)
    zc = G.pull_in(t, 24.9, 1.05, 8) * zp
    G.zoom_frame(f, zc, fx1, fy1, dx, dy, rr)
    return f, ('amber', 'cold', ease_io(u))

# E1 26.50-28.90 calendar tears to 3 JULY 1980; timeline 1978 -> 1980
def s_e1(t):
    n = 'p_gym_wall'; u = (t - 26.5) / 2.4
    z = lerp(1.06, 1.14, ease_io(u)); ox, oy = C.float_cam(t, 3, 2, 10.)
    f, geom, dep = C.view(n, z, .5, .5, ox, oy, par=lerp(-16, 16, u), dolly=.05)
    pages = [('JUNE 1980', 28), ('JUNE 1980', 29), ('JUNE 1980', 30), ('JULY 1980', 1), ('JULY 1980', 2), ('JULY 1980', 3)]
    t3 = wd('third', 27)
    times = [26.72, 26.84, 26.95, 27.03, t3 - .04]
    G.calendar(f, t, 770 + ox * .5, 980 + oy * .5, pages, times, 1.0, t_in=26.52)
    G.timeline(f, t, 26.6, 1980, t_move=wd('eighty', 28) - .05, prev=1978, y=1720)
    return cam_shake(f, t, [(t3, 4)], G.pull_in(t, 26.5, 1.05, 8)), 'cold'

# E2 28.90-31.05 empty Moscow arena two weeks out: crane down from the roof trusses with strong parallax; banners sway in
# the draught, the floodlight banks strike up one after another, a follow-spot sweeps the empty stands; zoom-through into E3
TZ = 30.85
@functools.lru_cache(1)
def _banner_w():
    P, _ = pv('p_moscow'); h, w = P.shape[:2]
    a = P.astype(np.int32)
    red = (a[..., 0] > 45) & (a[..., 0] > a[..., 1] * 1.7) & (a[..., 0] > a[..., 2] * 1.5)
    Wb = np.zeros((h, w), np.float32)
    for (x0, x1, y0, y1) in [(.080, .140, .300, .452), (.195, .250, .300, .452), (.315, .367, .300, .450),
                             (.910, .980, .225, .414), (0., .018, .310, .455)]:
        X0, X1, Y0, Y1 = int(x0 * w), int(x1 * w), int(y0 * h), int(y1 * h)
        m = red[Y0:Y1, X0:X1].astype(np.float32)
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        yy = (np.arange(Y1 - Y0, dtype=np.float32) / (Y1 - Y0))[:, None]
        m *= np.clip((yy - .04) / .96, 0, 1) ** 1.3
        Wb[Y0:Y1, X0:X1] = np.maximum(Wb[Y0:Y1, X0:X1], m)
    return cv2.GaussianBlur(Wb, (0, 0), 6)
def _e2_warp(t, mx, my, dep):
    wv = cv2.remap(_banner_w(), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ph = mx * .012 + my * .006
    dx = wv * (7.5 * np.sin(t * 2.3 + ph) + 2.5 * np.sin(t * 5.1 + ph * 1.7))
    return dx.astype(np.float32), (wv * 1.2 * np.sin(t * 3.0 + ph)).astype(np.float32)
E2_LIGHTS = [(.321, .530, 29.10), (.753, .548, 29.36)]
def s_e2(t):
    n = 'p_moscow'; u = (t - 28.9) / 2.15
    z = lerp(1.10, 1.26, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 11.)
    fy_ = lerp(.42, .58, ease_io(u)); par = lerp(40, -34, ease_io(u))          # crane down + lateral truck
    f, geom, dep = C.view(n, z, lerp(.46, .54, ease_io(u)), fy_, ox, oy, par=par, dolly=.11 * u, warp=_e2_warp, t=t)
    # floodlight banks strike up: 3-frame flicker then a steady bloom + beam haze
    for i, (lx, ly, ton) in enumerate(E2_LIGHTS):
        k = (t - ton) * FPS
        fl = 0. if k < 0 else ([.9, .15, 1.0, .4][int(k)] if k < 4 else .70 + .04 * math.sin(t * 40 + i))
        X, Y = anchor(n, geom, *plate_pt(n, lx, ly), ox, oy, par, .11 * u)
        # lamp dark until it strikes (the plate's lamp + its pool are dimmed locally)
        x0_, y0_, x1_, y1_ = int(max(0, X - 260)), int(max(0, Y - 200)), int(min(W, X + 260)), int(min(H, Y + 460))
        if x1_ > x0_ and y1_ > y0_:
            yy_, xx_ = np.mgrid[y0_:y1_, x0_:x1_].astype(np.float32)
            gm = np.exp(-((xx_ - X) / 70.) ** 2 - ((yy_ - Y) / 70.) ** 2) * .85 + np.exp(-((xx_ - X) / 200.) ** 2 - ((yy_ - Y - 230) / 210.) ** 2) * .45
            f[y0_:y1_, x0_:x1_] *= (1 - np.clip(gm, 0, .9) * (1 - min(fl, 1.)))[..., None]
        if fl <= 0: continue
        G.glow(f, X, Y, 52, (.85, .93, 1.), .75 * fl)
        G.haze(f, t, cone('e2L%d_%d' % (i, int(Y // 40)), (X, Y), (X - 260, Y + 520), (X + 260, Y + 520), 70), .07 * fl, (.8, .9, 1.))
    # follow-spot sweeping the empty stands (moving pool + beam)
    sw = lerp(-.15, 1.15, clamp((t - 29.0) / 1.85))
    px, py = anchor(n, geom, *plate_pt(n, lerp(.04, .96, ease_io(clamp(sw))), .515 + .025 * math.sin(sw * 3.1)), ox, oy, par, .11 * u)
    pool = np.zeros((H // 4, W // 4), np.float32)
    cv2.ellipse(pool, (int(px / 4), int(py / 4)), (44, 26), -8, 0, 360, 1., -1, cv2.LINE_AA)
    pool = cv2.resize(cv2.GaussianBlur(pool, (0, 0), 9), (W, H), interpolation=cv2.INTER_LINEAR)
    f += (pool * .55)[..., None] * np.array([.95, .97, 1.], np.float32) * (f.mean(axis=2, keepdims=True).clip(.08, 1) * 2.5 + .05)
    G.haze(f, t, G.cone_mask((W * .86, 140), (px - 110, py), (px + 110, py), 40), .13, (.85, .92, 1.))
    G.haze(f, t, cone('e2', (W * .45, 200), (0, 1500), (1080, 1500), 140), .05, (.8, .9, 1.))
    CHALKM.draw(f, t, (ox, oy), .5)
    G.chip(f, t, 'GAMES OPEN · 19 JULY 1980', 70, 1440, wd('olympics', 30.2), None, 'black', 38, 2.6, 'l')
    zz = G.zoom_through(t, TZ, 1.6, 6)
    if t >= TZ:
        prev = G.zoom_through(t - 1 / FPS, TZ, 1.6, 6)
        G.zoom_frame(f, zz, W / 2, H * .6); G.snap_blur(f, prev, zz, W / 2, H * .6)
    return f, 'cold'

# E3 31.05-36.75 floor move: take-off, trick diagram 1.5 flips / 1.5 twists / dive roll, strobe
def s_e3(t):
    n = 'p_floor_dark'; u = (t - 31.05) / 5.7
    z = lerp(1.08, 1.16, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 12.)
    par = lerp(-24, 20, ease_io(u))
    f, geom, dep = C.view(n, z, .5, .52, ox, oy, par=par, dolly=.05)
    zi = G.pull_in(t, 31.05, 1.35, 15)
    G.haze(f, t, cone('e3', (W * .5, 300), (100, 1700), (980, 1700), 120), .08, (.85, .92, 1.))
    gx, gy = 250, 1560            # take-off spot (screen)
    C.contact(f, gx, gy, 200, 30, .5)
    tt = wd('trained', 31.2)
    C.put(f, SP('t_takeoff', 640, sun=(1., -1.)), gx, gy, 1., 0, anchor=(.5, .985), alpha=ease_out(clamp((t - tt) / .2)))
    arc = G.path_pts('arc', (gx + 30, gy - 600), (820, gy - 110), h=330)
    G.ink(f, t, arc, wd('one', 32.4), 14, thick=7, dash=(22, 14), alpha=.9)
    p1, p2 = arc[32], arc[58]
    G.rot_arrow(f, t, p1[0], p1[1], 175, wd('flips', 33), 9, cw=True, turns=1.25, a0=150, thick=6)
    G.rot_arrow(f, t, p2[0], p2[1] + 10, 150, wd('twists', 34), 9, cw=False, turns=1.25, a0=-20, thick=5)
    roll = np.array([(820 + 110 * math.cos(a_), gy - 60 + 55 * math.sin(a_)) for a_ in np.linspace(-1.6, 4.4, 50)], np.float32)
    G.ink(f, t, np.vstack([arc[-1:], roll]), wd('dive', 35), 10, thick=7, dash=(18, 12), head=26)
    G.label(f, t, 'DIVE ROLL', 720, gy + 90, wd('roll', 35.5), None, size=52)
    items = [(wd('flips', 33) - .05, SP('t_tuck', 300, sun=(1., -1.)), p1[0], p1[1], 1., (8, -14)),
             (wd('twists', 34) - .05, SP('t_invert', 340, sun=(1., -1.)), p2[0], p2[1], 1., (12, 4))]
    G.strobe(f, t, items, ghost=.38)
    G.chip(f, t, 'THOMAS SALTO', 70, 1720, wd('floor', 31.5), None, 'black', 40, 2.6, 'l')
    if zi > 1.0005: G.zoom_frame(f, zi, W / 2, H * .6)
    if t < 31.05 + 2 / FPS: G.snap_blur(f, G.pull_in(t - 1 / FPS, 31.05, 1.35, 15), zi, W / 2, H * .6)
    return f, 'cold'

# F1 36.75-38.25 freeze on the take-off; ghosts stop mid-air and fade; desaturate. Dip to black from "landed".
TDIP = 37.95
def s_f1(t):
    n = 'p_floor_dark'; u = (t - 36.75) / 1.5
    z = lerp(1.30, 1.40, ease_io(u)); ox, oy = C.float_cam(t, 2, 2, 13.)
    f, geom, dep = C.view(n, z, .42, .56, ox, oy, par=lerp(-8, 8, u), dolly=.05)
    G.haze(f, t, cone('f1', (W * .5, 200), (100, 1700), (980, 1700), 120), .06, (.85, .92, 1.))
    gx, gy = 380, 1640
    C.contact(f, gx, gy, 260, 36, .5)
    C.put(f, SP('t_takeoff', 900, sun=(1., -1.)), gx, gy, 1., 0, anchor=(.5, .985))
    a = .30 * (1 - ease_in(clamp((t - 37.1) / .7)))
    if a > .01:
        for (nm, h, x, y) in [('t_tuck', 400, 640, 980), ('t_invert', 440, 870, 1100)]:
            im = SP(nm, h, sun=(1., -1.)).copy(); im[..., :3] *= np.array([.8, .88, 1.05], np.float32)
            C.put(f, im, x, y, 1., 0, alpha=a)
    k = clamp((t - TDIP) / .28); f *= 1 - ease_in(k)
    return f, ('cold', 'somber', ease_io(clamp((t - 36.8) / .5)))

# F2 38.25-40.75 aftermath: the empty mat under one dim light, chalk dust settling
def s_f2(t):
    n = 'p_empty_mat'; u = (t - 38.25) / 2.5
    z = lerp(1.10, 1.03, ease_out(u)); ox, oy = C.float_cam(t, 2, 1.5, 14.)
    f, geom, dep = C.view(n, z, .5, .52, ox, oy, par=lerp(10, -10, u), dolly=.04)
    G.haze(f, t, cone('f2', (W * .5, 150), (120, 1400), (960, 1400), 120), .07, (.8, .88, 1.))
    CHALKM.draw(f, t * .6, (ox, oy), 1.0)
    f *= ease_in(clamp((t - 38.30) / .55)) * (1 + .02 * math.sin(t * 9))
    return f, 'somber'

# F3 40.75-44.20 cold empty hall, grips on the bench. Slider move along the bench (strong parallax) + slow push; a cloud
# passes the windows (light dims and returns, its shadow band slides across floor and bench); the hanging sleeve stirs in
# the draught; dust drifts through the shafts; rack focus bench -> window
@functools.lru_cache(1)
def _sleeve_w():
    P, _ = pv('p_bench'); h, w = P.shape[:2]
    Wb = np.zeros((h, w), np.float32)
    X0, X1, Y0, Y1 = int(.70 * w), int(.95 * w), int(.66 * h), int(.82 * h)
    yy = (np.arange(Y1 - Y0, dtype=np.float32) / (Y1 - Y0))[:, None]
    Wb[Y0:Y1, X0:X1] = np.clip((yy - .25) / .75, 0, 1) ** 1.5
    return cv2.GaussianBlur(Wb, (0, 0), 18)
@functools.lru_cache(1)
def _win_mask():
    P, _ = pv('p_bench'); L = P.astype(np.float32).mean(axis=2) / 255.
    return cv2.GaussianBlur(np.clip((L - .55) / .3, 0, 1), (0, 0), 25)
def _f3_warp(t, mx, my, dep):
    wv = cv2.remap(_sleeve_w(), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    dx = wv * (3.2 * np.sin(t * 1.9) + 1.2 * np.sin(t * 4.3 + 1.))
    return dx.astype(np.float32), None
def s_f3(t):
    n = 'p_bench'; u = (t - 40.75) / 3.45
    z = lerp(1.06, 1.17, ease_io(u)); ox, oy = C.float_cam(t, 3, 2, 15.)
    par = lerp(-46, 40, ease_io(u))
    f, geom, dep = C.view(n, z, lerp(.44, .55, ease_io(u)), .58, ox, oy, par=par, dolly=.10 * u, warp=_f3_warp, t=t)
    # cloud pass: window light dims to ~70 % around 42.2 s and returns; its shadow band slides left -> right
    cl = math.exp(-((t - 42.25) / .75) ** 2)
    P, _ = pv(n); s_, x0_, y0_ = geom
    WM = cv2.remap(_win_mask(), ((XS + x0_) / s_).astype(np.float32), ((YS + y0_) / s_).astype(np.float32), cv2.INTER_LINEAR)
    f *= (1 - .30 * cl * WM)[..., None]
    bx = lerp(-300, W + 300, clamp((t - 41.3) / 2.2))
    band = np.exp(-(((XS - bx) - (YS - 1300) * .55) / 260.) ** 2) * np.clip((YS - 1050) / 300., 0, 1)
    f *= (1 - .22 * band)[..., None]
    G.rack(f, dep, lerp(.85, .35, ease_io(clamp((t - 42.4) / 1.2))), .8)
    G.haze(f, t, cone('f3', (-100, 200), (300, 1900), (1100, 1100), 160), .09 * (1 - .45 * cl), (.85, .92, 1.))
    G.haze(f, t * 1.3, cone('f3b', (380, 120), (520, 1700), (1000, 1250), 120), .05 * (1 - .5 * cl), (.85, .92, 1.))
    MOTES.draw(f, t * .5, (ox, oy), .9)
    return f, 'somber'

# G1 44.20-46.10 data scene: the full timeline; marker 1980 -> 1984 on "change"
def s_g1(t):
    n = 'p_office_1984'; u = (t - 44.2) / 1.9
    z = lerp(1.25, 1.32, u); ox, oy = C.float_cam(t, 3, 2, 16.)
    f, geom, dep = C.view(n, z, .5, .5, ox, oy, par=lerp(-12, 12, u))
    G.blur_all(f, 14); f *= .36
    G.timeline(f, t, 44.20 - 5 / FPS, 1984, t_move=wd('change', 45) - .05, prev=1980, y=1060, x0=110, x1=970,
               lit=[1972, 1977, 1978, 1980] + ([1984] if t >= wd('change', 45) + .2 else []), big=True)
    for yr, tx, ty, s_ in [(1972, 'KORBUT FLIP', 0, 0), (1977, '+ TWIST', 0, 1), (1978, 'CHAMPION', 0, 2), (1980, 'INJURY', 0, 0)]:
        xx = lerp(110, 970, G.YEARS.index(yr) / 5)
        G.label(f, t, tx, xx, 950 - 52 * s_, 44.20 - 3 / FPS + .08 * G.YEARS.index(yr), None, size=36, col=G.STEEL, anchor='c')
    G.label(f, t, 'RULE CHANGE', lerp(110, 970, .8), 950 - 104, wd('change', 45) + .1, None, size=40, col=G.RED, anchor='c')
    return cam_shake(f, t, [], G.pull_in(t, 44.2, 1.05, 8)), 'rules'

# G2 46.10-48.70 office 1984: calendar tears to 31 DEC 1984; year counter
def s_g2(t):
    n = 'p_office_1984'; u = (t - 46.1) / 2.6
    z = lerp(1.06, 1.14, ease_io(u)); ox, oy = C.float_cam(t, 3, 2, 17.)
    f, geom, dep = C.view(n, z, .66, .62, ox, oy, par=lerp(18, -16, ease_io(u)), dolly=.05)
    G.rack(f, dep, .3, .5)
    pages = [('DECEMBER 1984', d) for d in range(26, 32)]
    t31 = wd('thirty-first', 46.4)
    G.calendar(f, t, 760 + ox * .4, 1060 + oy * .4, pages, [46.30, 46.40, 46.49, 46.57, t31 - .04], 1.0, t_in=46.12)
    return cam_shake(f, t, [(t31, 4)], G.pull_in(t, 46.1, 1.05, 8)), 'rules'

# G3 48.70-53.50 FIG table of named elements: strike KORBUT, MUKHINA; DELETED stamp; date stamp in the gap
PAGE84 = None
def s_g3(t):
    global PAGE84
    n = 'p_book_open'; u = (t - 48.7) / 4.8
    z = lerp(1.04, 1.12, ease_io(u)); ox, oy = C.float_cam(t, 3, 2, 18.)
    f, geom, dep = C.view(n, z, .5, .55, ox, oy, par=lerp(-12, 12, u), dolly=.04)
    if PAGE84 is None: PAGE84 = G.page_card('bars84', 820)
    img, anch, s = PAGE84
    px, py = 545, 1230
    G.card_slide(f, t, img, px, py, 48.74, None, rot=(-7., -2.), blur=7., dur=10)
    th = math.radians(-2.); c_, s_ = math.cos(th), math.sin(th)
    def pp(x, y):
        dx, dy = x - img.shape[1] / 2, y - img.shape[0] / 2
        return px + dx * c_ - dy * s_, py + dx * s_ + dy * c_
    for nm, tw_ in (('KORBUT', wd("korbut's", 49.5)), ('MUKHINA', wd("mukhina's", 50.5))):
        x0, y0, x1, y1 = anch[nm]; a, b = pp(x0, y0 + 4), pp(x1 + 30, y1 - 2)
        G.strike(f, t, a[0], a[1], b[0], b[1], tw_ + .05, dur=4, thick=12)
    G.stamp(f, t, 'DELETED', 600, 1130, wd('deleted', 51.5), rot=-7., size=150)
    G.stamp(f, t, '31.12.1984', 650, 1330, T_STAMP2, rot=-4., size=92)
    zc = movehold_z(t)
    return cam_shake(f, t, [(wd('deleted', 51.5), 8), (T_STAMP2, 5)], zc, 540, 1250), 'rules'
def movehold_z(t):
    k1, k2 = wd("korbut's", 49.5), wd("mukhina's", 50.5)
    return G.movehold(t, [(48.7, 1.0, None), (k1 - .1, 1.0, None), (k1 + .2, 1.06, None), (k2 - .1, 1.06, None), (k2 + .2, 1.10, None),
                          (51.8, 1.10, None), (52.1, 1.04, None)])

# H1 53.50-56.95 2017: floor code card, year counter, dive-roll diagram crossed out
PAGE17 = None
def s_h1(t):
    global PAGE17
    n = 'p_floor_modern'; u = (t - 53.5) / 3.45
    z = lerp(1.08, 1.16, ease_io(u)); ox, oy = C.float_cam(t, 4, 3, 19.)
    par = lerp(22, -18, ease_io(u))
    f, geom, dep = C.view(n, z, .55, .55, ox, oy, par=par, dolly=.05)
    G.haze(f, t, cone('h1', (W * .6, 300), (200, 1500), (1080, 1500), 130), .07, (.85, .92, 1.))
    if PAGE17 is None: PAGE17 = G.page_card('floor17', 780)
    img, anch, s = PAGE17
    px, py = 540, 1180
    k = G.card_slide(f, t, img, px, py, 53.6, 55.55, rot=(-8., -3.), blur=6., dur=10)
    th = math.radians(-3.); c_, s_ = math.cos(th), math.sin(th)
    def pp(x, y):
        dx, dy = x - img.shape[1] / 2, y - img.shape[0] / 2
        return px + dx * c_ - dy * s_, py + dx * s_ + dy * c_
    if t < 55.85:
        x0, y0, x1, y1 = anch['THOMAS']; a, b = pp(x0, y0 + 4), pp(x1 + 30, y1 - 2)
        G.circle(f, t, (a[0] + b[0]) / 2 + 60, (a[1] + b[1]) / 2 + 20, 330, 90, 54.3, dur=6, thick=8)
    # dive-roll diagram (after the card drops away)
    gx, gy = 200, 1500
    arc = G.path_pts('arc', (gx, gy - 300), (700, gy - 60), h=420)
    G.ink(f, t, arc, wd('end', 55.5) - .1, 10, thick=7, dash=(22, 14))
    roll = np.array([(700 + 110 * math.cos(a_), gy - 10 + 55 * math.sin(a_)) for a_ in np.linspace(-1.6, 4.4, 40)], np.float32)
    G.ink(f, t, np.vstack([arc[-1:], roll]), wd('dive', 56), 8, thick=7, dash=(18, 12), head=24)
    tr = wd('roll', 56.4)
    if t >= tr:
        G.ink(f, t, [(560, gy - 150), (860, gy + 110)], tr, 3, thick=16)
        G.ink(f, t, [(860, gy - 150), (560, gy + 110)], tr + 2 / FPS, 3, thick=16)
    return cam_shake(f, t, [(tr, 5)], G.pull_in(t, 53.5, 1.05, 8)), 'modern'

# H2 56.95-end: WOMEN / MEN cards thrown, BANNED stamp after the last word; loop blend to frame 0
CARDS = {}
def s_h2(t):
    n = 'p_floor_modern'; u = (t - 56.95) / 2.6
    z = lerp(1.30, 1.22, ease_out(u)); ox, oy = C.float_cam(t, 4, 3, 20.)
    f, geom, dep = C.view(n, z, .40, .62, ox, oy, par=lerp(-20, 16, u), dolly=.05)
    G.rack(f, dep, .9, .6)
    if not CARDS:
        CARDS['w'] = G.make_card(D + 'raw_sr/c_women.png', 440, 16)
        CARDS['m'] = G.make_card(D + 'raw_sr/c_men.png', 440, 16)
    G.card_throw(f, t, CARDS['w'], 330, 1180, wd('women', 57.5), 26., -7., (-1.0, .3))
    G.card_throw(f, t, CARDS['m'], 760, 1260, wd('men', 58.3), -24., 6., (1.0, .35))
    G.label(f, t, 'WOMEN', 330, 1620, wd('women', 57.5) + .05, None, size=54, col=G.WHITE, anchor='c')
    G.label(f, t, 'MEN', 760, 1700, wd('men', 58.3) + .05, None, size=54, col=G.WHITE, anchor='c')
    G.stamp(f, t, 'BANNED', 545, 1440, T_STAMP3, rot=-8., size=200)
    return cam_shake(f, t, [(T_STAMP3, 10)], G.pull_in(t, 56.95, 1.05, 8)), 'modern'

# hero stamp times (in sentence gaps)
T_STAMP1 = 5.36            # gap 5.31-5.73 after "book"
T_STAMP2 = 53.20           # gap 53.15-53.57 after "rules"
T_STAMP3 = 59.08           # after "men" (VO ends 59.04)

SHOTS = [(0.00, s_co, 'CO'), (1.00, s_a1, 'A1'), (2.90, s_a2, 'A2'), (5.65, s_b1, 'B1'), (8.25, s_b2, 'B2'),
         (10.05, s_b3, 'B3'), (12.00, s_b4, 'B4'), (12.80, s_b5, 'B5'), (15.85, s_c1, 'C1'), (18.55, s_c2, 'C2'),
         (21.80, s_d1, 'D1'), (24.90, s_d2, 'D2'), (26.50, s_e1, 'E1'), (28.90, s_e2, 'E2'), (31.05, s_e3, 'E3'),
         (36.75, s_f1, 'F1'), (38.25, s_f2, 'F2'), (40.75, s_f3, 'F3'), (44.20, s_g1, 'G1'), (46.10, s_g2, 'G2'),
         (48.70, s_g3, 'G3'), (53.50, s_h1, 'H1'), (56.95, s_h2, 'H2')]

# ---------------------------------------------------------------- headline beats (land ON the word)
def build_hl():
    HL.clear()
    cut = lambda i: SHOTS[i][0] - 4 / FPS      # blur-fade (4 f) complete on the cut
    hl('THE MOVES THAT GOT', 0.0, cut(1), 0); hl('BANNED', 0.0, cut(1), 1)
    hl('THESE MOVES WERE SO', 1.06, cut(2), 0); hl('DANGEROUS', wd('dangerous'), cut(2), 1)
    hl('WIPED OUT OF', wd('wiped'), cut(3), 0); hl('THE RULE BOOK', wd('rule'), cut(3), 1)
    hl('1972', wd('nineteen', 5.5), cut(4), 1); hl('MUNICH OLYMPICS', wd('munich'), cut(4), 0)
    hl('17-YEAR-OLD', wd('seventeen-year-old'), cut(5), 0); hl('OLGA KORBUT', wd('olga'), cut(5), 1)
    hl('CLIMBS ON TOP OF THE', wd('climbs'), cut(6), 0); hl('HIGH BAR', wd('high', 10.8), cut(6), 1)
    hl('SHE', wd('she', 11.9), cut(7), 0); hl('STANDS UP', wd('stands'), cut(7), 1)
    hl('THROWS A', wd('throws'), wd('catches', 13.5) - .1, 0); hl('BACKFLIP', wd('backflip'), wd('catches', 13.5) - .1, 1)
    hl('AND CATCHES THE', wd('catches', 13.5), cut(8), 0); hl('SAME BAR', wd('same', 14.5), cut(8), 1)
    hl('1977', wd('nineteen', 15.9), cut(9), 1); hl('ELENA MUKHINA', wd('elena'), cut(9), 0)
    hl('MADE IT EVEN', wd('made', 18.5), wd('added', 20) - .1, 0); hl('HARDER', wd('harder'), wd('added', 20) - .1, 1)
    hl('ADDED A', wd('added', 20), cut(10), 0); hl('FULL TWIST', wd('full', 20.3), cut(10), 1)
    hl('WORLD', wd('world', 22.5), cut(11), 0); hl('CHAMPION', wd('champion', 22.8), cut(11), 1)
    hl('AND SHE KEPT', wd('and', 25), cut(12), 0); hl('PUSHING', wd('pushing', 25.5), cut(12), 1)
    hl('JULY 3', wd('third', 27), cut(13), 0); hl('1980', wd('nineteen', 27.5), cut(13), 1)
    hl('TWO WEEKS BEFORE THE', wd('two', 28.9), TZ - .05, 0); hl('MOSCOW OLYMPICS', wd('moscow', 29.5), TZ - .05, 1)
    hl('SHE TRAINED A', wd('trained', 31.2), wd('one', 32.4) - .1, 0); hl('FLOOR MOVE', wd('floor', 31.5), wd('one', 32.4) - .1, 1)
    hl('1½ FLIPS', wd('flips', 33), wd('then', 34.8) - .1, 0); hl('1½ TWISTS', wd('twists', 34), wd('then', 34.8) - .1, 1)
    hl('THEN A', wd('then', 34.8), cut(15), 0); hl('DIVE ROLL', wd('dive', 35), cut(15), 1)
    hl('SHE CAME UP', wd('came', 36.8), TDIP, 0); hl('SHORT', wd('short', 37), TDIP, 1)
    hl('SHE BROKE HER NECK', wd('broke', 39), cut(17), 0)
    hl('SHE WAS', wd('was', 40.8), wd('never', 42) - .1, 0); hl('20', wd('twenty', 41), wd('never', 42) - .1, 1)
    hl('SHE NEVER', wd('never', 42), cut(18), 0); hl('WALKED AGAIN', wd('walked', 42.5), cut(18), 1)
    hl('THE SPORT STARTED TO', wd('sport', 44), cut(19), 0); hl('CHANGE', wd('change', 45), cut(19), 1)
    hl('DECEMBER 31', wd('thirty-first', 46.4), cut(20), 0); hl('1984', wd('nineteen', 47.4), cut(20), 1)
    hl('BOTH BAR FLIPS', wd('both', 48.6), cut(21), 0); hl('DELETED', wd('deleted', 51.5), cut(21), 1)
    hl('SINCE', wd('since', 53.6), wd('moves', 55) - .1, 0); hl('2017', wd('twenty', 53.7), wd('moves', 55) - .1, 1)
    hl('MOVES THAT END IN A', wd('moves', 55), cut(22), 0); hl('DIVE ROLL', wd('dive', 56), cut(22), 1)
    hl('ARE OUT FOR', wd('out', 57), None, 0); hl('WOMEN AND MEN', wd('women', 57.5), None, 1)
HL_END = 59.10 - 1.5 / FPS          # every headline fully gone before the loop blend (59.133)
def fix_hl(slide=3, fade=4, gap=1):
    """old line on a row must have finished its blur-fade before the new one starts its slide-up."""
    rows = {}
    for i, L in enumerate(HL): rows.setdefault(L[3], []).append(i)
    for r, idx in rows.items():
        idx.sort(key=lambda i: HL[i][1])
        for a, b in zip(idx, idx[1:]):
            ta, tb = HL[a], HL[b]
            lim = tb[1] - (slide + fade + gap) / FPS
            old = ta[2]
            if old is None or old > lim:
                for j, L in enumerate(HL):          # partner line leaving with it leaves together
                    if L[2] is not None and old is not None and abs(L[2] - old) < 1e-6 and L[1] < lim: HL[j] = (L[0], L[1], lim, L[3])
                HL[a] = (ta[0], ta[1], lim, ta[3])
    for j, L in enumerate(HL):
        if L[2] is None or L[2] + fade / FPS > HL_END: HL[j] = (L[0], L[1], HL_END - fade / FPS, L[3])
build_hl(); fix_hl()

# ---------------------------------------------------------------- frame assembly
def shot_at(t):
    i = 0
    for k, (t0, fn, nm) in enumerate(SHOTS):
        if t >= t0 - 1e-6: i = k
    return i
def render_core(t):
    i = shot_at(t); t0, fn, nm = SHOTS[i]
    f, gr = fn(t)
    if isinstance(gr, tuple): G.grade(f, gr[0], gr[1], gr[2])
    else: G.grade(f, gr)
    # speed hand-off on hard cuts: first 2 frames after a cut get a short radial blur
    k = fr(t, t0)
    if 0 <= k < 2 and i > 0 and nm not in ('E3', 'F2'):
        G.snap_blur(f, 1.04 - .02 * k, 1.0, W / 2, H / 2, 5)
    G.finish(f, t, grain=.028, streak=1., vig=1.)
    G.top_shade(f, .55 if nm not in ('F2',) else .3)
    G.headline(f, t, [L for L in HL])
    return np.clip(f, 0, 1)
_F0 = None
def render(fi):
    global _F0
    t = fi / FPS
    f = render_core(t)
    if t >= T_END - LOOP:
        if _F0 is None: _F0 = render_core(0.)
        u = (t - (T_END - LOOP)) / LOOP
        A = f.copy(); G.zoom_frame(A, 1. + .35 * ease_in(u), W / 2, H * .45)
        f = A * (1 - smooth(u)) + _F0 * smooth(u)
        f = np.clip(f + .30 * math.sin(math.pi * u) ** 2, 0, 1)
    return f

def to8(f): return (np.clip(f, 0, 1) * 255 + .5).astype(np.uint8)
