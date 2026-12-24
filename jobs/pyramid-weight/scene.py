"""Who really holds up a human pyramid?  v2: idea-first edit, a new world on every line.
Macro hand -> X-ray scan -> police lineup -> iron plates on a gym floor -> telestrator on the real photo ->
Galton board -> dial scale -> thermal camera -> barbells -> transit map -> real castell footage -> rings on the
real crowd -> back to the photo, hand wipe, colour isolation on the middle person (loops to the hand).
Every font lives inside its world (HUD mono, lineup board, cast iron, marker, engraved wood, dial print,
thermal readout, station sign, altimeter, handwriting)."""
import os, math
import numpy as np, cv2
from acro.anim import K
from acro.film import Film, Layer, Camera, load_image
from acro.prep import asset
from acro.voice import Timing
from acro.render import Glow
from acro.text import Glyphs, letter_reveal, hex2rgb

FW, FH = 1080, 1920
LOADS = [[0], [30, 30], [45, 90, 45], [52.5, 120, 120, 52.5], [56.25, 142.5, 187.5, 142.5, 56.25]]  # top -> bottom
# head centres in pyramid.png (768 x 1376 original pixels), rows top -> bottom
HEADS = [[(388, 375)], [(328, 515), (445, 515)], [(252, 660), (388, 660), (522, 660)],
         [(182, 800), (318, 800), (458, 800), (593, 800)], [(118, 945), (255, 945), (390, 945), (527, 945), (660, 945)]]


def rgb(c): return np.array(hex2rgb(c), np.float32)


class Rig:
    """A full-frame still with a moving virtual camera. Keys: (t, s, cx, cy[, ease]) = the point (cx, cy) of
    the unzoomed frame sits at screen centre at zoom s. Overlays use rig.x(px)/rig.y(py)/rig.s(k) to stick."""
    def __init__(self, keys):
        e = lambda k: k[4] if len(k) > 4 else 'cubic_inout'
        self.S = K(*[(k[0], k[1], e(k)) for k in keys]); self.CX = K(*[(k[0], k[2], e(k)) for k in keys])
        self.CY = K(*[(k[0], k[3], e(k)) for k in keys])
    def x(self, px): return lambda t: 540 + (px - self.CX(t)) * self.S(t)
    def y(self, py): return lambda t: 960 + (py - self.CY(t)) * self.S(t)
    def s(self, k=1.0): return lambda t: self.S(t) * k


def still(name, img, start, end, rig, **kw):
    return Layer(name, img, start=start, end=end, x=rig.x(540), y=rig.y(960), scale=rig.s(), ppu=img.shape[1] / FW,
                 screen=True, mblur=True, dof=False, **kw)


def cover_xy(img_w, img_h):
    """original-pixel -> unzoomed frame coords for a cover-fitted plate"""
    s = FW / img_w; oy = (img_h * s - FH) / 2
    return lambda x, y: (x * s, y * s - oy)


def word(name, s, fname, size, color, start, end, x, y, weight=None, tracking=0.0, stagger=0.03, rise=10, blur=4,
         scale=1.0, **kw):
    g = Glyphs(s, fname, size, color, tracking=tracking, weight=weight)
    rv = letter_reveal(len(s), start, stagger=stagger, rise=rise, blur=blur)
    done = start + stagger * len(s) + 0.4; cache = {}
    def content(t):
        k = 'done' if t >= done else round(t * 60)
        if k not in cache:
            if len(cache) > 4: cache.clear()
            cache[k] = g.render(rv(t))
        return cache[k], k
    return Layer(name, content, start=start, end=end, x=x, y=y, scale=scale, ppu=g.ss, role='text', screen=True,
                 mblur=False, **kw)


def canvas_layer(name, draw, start, end, rig=None, w=FW, h=FH, fps=30, additive=False, **kw):
    """procedural overlay drawn in unzoomed frame coords (w x h), follows the rig"""
    cache = {}
    def content(t):
        k = round(t * fps)
        if k not in cache:
            if len(cache) > 3: cache.clear()
            im = np.zeros((h, w, 4), np.float32); draw(im, k / fps); cache[k] = im
        return cache[k], k
    if rig is None:
        return Layer(name, content, start=start, end=end, x=w / 2, y=h / 2, screen=True, mblur=False, additive=additive, **kw)
    return Layer(name, content, start=start, end=end, x=rig.x(w / 2), y=rig.y(h / 2), scale=rig.s(), screen=True,
                 mblur=False, additive=additive, **kw)


def stroke(im, pts, u, color, th):
    """draw the first u (0..1) of a polyline"""
    pts = np.asarray(pts, np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); L = seg.sum() * max(0.0, min(1.0, u))
    c = (*color, 1.0); acc = 0.0
    for a, b, l in zip(pts[:-1], pts[1:], seg):
        if acc >= L: break
        f = min(1.0, (L - acc) / max(l, 1e-6)); e = a + (b - a) * f
        cv2.line(im, tuple(int(v) for v in a), tuple(int(v) for v in e), c, th, cv2.LINE_AA); acc += l


def circle_pts(cx, cy, rx, ry, a0=-100, turns=1.08, n=60, wob=0.04, seed=0):
    r = np.random.default_rng(seed); a = np.radians(np.linspace(a0, a0 + 360 * turns, n))
    k = 1 + wob * np.sin(a * 2 + r.uniform(0, 6))
    return np.stack([cx + rx * k * np.cos(a), cy + ry * k * np.sin(a)], 1)


def build(root, cfg=None):
    A = lambda f: asset(root, f)
    F = (cfg or {}).get('features', {})
    T = Timing(root)
    D = round(T.duration + 0.5, 2)
    def at(w, default, nth=1, after=0.0, lead=0.0):
        try: return T.word(w, nth, after).start - lead
        except KeyError: return default
    ln = lambda i: T.line(i).start
    L, cues = [], []
    hit = lambda t, k='impact', s=0.7: cues.append((t, k, {'strength': s}))
    swish = lambda t, s=0.6, d=0.35: cues.append((t, 'whoosh', {'dur': d, 'strength': s}))

    pyr = load_image(A('pyramid.png'))
    P = cover_xy(768, 1376)
    heads = [[P(*h) for h in row] for row in HEADS]
    mid = heads[4][2]; top = heads[0][0]; edge = heads[4][0]
    hand_mid = (mid[0] + 40, mid[1] + 250)  # the centre person's right hand on the mat

    # ---- beat times (all keyed to the narration) ----
    tPull = at('pyramid', 0.7, lead=0.2)
    tX = at('carrying', 1.4, lead=0.12)
    tL = at('not', 3.6, lead=0.18)
    tF = ln(1) - 0.05
    tT = at('every', ln(1) + 2.6, lead=0.15)
    tG = ln(2) - 0.05
    tS = ln(3) - 0.05
    tH = ln(4) - 0.05
    tB = at('over', ln(4) + 3.2, lead=0.12)
    tM = at('because', ln(4) + 4.6, lead=0.12)
    tC = ln(5) - 0.05
    tR = at('base', ln(5) + 4.0, lead=0.3)
    tE = ln(6) - 0.05
    tW = at('watch', tE + 1.6, nth=2, lead=0.35)

    # ================= 1. macro hand, sweat drop, crash pull-back =================
    mh = load_image(A('macro_hand.png'))
    rig = Rig([(0, 1.0, 540, 980), (tPull, 1.08, 540, 1000, 'linear')])
    L.append(still('macro', mh, 0, tPull + 0.12, rig, opacity=K((tPull - 0.05, 1.0), (tPull + 0.12, 0.0))))
    def drop(im, t):
        u = max(0.0, t - 0.25)
        y = 905 + 0.5 * 2200 * u * u
        if y < FH: cv2.ellipse(im, (668, int(y)), (9, 13 + int(min(8, u * 30))), 0, 0, 360, (0.95, 0.97, 1.0, 0.85), -1, cv2.LINE_AA)
    L.append(canvas_layer('drop', drop, 0.25, tPull, additive=True))
    cues.append((0.3, 'whoosh_soft', {'dur': 0.4, 'strength': 0.3}))
    # pull back from the centre person's hand to the whole pyramid
    rigP = Rig([(tPull - 0.01, 4.2, hand_mid[0], hand_mid[1]), (tPull + 0.6, 1.0, 540, 960, 'expo_out'),
                (tX, 1.03, 540, 950, 'linear')])
    L.append(still('pyr1', pyr, tPull - 0.01, tX + 0.45, rigP))
    swish(tPull, 0.8, 0.5); hit(tPull + 0.5, 'impact', 0.6)

    # ================= 2. X-ray scan =================
    xr = load_image(A('xray_pyr.png'))
    X = cover_xy(768, 1376)
    spine = X(382, 1110)
    rigX = Rig([(tX, 1.0, 540, 960), (tL, 1.12, 540, 1040, 'linear')])
    scan = lambda t: (t - tX) / 0.45
    def xray_content(t):
        im = xr.copy(); u = max(0.0, min(1.0, scan(t)))
        cut = int(u * im.shape[0])
        if u < 1: im[cut:] = 0
        return im, ('x', round(min(u, 1.0) * 60))
    L.append(Layer('xray', xray_content, start=tX, end=tL + 0.1, x=rigX.x(540), y=rigX.y(960), scale=rigX.s(),
                   ppu=xr.shape[1] / FW, screen=True, mblur=False))
    def scanline(im, t):
        u = scan(t)
        if 0 <= u <= 1:
            y = int(u * FH); cv2.rectangle(im, (0, y - 3), (FW, y + 3), (0.55, 0.85, 1.0, 1.0), -1)
            im[:] = cv2.GaussianBlur(im, (0, 0), 6) * 2.2
    L.append(canvas_layer('scanline', scanline, tX, tX + 0.5, additive=True))
    cues.append((tX, 'riser', {'dur': 0.5, 'strength': 0.4}))
    tThree = at('three', tX + 1.0, lead=0.05)
    L.append(Glow('spine', tThree, tL, x=rigX.x(spine[0]), y=rigX.y(spine[1]), radius=K((tThree, 40), (tThree + 0.4, 190, 'expo_out')),
                  intensity=K((tThree, 0.0), (tThree + 0.3, 0.8)), color='#9fe2ff', z=-60))
    hud = '#bfeaff'
    L.append(word('hud1', 'LOAD SCAN  /  15 SUBJECTS', 'MartianMono[wdth,wght].ttf', 30, hud, tX + 0.2, tL, 540, 250, weight=400, stagger=0.012))
    L.append(word('hud2', 'SUBJECT 13: 3 BODIES', 'MartianMono[wdth,wght].ttf', 46, '#ffffff', tThree, tL, 540, 1450, weight=700, stagger=0.02))
    cues += [(tX + 0.2, 'click', {'strength': 0.4}), (tThree, 'click', {'strength': 0.6})]

    # ================= 3. police lineup =================
    lw = load_image(A('lineup_wall.png'))
    LW = cover_xy(768, 1376)
    rigL = Rig([(tL, 1.08, 540, 940), (tF, 1.0, 540, 960, 'linear')])
    L.append(still('lineup', lw, tL, tF + 0.05, rigL))
    swish(tL, 0.7)
    # 15 mugshots cut from the photo, pinned on the height chart in 3 rows of 5 (top person first)
    order = [(r, i) for r in range(5) for i in range(len(HEADS[r]))]
    src = (pyr[..., :3] / np.maximum(pyr[..., 3:4], 1e-6)) if pyr.shape[2] == 4 else pyr
    sx = pyr.shape[1] / 768
    cols = [LW(x, 0)[0] for x in (180, 282, 385, 487, 590)]
    rows = [LW(0, y)[1] for y in (390, 600, 810)]
    shots = {}
    for n, (r, i) in enumerate(order):
        hx, hy = HEADS[r][i]
        x0, y0 = int((hx - 52) * sx), int((hy - 62) * sx); x1, y1 = int((hx + 52) * sx), int((hy + 70) * sx)
        crop = pyr[y0:y1, x0:x1].copy()
        crop = cv2.resize(crop, (124, 158), interpolation=cv2.INTER_AREA)
        g = crop[..., :3].mean(2, keepdims=True); crop[..., :3] = crop[..., :3] * 0.35 + g * 0.65  # mugshot flash look
        b = np.ones((172, 138, 4), np.float32); b[7:165, 7:131] = crop
        tn = tL + 0.12 + n * 0.035
        cx, cy = cols[n % 5], rows[n // 5]
        lay = Layer(f'mug{n}', b, start=tn, end=tF + 0.05, x=rigL.x(cx), y=K((tn, -120), (tn + 0.22, 0, 'back_out')),
                    scale=rigL.s(), ppu=1.0, screen=True, mblur=True, opacity=K((tn, 0.0), (tn + 0.08, 1.0)))
        base_y = rigL.y(cy)
        dy = lay.p['y']; lay.p['y'] = (lambda dy, base_y: (lambda t: base_y(t) + dy(t)))(dy, base_y)
        L.append(lay); shots[(r, i)] = (cx, cy)
        L.append(word(f'mugn{n}', f'{n + 1:02d}', 'LeagueGothic[wdth].ttf', 34, '#1d1d1d', tn + 0.1, tF + 0.05, 0, 0))
        L[-1].p['x'] = rigL.x(cx); L[-1].p['y'] = rigL.y(cy + 104)
        if n % 3 == 0: cues.append((tn + 0.2, 'shutter', {'strength': 0.35}))
    tThink = at('think', tL + 1.0, lead=0.05)
    fx, fy = shots[(0, 0)]
    def marker(im, t):
        u = (t - tThink) / 0.45
        stroke(im, circle_pts(fx, fy, 92, 112, seed=2), u, (0.86, 0.12, 0.1), 7)
        v = (t - tThink - 0.55) / 0.25
        stroke(im, [(fx - 70, fy - 80), (fx + 70, fy + 80)], v, (0.86, 0.12, 0.1), 8)
        stroke(im, [(fx + 70, fy - 80), (fx - 70, fy + 80)], v - 0.9, (0.86, 0.12, 0.1), 8)
    L.append(canvas_layer('marker', marker, tThink, tF + 0.05, rig=rigL))
    cues += [(tThink, 'pen', {'strength': 0.6}), (tThink + 0.55, 'pen', {'strength': 0.6})]

    # ================= 4. iron plates on the gym floor =================
    fl = load_image(A('floor.png'))
    FLc = cover_xy(768, 1376)
    rigF = Rig([(tF, 1.15, 540, 760), (tT, 1.0, 540, 820, 'linear')])
    L.append(still('floor', fl, tF, tT + 0.05, rigF))
    swish(tF, 0.6)
    pt = load_image(A('plate_top.png'))
    ys, xs = np.where(pt[..., 3] > 0.5); pt = pt[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    D60 = 150  # plate diameter in frame px
    from acro.text import font
    from PIL import Image, ImageDraw
    pim = Image.fromarray((np.clip(pt[..., :3] / np.maximum(pt[..., 3:4], 1e-6), 0, 1) * 255).astype(np.uint8))
    pa = Image.fromarray((pt[..., 3] * 255).astype(np.uint8))
    pim = pim.resize((D60 * 2, D60 * 2), Image.LANCZOS); pa = pa.resize((D60 * 2, D60 * 2), Image.LANCZOS)
    dr = ImageDraw.Draw(pim); f = font('AlfaSlabOne-Regular.ttf', 54)
    # raised cast lettering: dark core, light top edge
    for (dx, dy), col in (((0, 3), (10, 10, 10)), ((0, -2), (120, 120, 116)), ((0, 0), (52, 52, 50))):
        dr.text((D60 + dx, int(D60 * 0.52) + dy), '60 KG', font=f, fill=col, anchor='mm')
    plate = np.dstack([np.asarray(pim).astype(np.float32) / 255, np.asarray(pa).astype(np.float32) / 255])
    plate[..., :3] *= plate[..., 3:4]
    tFif = at('fifteen', tF + 0.1, lead=0.05); tSix = at('sixty', tF + 1.2, lead=0.05)
    k = 0
    for r in range(5):
        for i in range(r + 1):
            cx = 540 + (i - r / 2) * 168; cy = 330 + r * 140
            tn = tFif + k * 0.055
            L.append(Layer(f'plate{k}', plate, start=tn, end=tT + 0.05, x=rigF.x(cx), y=rigF.y(cy),
                           scale=lambda t, tn=tn: rigF.S(t) * (1.0 + 1.4 * max(0.0, 1 - (t - tn) / 0.16) ** 2),
                           ppu=2.0, screen=True, mblur=True, opacity=K((tn, 0.0), (tn + 0.05, 1.0)), shadow=(10, 12, 0.55)))
            if k % 2 == 0: hit(tn + 0.15, 'metal', 0.55)
            k += 1
    L.append(word('fl1', '15 people', 'AlfaSlabOne-Regular.ttf', 78, '#f4efe6', tFif + 0.2, tT, 540, 1180, stagger=0.03))
    L.append(word('fl2', '× 60 kg', 'AlfaSlabOne-Regular.ttf', 110, '#ffd04d', tSix, tT, 540, 1300, stagger=0.04))

    # ================= 5. telestrator on the real photo: half on each person below =================
    rigT = Rig([(tT, 1.0, 540, 960), (tT + 0.55, 2.3, top[0], top[1] + 120, 'expo_inout'), (tG, 2.4, top[0], top[1] + 140, 'linear')])
    L.append(still('pyrT', pyr, tT, tG + 0.05, rigT))
    swish(tT + 0.1, 0.6, 0.4)
    cl, cr = heads[1][0], heads[1][1]
    yel = (1.0, 0.86, 0.15)
    tHalf = at('half', tT + 1.2, lead=0.1)
    def tele(im, t):
        u = (t - tT - 0.6) / 0.4
        stroke(im, circle_pts(top[0], top[1] + 40, 70, 95, seed=5), u, yel, 6)
        for j, (cx, cy) in enumerate((cl, cr)):
            v = (t - tHalf - j * 0.15) / 0.3
            sx0, sy0 = top[0] + (-25 if j == 0 else 25), top[1] + 150
            stroke(im, [(sx0, sy0), (cx, cy + 10)], v, yel, 6)
            if v >= 1:
                ang = math.atan2(cy + 10 - sy0, cx - sx0)
                for da in (2.6, -2.6):
                    cv2.line(im, (int(cx), int(cy + 10)), (int(cx + 26 * math.cos(ang + da)), int(cy + 10 + 26 * math.sin(ang + da))), (*yel, 1.0), 6, cv2.LINE_AA)
    L.append(canvas_layer('tele', tele, tT + 0.6, tG + 0.05, rig=rigT))
    tm = '#ffdc26'
    L.append(word('t60', '60', 'PermanentMarker-Regular.ttf', 60, tm, tT + 0.9, tG, 0, 0))
    L[-1].p['x'] = rigT.x(top[0] + 105); L[-1].p['y'] = rigT.y(top[1] - 40); L[-1].p['scale'] = lambda t: rigT.S(t) / 2.3
    for j, (cx, cy) in enumerate((cl, cr)):
        L.append(word(f't30{j}', '30', 'PermanentMarker-Regular.ttf', 60, tm, tHalf + 0.3 + j * 0.15, tG, 0, 0))
        L[-1].p['x'] = rigT.x(cx + (-75 if j == 0 else 75)); L[-1].p['y'] = rigT.y(cy - 95); L[-1].p['scale'] = lambda t: rigT.S(t) / 2.3
    cues += [(tT + 0.6, 'pen', {'strength': 0.5}), (tHalf, 'pen', {'strength': 0.5}), (tHalf + 0.15, 'pen', {'strength': 0.4})]

    # ================= 6. Galton board: the load splits and piles up =================
    gb = load_image(A('galton.png'))
    G = cover_xy(768, 1376)
    rigG = Rig([(tG, 1.25, 540, 700), (tS - 0.6, 1.08, 540, 980, 'cubic_inout')])
    L.append(still('galton', gb, tG, tS + 0.05, rigG))
    swish(tG, 0.6)
    fun = G(380, 335); dx = G(418, 0)[0] - G(380, 0)[0]; dy = G(0, 32)[1] - G(0, 0)[1]
    floor_y = G(0, 1175)[1]; binx = [G(x, 0)[0] for x in (185, 282, 380, 478, 572)]
    rng = np.random.default_rng(11)
    weights = np.array(LOADS[4]); counts = np.round(weights / weights.sum() * 70).astype(int)
    rmap = {0: [0, 1], 1: [2, 3, 4], 2: [5], 3: [6, 7, 8], 4: [9, 10]}
    balls = []
    for b, c in enumerate(counts):
        for _ in range(c):
            R = int(rng.choice(rmap[b])); steps = np.array([1] * R + [0] * (10 - R)); rng.shuffle(steps)
            balls.append((b, steps))
    rng.shuffle(balls)
    tSp = at('splits', tG + 1.0, lead=0.1)
    fill = [0] * 5; slot = []
    for b, _ in balls: slot.append(fill[b]); fill[b] += 1
    BR = 11
    def galton(im, t):
        for n, ((b, steps), sl) in enumerate(zip(balls, slot)):
            t0 = tG + 0.25 + n * 0.042; u = t - t0
            if u < 0: continue
            row = u / 0.065
            if row < 10:
                ri = int(row); fr = row - ri
                x = fun[0] + dx * (2 * steps[:ri].sum() - ri) / 2.0
                x2 = fun[0] + dx * (2 * steps[:ri + 1].sum() - ri - 1) / 2.0
                x = x + (x2 - x) * fr; y = fun[1] + 50 + dy * row - 10 * math.sin(math.pi * fr)
            else:
                xe = fun[0] + dx * (2 * steps.sum() - 10) / 2.0
                fall = (row - 10) * 0.065
                ly = floor_y - BR - (sl // 4) * (BR * 1.9); lx = binx[b] + ((sl % 4) - 1.5) * BR * 2.05
                y0 = fun[1] + 50 + dy * 10
                y = min(ly, y0 + 0.5 * 5200 * fall * fall); x = xe + (lx - xe) * min(1.0, fall / 0.18)
            cv2.circle(im, (int(x), int(y)), BR, (0.80, 0.80, 0.84, 1.0), -1, cv2.LINE_AA)
            cv2.circle(im, (int(x - 3), int(y - 4)), 3, (1, 1, 1, 1.0), -1, cv2.LINE_AA)
    L.append(canvas_layer('balls', galton, tG + 0.2, tS + 0.05, rig=rigG))
    cues += [(tG + 0.3 + k * 0.21, 'click', {'strength': 0.25}) for k in range(12)]
    # engraved numbers on the bins, the bottom row's loads
    tAdd = at('adds', tG + 1.8, lead=0.1)
    for b, kg in enumerate(LOADS[4]):
        L.append(word(f'bin{b}', f'{round(kg)}', 'Prata-Regular.ttf', 44, '#f1d7a8', tAdd + 0.08 * b, tS, 0, 0))
        L[-1].p['x'] = rigG.x(binx[b]); L[-1].p['y'] = rigG.y(G(0, 790)[1]); L[-1].p['scale'] = rigG.s()
    L.append(word('gsp', 'the load splits', 'Prata-Regular.ttf', 64, '#f6ead2', tSp, tAdd, 540, 1460))
    L.append(word('gad', 'and adds up', 'Prata-Regular.ttf', 64, '#f6ead2', tAdd, tS, 540, 1460))

    # ================= 7. dial scale: the edge person =================
    sd = load_image(A('scale_dial.png'))
    S_ = cover_xy(768, 1376); dc = S_(385, 590); R = 270 * FW / 768
    rigS = Rig([(tS, 1.0, 540, 900), (tH, 1.12, dc[0], dc[1] + 40, 'linear')])
    L.append(still('scale', sd, tS, tH + 0.05, rigS))
    swish(tS, 0.7, 0.3)
    from PIL import Image as _I
    nums = np.zeros((FH, FW, 4), np.float32)
    ni = _I.new('RGBA', (FW, FH), (0, 0, 0, 0)); nd = ImageDraw.Draw(ni); nf = font('BodoniModa[opsz,wght].ttf', 34, 600)
    for v in range(0, 201, 20):
        a = math.radians(-90 + v / 200 * 330); rr = R * 0.70
        nd.text((dc[0] + rr * math.cos(a), dc[1] + rr * math.sin(a)), str(v), font=nf, fill=(28, 26, 24, 235), anchor='mm')
    nums = np.asarray(ni).astype(np.float32) / 255; nums[..., :3] *= nums[..., 3:4]
    L.append(Layer('dialnums', nums, start=tS, end=tH + 0.05, x=rigS.x(540), y=rigS.y(960), scale=rigS.s(), screen=True, mblur=False))
    t56 = at('fifty-six', tS + 2.2, lead=0.15)
    def needle(im, t):
        u = 0.0 if t < t56 else min(1.0, (t - t56) / 0.7)
        e = 1 - math.exp(-6 * u) * math.cos(9 * u) if u > 0 else 0.0
        v = 56.25 * e
        a = math.radians(-90 + v / 200 * 330)
        tip = (dc[0] + R * 0.86 * math.cos(a), dc[1] + R * 0.86 * math.sin(a)); tail = (dc[0] - 40 * math.cos(a), dc[1] - 40 * math.sin(a))
        cv2.line(im, (int(tail[0]) + 4, int(tail[1]) + 6), (int(tip[0]) + 4, int(tip[1]) + 6), (0, 0, 0, 0.25), 7, cv2.LINE_AA)
        cv2.line(im, (int(tail[0]), int(tail[1])), (int(tip[0]), int(tip[1])), (0.08, 0.08, 0.08, 1.0), 6, cv2.LINE_AA)
        cv2.circle(im, (int(dc[0]), int(dc[1])), 16, (0.15, 0.15, 0.15, 1.0), -1, cv2.LINE_AA)
    L.append(canvas_layer('needle', needle, tS, tH + 0.05, rig=rigS))
    L.append(word('s1', 'EDGE OF THE BOTTOM ROW', 'BodoniModa[opsz,wght].ttf', 44, '#f4efe6', at('edges', tS + 0.6, lead=0.1), tH, 540, 230, weight=600, tracking=0.08, stagger=0.015))
    L.append(word('s2', '56 kg', 'BodoniModa[opsz,wght].ttf', 120, '#f4efe6', t56 + 0.5, tH, 540, 1440, weight=500))
    cues += [(t56, 'tick', {'strength': 0.5}), (t56 + 0.35, 'tick', {'strength': 0.4}), (t56 + 0.6, 'click', {'strength': 0.5})]

    # ================= 8. thermal camera: the centre burns =================
    base = pyr[..., :3] / np.maximum(pyr[..., 3:4], 1e-6) if pyr.shape[2] == 4 else pyr[..., :3]
    lum = cv2.GaussianBlur(base.mean(2), (0, 0), 4 * sx)
    heat = 0.22 * lum
    hh, ww = heat.shape; yy, xx = np.mgrid[0:hh, 0:ww]
    for r, row in enumerate(HEADS):
        for i, (hx, hy) in enumerate(row):
            w = (LOADS[r][i] + 15) / 205.0
            bx, by = hx * sx, (hy + 70) * sx
            heat += 0.85 * w * np.exp(-(((xx - bx) / (70 * sx)) ** 2 + ((yy - by) / (95 * sx)) ** 2))
    heat = np.clip(heat, 0, 1)
    therm = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32) / 255
    therm = np.dstack([therm, np.ones(therm.shape[:2], np.float32)])
    rigH = Rig([(tH, 1.0, 540, 960), (tB, 1.35, mid[0], mid[1] + 60, 'cubic_inout')])
    t188 = at('hundred', tH + 1.6, lead=0.45)
    L.append(still('thermal', therm, tH, tB + 0.05, rigH))
    swish(tH, 0.6); cues.append((tH, 'flash', {'strength': 0.4}))
    def cross(im, t):
        c = (0.9, 1.0, 1.0, 1.0); x, y = int(mid[0]), int(mid[1] + 70)
        for d in ((-60, 0, -20, 0), (20, 0, 60, 0), (0, -60, 0, -20), (0, 20, 0, 60)):
            cv2.line(im, (x + d[0], y + d[1]), (x + d[2], y + d[3]), c, 3, cv2.LINE_AA)
        cv2.rectangle(im, (x - 95, y - 120), (x + 95, y + 150), c, 2, cv2.LINE_AA)
    L.append(canvas_layer('cross', cross, t188 - 0.3, tB + 0.05, rig=rigH))
    L.append(word('th0', 'MAX LOAD', 'JetBrainsMono[wght].ttf', 34, '#e8ffff', t188 - 0.2, tB, 540, 1320, weight=500, tracking=0.2, stagger=0.02))
    cache188 = {}
    def num188(t):
        u = 0.0 if t < t188 else min(1.0, (t - t188) / 1.1); v = int(round(187.5 * (1 - (1 - u) ** 3)))
        if v not in cache188: cache188[v] = Glyphs(f'{v}.0 KG', 'JetBrainsMono[wght].ttf', 110, '#ffffff', weight=700).render()
        return cache188[v], v
    L.append(Layer('n188', num188, start=t188, end=tB, x=540, y=1430, ppu=2, screen=True, mblur=False, role='text'))
    cues += [(t188 + 0.09 * k, 'click', {'strength': 0.3}) for k in range(11)] + [(t188 + 1.1, 'sub', {'strength': 0.7})]

    # ================= 9. barbells: 56 vs 188 =================
    bb = load_image(A('barbells.png'))
    B = cover_xy(768, 1376)
    rigB = Rig([(tB, 1.1, 540, 1000), (tM, 1.0, 540, 1000, 'linear')])
    L.append(still('barbells', bb, tB, tM + 0.05, rigB))
    swish(tB, 0.7, 0.3)
    ps = load_image(A('plate_side.png'))
    ys, xs = np.where(ps[..., 3] > 0.5); ps = ps[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ph = 300.0; pp = ps.shape[0] / ph
    top_c, low_c = B(430, 668), B(625, 905)
    low_dir = np.array([1.0, -130 / 768.0]); low_dir /= np.linalg.norm(low_dir)
    def load_bar(prefix, c, direction, n, t0, step):
        for j in range(n):
            tj = t0 + j * step; off = 18 + j * 34
            x = c[0] + direction[0] * off; y = c[1] + direction[1] * off
            L.append(Layer(f'{prefix}{j}', ps, start=tj, end=tM + 0.05, x=rigB.x(x), y=K((tj, y - 500), (tj + 0.14, y, 'cubic_in')),
                           scale=rigB.s(), ppu=pp, screen=True, mblur=True))
            L[-1].p['y'] = (lambda y0, tj: (lambda t: 960 + ((y0 - 500 * max(0.0, 1 - (t - tj) / 0.14) ** 2) - rigB.CY(t)) * rigB.S(t)))(y, tj)
            hit(tj + 0.14, 'metal', 0.6)
    load_bar('pa', top_c, (1.0, 0.0), 1, tB + 0.25, 0.2)
    load_bar('pb', low_c, low_dir, 4, tB + 0.55, 0.16)
    L.append(word('b1', '56', 'Antonio[wght].ttf', 120, '#f2f2ef', tB + 0.35, tM, 0, 0, weight=700))
    L[-1].p['x'] = rigB.x(top_c[0] - 260); L[-1].p['y'] = rigB.y(top_c[1] - 160)
    L.append(word('b2', '188', 'Antonio[wght].ttf', 170, '#ffc23d', tB + 1.0, tM, 0, 0, weight=700))
    L[-1].p['x'] = rigB.x(low_c[0] - 330); L[-1].p['y'] = rigB.y(low_c[1] - 230)
    L.append(word('b3', '3.3×', 'Antonio[wght].ttf', 90, '#ffc23d', tB + 1.3, tM, 0, 0, weight=600))
    L[-1].p['x'] = rigB.x(low_c[0] - 330); L[-1].p['y'] = rigB.y(low_c[1] - 90)

    # ================= 10. transit map: every line runs through the middle =================
    mw = load_image(A('metro_wall.png'))
    M = cover_xy(768, 1376)
    x0, y0 = M(205, 400); x1, y1 = M(565, 975)
    rigM = Rig([(tM, 1.25, (x0 + x1) / 2, (y0 + y1) / 2), (tC, 1.4, (x0 + x1) / 2, (y0 + y1) / 2 + 60, 'linear')])
    L.append(still('metro', mw, tM, tC + 0.05, rigM))
    swish(tM, 0.6, 0.3)
    st = {}
    for r in range(5):
        for i in range(r + 1):
            st[(r, i)] = (x0 + (x1 - x0) * (0.5 + (i - r / 2) * 0.19), y0 + 60 + r * (y1 - y0 - 120) / 4)
    rng = np.random.default_rng(4)
    palette = [(0.98, 0.75, 0.15), (0.2, 0.75, 0.95), (0.95, 0.45, 0.65), (0.45, 0.85, 0.45), (0.98, 0.98, 0.98)]
    paths = []
    for r0 in range(4):
        for i0 in range(r0 + 1):
            for _ in range(2):
                r, i = r0, i0; pts = [st[(r, i)]]
                while r < 4:
                    want = 1 if i + 0.5 * (4 - r) < 2.0 else (0 if i + 0.5 * (4 - r) > 2.0 else int(rng.integers(0, 2)))
                    if rng.random() < 0.25: want = 1 - want
                    i = min(max(i + want, 0), r + 1); r += 1; pts.append(st[(r, i)])
                paths.append((pts, palette[len(paths) % 5]))
    tPath = at('path', tM + 0.8, lead=0.15)
    def metro(im, t):
        for n, (pts, col) in enumerate(paths):
            u = (t - tPath - n * 0.04) / 0.7
            off = (n % 5 - 2) * 3
            stroke(im, [(x + off, y) for x, y in pts], u, col, 7)
        for (r, i), (x, y) in st.items():
            big = (r, i) == (4, 2)
            cv2.circle(im, (int(x), int(y)), 22 if big else 11, (1, 1, 1, 1.0), -1, cv2.LINE_AA)
            cv2.circle(im, (int(x), int(y)), 22 if big else 11, (0.05, 0.08, 0.15, 1.0), 4, cv2.LINE_AA)
    L.append(canvas_layer('map', metro, tM, tC + 0.05, rig=rigM))
    L.append(word('ms', 'MIDDLE', 'HankenGrotesk[wght].ttf', 40, '#ffffff', tPath + 0.8, tC, 0, 0, weight=800, tracking=0.15))
    L[-1].p['x'] = rigM.x(st[(4, 2)][0]); L[-1].p['y'] = rigM.y(st[(4, 2)][1] + 52); L[-1].p['scale'] = lambda t: rigM.S(t) / 1.25
    L.append(word('mt', 'All lines change here', 'HankenGrotesk[wght].ttf', 50, '#13213a', tPath + 1.0, tC, 540, 1440, weight=700))
    cues += [(tPath + 0.1 * k, 'pen', {'strength': 0.25}) for k in range(4)]
    # match-cut: the interchange blooms white into the footage
    L.append(Glow('interchange', tC - 0.35, tC + 0.25, x=rigM.x(st[(4, 2)][0]), y=rigM.y(st[(4, 2)][1]),
                  radius=K((tC - 0.35, 40), (tC, 1400, 'expo_in')), intensity=K((tC - 0.35, 0.3), (tC, 2.0, 'expo_in'), (tC + 0.25, 0.0)), color='#ffffff', z=-90))
    cues.append((tC - 0.35, 'riser', {'dur': 0.4, 'strength': 0.5}))

    # ================= 11. real castell footage + altimeter, 12. rings on the real crowd =================
    if F.get('stock_footage') and os.path.exists(os.path.join(root, 'assets', 'castell.mp4')):
        from acro.footage import video_layer
        L.append(video_layer('castell', A('castell.mp4'), tC, tR, src_in=0.3, z=-50))
        L.append(video_layer('castellfrz', A('castell.mp4'), tR, tE + 0.05, src_in=0.3 + (tR - tC), speed=0.0, z=-50))
    L.append(word('cat', 'CATALONIA', 'SpaceGrotesk[wght].ttf', 54, '#111316', at('catalonia', tC + 0.5, lead=0.1), tR, 540, 250, weight=700, tracking=0.25))
    t10 = at('ten', tC + 1.6, lead=0.1)
    def alti(im, t):
        x = 965; yb, yt = 1500, 520
        cv2.line(im, (x, yb), (x, yt), (1, 1, 1, 0.9), 3, cv2.LINE_AA)
        for lv in range(1, 11):
            y = int(yb - (yb - yt) * (lv - 1) / 9); cv2.line(im, (x - 22, y), (x, y), (1, 1, 1, 0.9), 3, cv2.LINE_AA)
        u = 0.0 if t < t10 - 0.6 else min(1.0, (t - t10 + 0.6) / 0.9); u = 1 - (1 - u) ** 3
        y = int(yb - (yb - yt) * u); cv2.fillConvexPoly(im, np.array([[x - 32, y], [x - 62, y - 16], [x - 62, y + 16]]), (1.0, 0.82, 0.25, 1.0), cv2.LINE_AA)
    L.append(canvas_layer('alti', alti, tC + 0.3, tR))
    L.append(word('lv', '10 levels', 'SpaceGrotesk[wght].ttf', 84, '#ffd24a', t10, tR, 700, 1460, weight=700))
    cues += [(t10 - 0.6 + 0.09 * k, 'tick', {'strength': 0.3}) for k in range(10)]
    base_c = (640, 1075)
    def rings(im, t):
        for n in range(6):
            u = (t - tR - 0.15 - n * 0.22) / 0.5
            stroke(im, circle_pts(base_c[0], base_c[1], 70 + n * 75, 26 + n * 26, seed=10 + n, wob=0.03), u, (1, 1, 1), 4)
    L.append(canvas_layer('rings', rings, tR, tE + 0.05))
    L.append(word('hun', 'hundreds of people', 'Caveat[wght].ttf', 110, '#ffffff', at('hundreds', tR + 0.6, lead=0.1), tE, 540, 1450, weight=700))
    cues += [(tR + 0.15 + 0.22 * n, 'pen', {'strength': 0.3}) for n in range(0, 6, 2)] + [(tR, 'shutter', {'strength': 0.6})]

    # ================= 13. back to the photo: don't watch the top / 14. watch the middle =================
    tTop = at('top', tE + 1.0, lead=0.2)
    rigE = Rig([(tE, 1.0, 540, 960), (tTop, 1.0, 540, 940), (tTop + 0.5, 2.2, top[0], top[1] + 60, 'expo_inout'),
                (tW, 2.3, top[0], top[1] + 60), (tW + 0.45, 2.0, mid[0], mid[1] + 80, 'expo_inout'), (D, 2.6, hand_mid[0], hand_mid[1] - 60, 'cubic_in')])
    gray = pyr.copy(); g = gray[..., :3].mean(2, keepdims=True); gray[..., :3] = g * 0.9 + gray[..., :3] * 0.1
    L.append(still('pyrE', pyr, tE, D, rigE, opacity=K((tW + 0.3, 1.0), (tW + 0.9, 0.0))))
    L.append(still('pyrEg', gray, tW + 0.3, D, rigE, z=1))
    mask = np.zeros(pyr.shape[:2], np.float32)
    cv2.ellipse(mask, (int(390 * sx), int(1030 * sx)), (int(78 * sx), int(130 * sx)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 14 * sx)
    iso = pyr.copy(); iso[..., 3] = mask; iso[..., :3] = (base if pyr.shape[2] == 4 else pyr[..., :3]) * mask[..., None]
    L.append(still('pyrIso', iso, tW + 0.3, D, rigE, z=-1))
    swish(tE, 0.5); swish(tTop, 0.5)
    hp = load_image(A('hand_palm.png'))
    L.append(Layer('palm', hp, start=tW - 0.05, end=tW + 0.6, x=K((tW - 0.05, 1900), (tW + 0.55, -800, 'cubic_inout')), y=1000,
                   scale=3.4, ppu=hp.shape[1] / 1080, screen=True, mblur=True, blur=14.0))
    swish(tW, 0.9, 0.5)
    L.append(word('end', 'the middle.', 'InstrumentSerif-Italic.ttf', 120, '#ffffff', tW + 0.5, D, 540, 330))
    hit(tW + 0.5, 'sub', 0.6)

    cam = Camera()
    return Film(D, 30, camera=cam, layers=L, lights=[], cues=cues,
                finish={'grain': 0.025, 'vignette': 0.25, 'halftone': 0.0}, name='pyramid-weight', cfg=cfg)
