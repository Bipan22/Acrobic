"""Who really holds up a human pyramid? A 5-level, 15-person kneeling pyramid seen in profile on a dark
competition floor under one spotlight. Every person rests half of (own weight + load) on each of the two
people below; the picture shows that load flowing down, then lands the numbers on the spoken words.
Clean designed silhouettes (no AI people), real camera moves, real recorded sound."""
import os, math
import numpy as np, cv2
from acro.anim import K
from acro.film import Film, Layer, Camera, Light, load_image
from acro.prep import asset
from acro.voice import Timing
from acro.render import Glow
from acro.text import Glyphs, letter_reveal, hex2rgb

PLATE_W = 1240.0
LEVELS, MASS = 5, 60
FW, FH = 176.0, 116.0          # one person on all fours, profile: knees -> hands, ground -> top of back
STEP = 0.95 * FH                # each level stands on the backs of the level below
GROUND = 1150.0
INK, HOT, ACC = '#ece7de', '#ff2a1f', '#ffcf3a'
SS = 2                          # figure pixels per world px


def loads(levels=LEVELS, m=MASS):
    """kg each person carries on their back, rows top -> bottom."""
    L = [[0.0] * (r + 1) for r in range(levels)]
    for r in range(levels - 1):
        for i in range(r + 1):
            tot = L[r][i] + m
            L[r + 1][i] += tot / 2; L[r + 1][i + 1] += tot / 2
    return L


def solid(w, h, color, a=1.0):
    im = np.zeros((h, w, 4), np.float32); im[..., :3] = np.array(hex2rgb(color)) * a; im[..., 3] = a; return im


def figure(color, outline=None, line_only=False):
    """Profile pictogram of a person on hands and knees, facing right. Origin: knee contact point.
    Returned image covers x in [-0.42, 1.36]*FW, y in [-1.22, 0.12]*FH (world px), premultiplied."""
    q = 4  # supersample
    s = SS * q
    x0, y0 = -0.42 * FW, -1.22 * FH
    Wp, Hp = int(1.78 * FW * s), int(1.34 * FH * s)
    P = lambda x, y: (int((x * FW - x0) * s), int((y * FH - y0) * s))
    mask = np.zeros((Hp, Wp), np.uint8)
    def bar(a, b, th):
        cv2.line(mask, P(*a), P(*b), 255, max(1, int(th * FH * s)), cv2.LINE_AA)
        for c in (a, b): cv2.circle(mask, P(*c), int(th * FH * s / 2), 255, -1, cv2.LINE_AA)
    hip, sho = (0.12, -0.80), (0.78, -0.84)
    bar(hip, sho, 0.30)                        # back
    cv2.circle(mask, P(0.70, -0.80), int(0.19 * FH * s), 255, -1, cv2.LINE_AA)   # chest / shoulders
    cv2.circle(mask, P(0.12, -0.78), int(0.18 * FH * s), 255, -1, cv2.LINE_AA)   # seat
    bar((0.40, -0.70), (0.62, -0.70), 0.20)    # belly line
    bar((0.04, -0.05), (0.10, -0.74), 0.24)    # thigh
    cv2.circle(mask, P(0.04, -0.07), int(0.13 * FH * s), 255, -1, cv2.LINE_AA)   # knee
    bar((0.04, -0.06), (-0.30, -0.06), 0.15)   # shin on the floor
    bar((-0.30, -0.06), (-0.36, -0.12), 0.09)  # foot
    bar((0.76, -0.80), (0.80, -0.42), 0.17)    # upper arm
    bar((0.80, -0.42), (0.84, -0.06), 0.14)    # forearm
    bar((0.80, -0.05), (0.96, -0.04), 0.10)    # hand flat on the back below
    bar((0.84, -0.86), (0.98, -0.80), 0.17)    # neck
    cv2.circle(mask, P(1.07, -0.76), int(0.215 * FH * s), 255, -1, cv2.LINE_AA)  # head, looking down
    m = mask.astype(np.float32) / 255
    if line_only:
        er = cv2.erode(mask, np.ones((int(0.05 * FH * s),) * 2, np.uint8)).astype(np.float32) / 255
        m = np.clip(m - er, 0, 1)
    m = cv2.resize(m, (Wp // q, Hp // q), interpolation=cv2.INTER_AREA)
    im = np.zeros(m.shape + (4,), np.float32)
    rgb = np.array(hex2rgb(color), np.float32)
    # soft top light: the back catches the spotlight, the belly falls off
    yy = np.linspace(1.0, 0.72, m.shape[0])[:, None, None]
    im[..., :3] = rgb * (yy if not line_only else 1.0)
    im[..., 3] = m; im[..., :3] *= m[..., None]
    if outline:  # thin dark edge so overlapping people stay readable
        e = cv2.dilate(m, np.ones((5, 5), np.uint8)) - m
        e = np.clip(e, 0, 1)[..., None] * 0.85
        im = im + np.concatenate([np.zeros_like(im[..., :3]), e], -1) * (1 - im[..., 3:4])
    return im


def text(name, s, fname, size, color, start, end, x, y, z=-20, weight=None, tracking=0.0, stagger=0.035,
         rise=14, blur=6, ticks=1, **kw):
    g = Glyphs(s, fname, size, color, tracking=tracking, weight=weight)
    rv = letter_reveal(len(s), start, stagger=stagger, rise=rise, blur=blur)
    done = start + stagger * len(s) + 0.4; cache = {}
    def content(t):
        k = 'done' if t >= done else round(t * 60)
        if k not in cache:
            if len(cache) > 4: cache.clear()
            cache[k] = g.render(rv(t))
        return cache[k], k
    L = Layer(name, content, start=start, end=end, x=x, y=y, z=z, ppu=g.ss, role='text', **kw)
    cues = [(start + 0.02, 'tick', {'strength': 0.7})] if ticks else []
    return L, cues


def counter(name, to, t0, t1, fname, size, color, start, end, x, y, suffix=' KG', z=-30, **kw):
    """A number that races from 0 to `to` between t0 and t1 (ease out), then holds."""
    cache = {}
    def content(t):
        u = 0.0 if t <= t0 else 1.0 if t >= t1 else (t - t0) / (t1 - t0)
        v = int(round(to * (1 - (1 - u) ** 3)))
        if v not in cache:
            if len(cache) > 6: cache.clear()
            cache[v] = Glyphs(f'{v}{suffix}', fname, size, color, weight=900).render()
        return cache[v], v
    return Layer(name, content, start=start, end=end, x=x, y=y, z=z, ppu=2, role='text', mblur=False, **kw)


def build(root, cfg=None):
    A = lambda f: asset(root, f)
    T = Timing(root)
    D = round(T.duration + 0.6, 2)
    def at(word, default=0.0, nth=1, after=0.0, lead=0.0, end=False):
        try:
            w = T.word(word, nth, after); return (w.end if end else w.start) - lead
        except KeyError:
            return default
    ln = lambda i: T.line(i)

    plate = load_image(A('arena_plate.png'))
    pp = plate.shape[1] / PLATE_W
    sc = PLATE_W / plate.shape[1]
    spot = (540.0, 960 + (380 * 2 - plate.shape[0] / 2) * sc * (plate.shape[1] / 768) / (plate.shape[1] / 768))
    layers, cues = [Layer('arena', plate, x=540, y=960, z=0, ppu=pp, mblur=True)], []

    # ---------------- the pyramid -----------------
    L = loads()
    t_hook = 0.0
    base = figure(INK, outline=True); hot = figure(HOT, outline=True)
    fx0 = 540 - (LEVELS + 0.78) * FW / 2 + 0.42 * FW - 0.12 * FW
    people = []  # (row from bottom, index, knee x, ground y, load)
    for rb in range(LEVELS):
        r = LEVELS - 1 - rb                 # row index top -> bottom in L
        for i in range(LEVELS - rb):
            kx = fx0 + (i + 0.5 * rb) * FW
            gy = GROUND - rb * STEP
            people.append((rb, i, kx, gy, L[r][i]))
    ox, oy = 0.42 * FW, 1.22 * FH            # image origin offset -> knee
    cx_img = lambda kx: kx - ox + base.shape[1] / SS / 2
    cy_img = lambda gy: gy - oy + base.shape[0] / SS / 2

    # build-up in the first 0.9 s: rows drop in from above, bottom first, each lands with a hit
    l1s = ln(1).start
    for (rb, i, kx, gy, kg) in people:
        land = 0.06 + rb * 0.15 + i * 0.012
        y = K((0.0, cy_img(gy) - 520 - rb * 60), (land, cy_img(gy), 'cubic_in'), (land + 0.25, cy_img(gy) - 6, 'cubic_out'),
              (land + 0.45, cy_img(gy), 'cubic_inout'))
        name = f'p{rb}{i}'
        # dim everyone except the centre-bottom person while the hook asks the question
        is_mid = rb == 0 and i == LEVELS // 2
        dim = K((0, 1.0), (at('not', 3.6, lead=0.1), 1.0), (at('not', 3.6, lead=-0.25), 0.35 if not is_mid else 1.0, 'cubic_out'),
                (l1s - 0.2, 0.35 if not is_mid else 1.0), (l1s + 0.2, 1.0, 'cubic_inout'))
        layers.append(Layer(name, base, x=cx_img(kx), y=y, z=-12, ppu=SS, opacity=dim, lit=True, shadow=(8, 6, 0.45)))
        # heat: tint by load once the load has 'flowed' (line 2), strongest for the most loaded
        heat0 = ln(2).start + (LEVELS - 1 - rb) * 0.55
        a = min(1.0, kg / 188.0) ** 1.15
        if a > 0.01:
            layers.append(Layer(name + '_heat', hot, start=heat0, x=cx_img(kx), y=cy_img(gy), z=-12.5, ppu=SS,
                                opacity=K((heat0, 0.0), (heat0 + 0.6, a, 'cubic_out'), (ln(5).start - 0.1, a),
                                          (ln(6).start, a), (ln(6).start + 0.01, 0.0 if not is_mid else 1.0)),
                                lit=True, mblur=False))
        if rb == 0: cues.append((land, 'impact', {'strength': 0.55 if i else 0.8}))
    cues.append((0.05, 'whoosh', {'dur': 0.5, 'strength': 0.6}))

    mid = [p for p in people if p[0] == 0 and p[1] == LEVELS // 2][0]
    edge = [p for p in people if p[0] == 0 and p[1] == 0][0]
    mx, my = cx_img(mid[2]) + 0.05 * FW, mid[3] - 0.62 * FH
    ex, ey = cx_img(edge[2]) + 0.05 * FW, edge[3] - 0.62 * FH

    # hook: pulsing glow + '?' on the hidden centre person
    tq = at('not', 3.6, lead=-0.2)
    layers.append(Glow('qglow', tq, l1s + 0.2, x=mx, y=my, radius=K((tq, 60), (tq + 0.4, 200, 'expo_out')),
                       intensity=K((tq, 0.0), (tq + 0.3, 0.55, 'cubic_out'), (l1s, 0.4), (l1s + 0.2, 0.0)), color='#ff5a40', z=-40))
    q, c = text('q', '?', 'anton', 220, HOT, tq, l1s + 0.1, mx, my - 300, z=-60, rise=40, blur=10)
    layers.append(q); cues += c + [(tq, 'riser', {'dur': 0.8, 'strength': 0.5})]

    # headline, top left (stays until the castells cut)
    hl0 = at('carrying', 1.2, lead=0.1)
    hl_end = at('fifty-six', ln(3).start + 2.2, lead=0.35)
    h1, c1 = text('hl1', 'ONE OF THEM IS CARRYING', 'anton', 64, INK, hl0, hl_end, 92 + 360, 250, tracking=0.02, stagger=0.02, screen=True)
    h2, c2 = text('hl2', '3 PEOPLE', 'anton', 150, HOT, at('three', 2.2, lead=0.05), hl_end, 380, 360, tracking=0.02, stagger=0.05, screen=True)
    layers += [h1, h2]; cues += c1 + c2 + [(at('three', 2.2), 'impact', {'strength': 0.7})]

    # ---------------- line 1: 15 people, 60 kg each, half on each person below -----------------
    t15 = at('fifteen', l1s)
    s1, c1 = text('s15', '15 PEOPLE', 'anton', 92, INK, t15, ln(2).start, 300, 1360, z=-30, stagger=0.03, screen=True)
    t60 = at('sixty', l1s + 1)
    s2, c2 = text('s60', '60 KG EACH', 'anton', 92, ACC, t60, ln(2).start, 760, 1360, z=-30, stagger=0.03, screen=True)
    layers += [s1, s2]; cues += c1 + c2
    # a small "60" pops on every back, top to bottom
    for n, (rb, i, kx, gy, kg) in enumerate(sorted(people, key=lambda p: (-p[0], p[1]))):
        tp = t60 + 0.05 + n * 0.045
        g, _ = text(f'tag{rb}{i}', '60', 'anton', 34, '#111111', tp, at('half', l1s + 3, lead=0.2), kx + 0.45 * FW, gy - 0.80 * FH,
                    z=-14, rise=6, blur=3, ticks=0)
        layers.append(g)
        if n % 3 == 0: cues.append((tp, 'click', {'strength': 0.4}))
    # top person: two arrows, 30 + 30
    top = [p for p in people if p[0] == LEVELS - 1][0]
    th = at('half', l1s + 3, lead=0.1)
    for side, (dx, lab) in enumerate([(0.05, '30'), (0.95, '30')]):
        axp, ayp = top[2] + dx * FW, top[3] + 10
        arrow = np.zeros((120, 28, 4), np.float32)
        cv2.line(arrow, (14, 2), (14, 92), (1, 1, 1, 1), 7, cv2.LINE_AA)
        cv2.fillConvexPoly(arrow, np.array([[2, 86], [26, 86], [14, 116]]), (1, 1, 1, 1), cv2.LINE_AA)
        arrow[..., :3] *= np.array(hex2rgb(ACC))
        layers.append(Layer(f'arr{side}', arrow, start=th, end=ln(2).start + 0.3, x=axp, y=K((th, ayp - 40), (th + 0.35, ayp + 20, 'back_out')),
                            z=-40, opacity=K((th, 0.0), (th + 0.2, 1.0)), mblur=False))
        g, c = text(f'arrl{side}', lab, 'anton', 56, ACC, th + 0.1, ln(2).start + 0.3, axp + (-46 if side == 0 else 46), ayp + 40, z=-40)
        layers.append(g); cues += c
    cues.append((th, 'whoosh', {'dur': 0.3, 'strength': 0.4}))

    # ---------------- line 2: the load flows down, splitting and adding up -----------------
    f0, f1 = ln(2).start, ln(3).start + 0.4
    nodes = {(p[0], p[1]): (p[2] + 0.47 * FW, p[3] - 0.86 * FH) for p in people}
    edges = []
    for (rb, i), a in nodes.items():
        if rb == 0: continue
        for j in (i, i + 1):
            b = nodes[(rb - 1, j)]
            edges.append((a, b, rb))
    rng = np.random.default_rng(7)
    parts = [(e, rng.uniform(0, 1), rng.uniform(0.8, 1.25)) for e in edges for _ in range(7)]
    X0, Y0, FWW, FHH = 60, int(GROUND - LEVELS * STEP - 140), 960, int(LEVELS * STEP + 160)
    def flow(t):
        k = round(t * 30)
        im = np.zeros((FHH, FWW, 4), np.float32)
        for (a, b, rb), ph, sp in parts:
            # each level starts flowing a little after the one above it
            tl = t - f0 - (LEVELS - 1 - rb) * 0.45
            if tl < 0: continue
            u = (tl * 0.9 * sp + ph) % 1.0
            x = a[0] + (b[0] - a[0]) * u - X0; y = a[1] + (b[1] - a[1]) * u + 0.5 * FH * math.sin(math.pi * u) * 0 - Y0
            r = 6 + 4 * (1 - rb / LEVELS)
            cv2.circle(im, (int(x), int(y)), int(r), (1.0, 0.75, 0.35, 1.0), -1, cv2.LINE_AA)
        im = cv2.GaussianBlur(im, (0, 0), 3) * 1.6
        np.clip(im, 0, 1, out=im)
        return im, k
    layers.append(Layer('flow', flow, start=f0, end=f1, x=X0 + FWW / 2, y=Y0 + FHH / 2, z=-35, additive=True,
                        opacity=K((f0, 0.0), (f0 + 0.3, 1.0), (f1 - 0.5, 1.0), (f1, 0.0)), mblur=False))
    g, c = text('splits', 'SPLITS', 'anton', 110, ACC, at('splits', f0 + 1.2, lead=0.05), ln(3).start, 330, 1380, z=-30, screen=True)
    g2, c2 = text('adds', '+ ADDS UP', 'anton', 110, HOT, at('adds', f0 + 2.0, lead=0.05), ln(3).start, 740, 1380, z=-30, screen=True)
    layers += [g, g2]; cues += c + c2 + [(f0, 'riser', {'dur': f1 - f0 - 0.3, 'strength': 0.35})]

    # ---------------- line 3: the edge, 56 kg -----------------
    t3 = ln(3).start
    t56 = at('fifty-six', t3 + 2.2, lead=0.1)
    layers.append(counter('c56', int(round(edge[4])), t56, t56 + 0.7, 'anton', 200, INK, t56 - 0.05, ln(4).start + 0.2,
                          540, 330, screen=True))
    layers.append(Glow('edgeglow', t56, ln(4).start + 0.2, x=ex, y=ey, radius=K((t56, 60), (t56 + 0.7, 180, 'expo_out')),
                       intensity=K((t56, 0.0), (t56 + 0.7, 0.45, 'cubic_out')), color='#ffffff', z=-40))
    cues += [(t56, 'tick', {'strength': 0.6}), (t56 + 0.7, 'impact_light', {'strength': 0.5})]

    # ---------------- line 4: the centre, 188 kg, three people -----------------
    t4 = ln(4).start
    t188 = at('hundred', t4 + 1.8, lead=0.5)
    layers.append(counter('c188', int(round(mid[4])), t188, t188 + 1.4, 'anton', 200, HOT, t188 - 0.05, ln(5).start,
                          540, 330, screen=True))
    cues += [(t188 + 0.1 * k, 'tick', {'strength': 0.55}) for k in range(12)] + [(t188 + 1.4, 'impact', {'strength': 1.0})]
    layers.append(Glow('midglow', t188, ln(5).start, x=mx, y=my, radius=K((t188, 80), (t188 + 1.4, 260, 'expo_out')),
                       intensity=K((t188, 0.0), (t188 + 1.4, 0.7, 'cubic_out'), (ln(5).start - 0.3, 0.6), (ln(5).start, 0.0)),
                       color='#ff4a30', z=-40))
    # '= 3 people': three small people drop in under the number, one per beat
    icon = figure(INK)
    tg = at('three', t188 + 2.0, nth=2, lead=0.2)
    g, c = text('x3', '=', 'anton', 120, INK, tg, ln(5).start, 250, 1440, z=-30, screen=True)
    layers.append(g); cues += c
    for k in range(3):
        gk = tg + 0.12 + k * 0.16
        layers.append(Layer(f'icon{k}', icon, start=gk, end=ln(5).start, x=430 + k * 205,
                            y=K((gk, 1300), (gk + 0.3, 1440, 'back_out')), z=-30, ppu=SS * 1.25, screen=True,
                            opacity=K((gk, 0.0), (gk + 0.15, 1.0)), mblur=False))
        cues.append((gk + 0.28, 'impact_light', {'strength': 0.5}))
    # every path down runs through the middle: the bottom row's numbers
    tp = at('path', t4 + 6.0, lead=0.1)
    for (rb, i, kx, gy, kg) in people:
        if rb != 0: continue
        g, c = text(f'row{i}', f'{int(round(kg))}', 'anton', 58, HOT if i == LEVELS // 2 else INK, tp + 0.08 * abs(i - 2),
                    ln(5).start, kx + 0.45 * FW, gy + 70, z=-30, ticks=1)
        layers.append(g); cues += c

    # ---------------- line 5: Catalonia (footage, when it is there) + a top-down 'pinya' -----------------
    t5, t6 = ln(5).start, ln(6).start
    cat_end = at('base', t5 + 4.0, lead=0.25)
    F = (cfg or {}).get('features', {})
    foot = A('castell.mp4') if F.get('stock_footage') and os.path.exists(os.path.join(root, 'assets', 'castell.mp4')) else None
    if foot:
        from acro.footage import video_layer
        layers.append(video_layer('castell', foot, t5 - 0.1, cat_end, src_in=float((cfg or {}).get('castell_in', 0.4)),
                                  x=540, y=960, z=-200))
    else:
        layers.append(Layer('catbg', solid(270, 480, '#0a0b10'), start=t5 - 0.1, end=cat_end, x=540, y=960, z=-200, ppu=0.25, screen=True))
    g, c = text('cat', 'CATALONIA, SPAIN', 'anton', 84, '#14161c', at('catalonia', t5 + 0.6, lead=0.1), cat_end, 540, 300, z=-260, screen=True)
    band = np.zeros((200, 270, 4), np.float32); band[..., 3] = np.linspace(0, 0.75, 200, dtype=np.float32)[:, None] ** 1.2
    layers.append(Layer('band', band, start=t5 - 0.1, end=cat_end, x=540, y=1520, z=-250, ppu=0.25, screen=True, mblur=False))
    g2, c2 = text('ten', 'UP TO 10 LEVELS HIGH', 'anton', 104, ACC, at('ten', t5 + 2.0, lead=0.1), cat_end, 540, 1420, z=-260, screen=True)
    layers += [g, g2]; cues += c + c2 + [(t5 - 0.1, 'whoosh', {'dur': 0.4, 'strength': 0.7})]
    # top-down crowd: hundreds of heads packing in around one tower
    p0 = cat_end
    rng = np.random.default_rng(3)
    heads = []
    rr, n = 0.0, 0
    for ring in range(1, 15):
        rr = ring * 34; m = int(2 * math.pi * rr / 34)
        for k in range(m):
            a = 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / m + ring * 0.3
            heads.append((rr * math.cos(a) + rng.normal(0, 3), rr * math.sin(a) + rng.normal(0, 3), ring))
    def crowd(t):
        k = round(t * 30)
        S = 1000; im = np.zeros((S, S, 4), np.float32)
        u = max(0.0, t - p0)
        for (x, y, ring) in heads:
            tr = ring * 0.11
            if u < tr: continue
            e = min(1.0, (u - tr) / 0.25)
            col = (0.93, 0.91, 0.87, 1.0) if ring > 1 else (1.0, 0.25, 0.2, 1.0)
            cv2.circle(im, (int(S / 2 + x), int(S / 2 + y)), int(13 * (0.6 + 0.4 * e)), col, -1, cv2.LINE_AA)
        cv2.circle(im, (S // 2, S // 2), 22, (1.0, 0.23, 0.18, 1.0), -1, cv2.LINE_AA)
        return im, k
    layers.append(Layer('crowdbg', solid(270, 480, '#0b0c12'), start=p0, end=t6, x=540, y=960, z=-200, ppu=0.25, screen=True))
    layers.append(Layer('crowd', crowd, start=p0, end=t6, x=540, y=900, z=-210, mblur=False, screen=True,
                        scale=K((p0, 1.25), (t6, 0.95, 'cubic_out'))))
    g, c = text('hund', 'HUNDREDS AT THE BASE', 'anton', 84, INK, at('hundreds', p0 + 0.6, lead=0.1), t6, 540, 1480, z=-260, screen=True)
    layers.append(g); cues += c + [(p0, 'whoosh', {'dur': 0.35, 'strength': 0.6}), (p0 + 0.3, 'cloth', {'strength': 0.6})]

    # ---------------- line 6: don't watch the top. Watch the middle. -----------------
    tm = at('middle', t6 + 2.4, after=t6 - 0.1, lead=0.15)
    g, c = text('wm', 'WATCH THE MIDDLE', 'anton', 100, HOT, tm, D, 540, 300, z=-30, tracking=0.02, stagger=0.03, screen=True)
    layers.append(g); cues += c + [(t6, 'whoosh', {'dur': 0.4, 'strength': 0.6}), (tm, 'impact', {'strength': 0.9})]
    layers.append(Glow('endglow', tm, D, x=mx, y=my, radius=K((tm, 60), (tm + 0.5, 220, 'expo_out')),
                       intensity=K((tm, 0.0), (tm + 0.4, 0.6, 'cubic_out')), color='#ff5a40', z=-40))
    layers.append(Glow('spotflare', 0, D, x=540, y=960 - 0.47 * plate.shape[0] / pp, radius=70, intensity=0.25, z=-60))

    # ---------------- camera -----------------
    top_y = top[3] - 0.6 * FH
    cam = Camera(
        x=K((0, 540), (t56 - 0.6, 540), (t56 - 0.1, ex + 120, 'expo_inout'), (t4, ex + 150),
            (t4 + 0.6, mx, 'expo_inout'), (t5 - 0.2, mx), (t6, 540), (tm - 0.6, 540), (tm, mx, 'cubic_inout'), (D, mx)),
        y=K((0, 900), (l1s, 860, 'cubic_out'), (ln(2).start, 880), (t56 - 0.6, 880), (t56 - 0.1, ey - 60, 'expo_inout'),
            (t4, ey - 40), (t4 + 0.6, my - 60, 'expo_inout'), (t5 - 0.2, my - 120),
            (t6, top_y), (tm - 0.6, top_y, 'cubic_inout'), (tm, my - 60, 'expo_inout'), (D, my - 60)),
        z=K((0, -40), (0.9, 0, 'cubic_out'), (l1s, 120, 'linear'), (ln(2).start, 0, 'cubic_inout'), (t56 - 0.6, 0),
            (t56 - 0.1, 620, 'expo_inout'), (t4, 650), (t4 + 0.6, 560, 'expo_inout'), (t4 + 5.0, 200, 'cubic_inout'),
            (t5 - 0.2, 180), (t6, 500), (tm - 0.6, 540), (tm, 760, 'expo_inout'), (D, 820)),
        rz=K((0, -2.0), (0.9, 0, 'spring'), (t4, 0), (t4 + 0.3, 1.5), (t4 + 0.9, 0, 'spring')),
        aperture=5.0, focus=0)
    lights = [Light(540, 960 - 0.47 * plate.shape[0] / pp, z=-200, color='#ffffff', intensity=1.1, ambient=0.30,
                    sx=520, sy=900, drop=900)]
    return Film(D, 30, camera=cam, layers=layers, lights=lights, cues=cues,
                finish=(cfg or {}).get('style', {}).get('finish') or {'grain': 0.03, 'vignette': 0.45}, name='pyramid-weight', cfg=cfg)
