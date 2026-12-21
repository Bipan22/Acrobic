# Banned Gymnastics Moves — "ARENA" look + devices + puppet rigs.
# Builds on emuwar_anim core (view/put/light/hinge/motes/puffs) and the Emu War New Style kit (counters, chips,
# stamps, cards, marker strokes, camera helpers), restyled: Anton top-left white/red, DM Mono, Barlow Condensed,
# arena palette, cinematic finish (no paper, no notebook overlay).
import sys, math, json, functools
import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, cv2
from PIL import Image, ImageDraw
import core as C
import gk as K
from core import W, H, FPS, clamp, lerp, ease_io, ease_out, ease_in, back_out, smooth, damp
from gk import hexc, fr, over, rgba_of, _text_alpha, font, _mul

D = _os.environ.get('JOB_DIR', '.').rstrip('/') + '/'
# ---- style pack: engine/styles/arena.json, overridden key by key by the job's style.json (palette, fonts, headline, grades)
def _load_style():
    st = json.load(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'arena.json')))
    jp = D + 'style.json'
    if _os.path.exists(jp):
        for k, v in json.load(open(jp)).items():
            if isinstance(v, dict) and isinstance(st.get(k), dict): st[k].update(v)
            else: st[k] = v
    return st
STYLE = _load_style()
_P = STYLE['palette']
RED, GOLD, WHITE, BLACK = hexc(_P['red']), hexc(_P['gold']), hexc(_P['white']), hexc(_P['black'])
STEEL, CHALK, SPOT, PAPER, INKC = hexc(_P['steel']), hexc(_P['chalk']), hexc(_P['spot']), hexc(_P['paper']), hexc(_P['ink'])
K.FONT_FILES.update(STYLE.get('fonts', {}))

# ------------------------------------------------------------------ grades (per act)
GRADES = {k: (tuple(v[0]), v[1], v[2], tuple(v[3]), v[4]) for k, v in STYLE['grades'].items()}
def _grade(f, name):
    m, sat, con, lift, gam = GRADES[name]
    g = f * np.array(m, np.float32)
    lum = g @ np.array([.2126, .7152, .0722], np.float32)
    g = lum[..., None] + (g - lum[..., None]) * sat
    g = (g - .45) * con + .45
    g = g + np.array(lift, np.float32) * (1 - np.clip(g, 0, 1))
    if gam != 1: g = np.clip(g, 0, None) ** gam
    return g
def grade(f, a, b=None, k=0.):
    if b is None or k <= 0: f[:] = _grade(f, a); return f
    if k >= 1: f[:] = _grade(f, b); return f
    f[:] = _grade(f, a) * (1 - k) + _grade(f, b) * k; return f

# ------------------------------------------------------------------ cinematic finish (screen-locked)
YY_, XX_ = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - .34 * np.clip(((XX_ / W - .5) ** 2 * 1.25 + (YY_ / H - .48) ** 2) * 2.4, 0, 1) ** 1.3)[..., None].astype(np.float32)
del YY_, XX_
@functools.lru_cache(1)
def _grain():
    r = np.random.default_rng(21); out = []
    for k in range(8):
        g = r.normal(0, 1, (H // 2, W // 2)).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), .55)
        out.append(cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR))
    return out
def finish(f, t, grain=.028, bloom=1., streak=1., vig=1.):
    small = cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    hi = np.clip(small - .70, 0, 1)
    br = cv2.GaussianBlur(hi, (0, 0), 6) * .9 + cv2.GaussianBlur(hi, (0, 0), 16) * .6
    f += cv2.resize(br, (W, H), interpolation=cv2.INTER_LINEAR) * np.array([.42, .36, .30], np.float32) * bloom
    if streak > 0:   # anamorphic horizontal streak on the hottest highlights
        hs = np.clip(small - .9, 0, 1).mean(axis=2)
        st = cv2.GaussianBlur(hs, (0, 0), sigmaX=60, sigmaY=.8) * 3.2
        f += cv2.resize(st, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * np.array([.55, .70, 1.0], np.float32) * .35 * streak
    if vig: f *= 1 - (1 - VIG) * vig
    f[:] = f / (1 + np.maximum(f - .80, 0) * 1.25)
    lum = np.clip(f.mean(axis=2, keepdims=True), 0, 1)
    f += _grain()[int(round(t * FPS)) % 8][..., None] * grain * (.55 + .9 * lum * (1 - lum) * 2)
    return f

def top_shade(f, a=.62, h=640):
    """dark gradient behind the headline zone (top-left weighted)."""
    g = _shade(h)
    f[:h] *= 1 - g * a
    return f
@functools.lru_cache(4)
def _shade(h):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]; x = np.linspace(0, 1, W, dtype=np.float32)[None]
    g = (1 - y) ** 1.5 * (1 - .45 * x)
    return g[..., None].astype(np.float32)

# ------------------------------------------------------------------ headline (top-left, Anton, white + red)
HX = STYLE['headline']['x']
import re as _re
_YEAR_RE = _re.compile(r'^\d{4}$')
SAFE_R = STYLE['headline']['safe_right']          # right safe margin (px) for all type
ROWS = {int(k): tuple(v) for k, v in STYLE['headline']['rows'].items()}     # row: (cap-top y, size_max)
HL_SHADOW = [(0, 4, 8, .60), (0, 10, 24, .32)]
def headline(f, t, lines, slide=3, fade=4):
    """lines = [(text, t_in, t_out, row[, maxw])] ; row 0 = white setup line, row 1 = big red punch line, row 2 = red.
    t_in = frame the line LANDS (mask slide-up runs 3 f before). t_out = blur-fade start. {cnt:A:B:t0:dur} tokens roll."""
    for L in lines:
        text, t_in, t_out, row = L[:4]; maxw = L[4] if len(L) > 4 else 950
        k_in = (fr(t, t_in) + slide) / slide
        if k_in <= 0: continue
        k_out = fr(t, t_out) / fade if t_out is not None else -1
        if k_out >= 1: continue
        ytop, smax = ROWS[row]
        size = _fit(text, smax, maxw)
        can, pun, base, pinfo, Wc = K._headline_line_layer(text, t, size, None, t_in)
        ch = K.cap_h('bebas', size)
        alpha = 1. - ease_in(clamp(k_out)) if k_out > 0 else 1.
        e = ease_out(clamp(k_in)); off = (1 - e) * (ch + size * .2)
        aa = can
        slot = row == 1 and _YEAR_RE.match(text) is not None
        if slot:
            # YEAR SLOT-SNAP: only the correct year is ever drawn. It drops in from above like a stopping reel
            # (3 f, heavy vertical motion blur, never legible mid-move), lands sharp, then a 2 px settle.
            fk = fr(t, t_in)
            off = -(1 - e) * (ch + size * .35) + (4. if 0 <= fk < 1 else (-1.5 if 1 <= fk < 2 else 0.))
        if abs(off) > .01:
            M = np.float32([[1, 0, 0], [0, 1, off]]); aa = cv2.warpAffine(aa, M, (aa.shape[1], aa.shape[0]))
            top = int(base - ch - size * .10); aa[:max(0, top)] = 0; aa[int(base + size * .10):] = 0
        if slot and k_in < 1:
            aa = cv2.GaussianBlur(aa, (0, 0), sigmaX=.1, sigmaY=4 + 16 * (1 - e))
        if k_out > 0:
            bl_ = 1 + 10 * clamp(k_out); aa = cv2.GaussianBlur(aa, (0, 0), sigmaX=.1, sigmaY=bl_)
        # punch scale 1.10 -> 1 over 4 f for red rows
        if row >= 1:
            kp = fr(t, t_in) / 4.
            tw_ = Wc - 2 * (int(size * .25) + 8)                    # ink width at rest
            p0 = clamp((W - SAFE_R - HX) / max(tw_, 1), 1., 1.10)    # punch never pushes past the right safe margin
            ps = lerp(p0, 1., ease_out(clamp(kp))) if kp >= 0 else p0
            if ps != 1:
                ex = int(aa.shape[1] * (ps - 1)) + 4                 # widen the canvas so the scaled line is not cropped
                aa = cv2.copyMakeBorder(aa, 0, 0, 0, ex, cv2.BORDER_CONSTANT, value=0)
                cy_ = base - ch / 2; M = np.float32([[ps, 0, (K.HL_TRACK + int(size * .25) + 8) * (1 - ps)], [0, ps, cy_ * (1 - ps)]])
                aa = cv2.warpAffine(aa, M, (aa.shape[1], aa.shape[0]))
        col = WHITE if row == 0 else RED
        layer = rgba_of(aa, col)
        pad = int(size * .25) + 8
        x0 = HX - pad; y0 = ytop + ch - base - (8 * ease_out(clamp(k_out)) if k_out > 0 else 0)
        for (dx, dy, bl, sa) in HL_SHADOW:
            P = int(bl * 3) + 2
            A = cv2.copyMakeBorder(aa, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
            A = cv2.GaussianBlur(A, (0, 0), bl) * sa * alpha
            _mul(f, A, x0 - P + dx, y0 - P + dy, np.array([.02, .02, .03], np.float32))
        over(f, layer, x0, y0, alpha)
        if row == 1:   # white hairline underline grows from the left 2 f after landing
            ku = ease_out(clamp((fr(t, t_in) - 2) / 8.))
            if ku > 0:
                tw = (Wc - 2 * pad); uw = max(2, int(min(tw, 260) * ku))
                ul = np.zeros((7, uw, 4), np.float32); ul[..., :3] = WHITE; ul[..., 3] = 1
                over(f, ul, HX + 4, ytop + ch + size * .14, alpha, shadow=(0, 3, 4, .4))
    return f
@functools.lru_cache(256)
def _fit(text, smax, maxw):
    s = smax
    while s > 40:
        segs = K._split_line(text); w = sum(K._seg_width(sg, s, K.HL_TRACK) for sg in segs)
        if w <= maxw: return s
        s -= 3
    return s

# ------------------------------------------------------------------ labels (Barlow Condensed / DM Mono)
def label(f, t, text, x, y, t_in, t_out=None, size=44, col=None, kind='cond', anchor='l', track=2., shadow=True, alpha=1.):
    k = fr(t, t_in) / 4.
    if k <= 0: return f
    ko = fr(t, t_out) / 4. if t_out is not None else -1
    if ko >= 1: return f
    a, bl, xp = _text_alpha(text, kind, size, track)
    e = ease_out(clamp(k)); al = alpha * e * (1 - clamp(ko) if ko > 0 else 1)
    x0 = x - xp - (a.shape[1] - 2 * xp) / 2 if anchor == 'c' else (x - xp - (a.shape[1] - 2 * xp) if anchor == 'r' else x - xp)
    over(f, rgba_of(a, RED if col is None else col), x0, y - bl + 10 * (1 - e), al, shadow=(0, 3, 6, .6) if shadow else None)
    return f

CHIPS = {'black': dict(bg=BLACK, bga=.88, fg=WHITE, bar=RED), 'red': dict(bg=RED, bga=.95, fg=WHITE, bar=None),
         'gold': dict(bg=BLACK, bga=.88, fg=GOLD, bar=GOLD), 'paper': dict(bg=PAPER, bga=.96, fg=INKC, bar=RED)}
K.CHIP_STYLES.update(CHIPS)
def chip(f, t, text, x, y, t_in, t_out=None, style='black', size=40, cps=2.5, anchor='l', maxw=900):
    return K.chip(f, t, text, x, y, t_in, t_out, style, size, cps, anchor, maxw)

# ------------------------------------------------------------------ rack focus on a depth view
def rack(f, dep, focus, amt=1.0, s1=2.5, s2=7.):
    """depth-weighted defocus: pixels whose depth differs from `focus` blur (two-level)."""
    if amt <= .01: return f
    small = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    b1 = cv2.resize(cv2.GaussianBlur(small, (0, 0), s1 / 2), (W, H), interpolation=cv2.INTER_LINEAR)
    b2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), s2 / 2), (W, H), interpolation=cv2.INTER_LINEAR)
    d = np.clip(np.abs(dep - focus) * 3.2 * amt, 0, 2)[..., None]
    w1 = np.clip(d, 0, 1); w2 = np.clip(d - 1, 0, 1)
    f[:] = f * (1 - w1) + (b1 * (1 - w2) + b2 * w2) * w1
    return f

def blur_all(f, r):
    return K.bg_blur(f, r)

# ------------------------------------------------------------------ volumetric haze in a light cone
@functools.lru_cache(2)
def _haze_tex(seed=3):
    r = np.random.default_rng(seed)
    n = cv2.resize(r.random((48, 28)).astype(np.float32), (W + 400, H), interpolation=cv2.INTER_CUBIC)
    n2 = cv2.resize(r.random((160, 90)).astype(np.float32), (W + 400, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(n * .7 + n2 * .3, 0, 1)
def cone_mask(apex, base_l, base_r, soft=60):
    m = np.zeros((H // 4, W // 4), np.float32)
    pts = np.array([apex, base_l, base_r], np.float32) / 4
    cv2.fillPoly(m, [pts.astype(np.int32)], 1., cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), soft / 4)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
def haze(f, t, mask, amt=.12, col=(1., .93, .80), speed=18.):
    tx = _haze_tex(); off = int(t * speed) % 400
    n = tx[:, off:off + W]
    f += (mask * n * amt)[..., None] * np.array(col, np.float32)
    return f

# ------------------------------------------------------------------ particles
CHALK_P = [C.puff_img(160, k + 30, (236, 234, 228)) for k in range(4)]
def chalk_puff(f, t, t0, x, y, n=8, spread=110, rise=40, size=.9, alpha=.5, life=1.4, seed=5, dirx=0.):
    return C.puffs(f, t, t0, x, y, n=n, seed=seed, life=life, spread=spread, rise=rise, size=size, alpha=alpha, kind=CHALK_P, dirx=dirx)
def flashbulbs(f, t, region, rate=3., seed=1, size=26, t0=-99, t1=99):
    """camera flashbulbs popping in a crowd region (x0,y0,x1,y1): 2-frame bright bursts with a glow."""
    if not (t0 <= t <= t1): return f
    r = np.random.default_rng(seed); n = int(rate * 70)
    times = r.uniform(-1, 69, n); xs = r.uniform(region[0], region[2], n); ys = r.uniform(region[1], region[3], n)
    for tt, x, y in zip(times, xs, ys):
        k = (t - tt) * FPS
        if 0 <= k < 3:
            a = [1., .55, .2][int(k)]
            glow(f, x, y, size * (1 + .5 * k), (1., .97, .9), a)
    return f
def glow(f, x, y, r, col, a):
    P = int(r * 3); x0, y0 = int(x - P), int(y - P)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + 2 * P), min(H, y0 + 2 * P)
    if X1 <= X0 or Y1 <= Y0: return
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    d2 = ((xx - x) ** 2 + (yy - y) ** 2) / (r * r)
    g = (np.exp(-d2 * 4) + .35 * np.exp(-d2 * .6)) * a
    f[Y0:Y1, X0:X1] += g[..., None] * np.array(col, np.float32)

# ------------------------------------------------------------------ sprites (keyed) helper
@functools.lru_cache(64)
def sprite(name, height=None, width=None, flip=False, key=.30, rim=.45, ao=.30, sun=(-1., -1.), amb=(1., 1., 1.), rimcol=None):
    im = np.asarray(Image.open(D + 'sprites/' + name + '.png').convert('RGBA'), np.float32) / 255.
    im[..., 3] = np.clip((im[..., 3] - .05) / .95, 0, 1)  # drop faint key haze (would show once texels carry colour)
    im = C.bleed(im)                                     # transparent texels carry interior colour (never black)
    im[..., 3] = C.close_slivers(im[..., 3], 2)          # no 1-4 px keying slivers where parts overlap
    h0, w0 = im.shape[:2]
    s = height / h0 if height else (width / w0 if width else 1.)
    nw, nh = max(2, int(round(w0 * s))), max(2, int(round(h0 * s)))
    pre = np.dstack([im[..., :3] * im[..., 3:4], im[..., 3:4]])
    pre = cv2.resize(pre, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    im = np.dstack([pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4), np.clip(pre[..., 3], 0, 1)]).astype(np.float32)
    if flip: im = im[:, ::-1].copy()
    im = C.clean_edges(im)
    if rimcol is not None:
        old = C.WARM_RIM.copy(); C.WARM_RIM[:] = rimcol
        im = C.light(im, sun=sun, key=key, rim=rim, ao=ao, amb=amb); C.WARM_RIM[:] = old
    else:
        im = C.light(im, sun=sun, key=key, rim=rim, ao=ao, amb=amb)
    im = C.bleed(im)
    return np.ascontiguousarray(im)

# ------------------------------------------------------------------ PUPPET RIG
class Puppet:
    """Layered cut-out split from ONE generated pose. rig = {'parts': [ {name, parent, poly (fractions), pivot (fraction),
    disc (fraction of sprite height)} ... ]} in draw order (children after parents). Each part rotates about its pivot,
    carried by its parent. Joint discs are kept in both layers so no seam opens when a joint turns."""
    def __init__(self, name, rig, height, flip=False, **lightkw):
        if 'ao' in rig and 'ao' not in lightkw: lightkw['ao'] = rig['ao']
        self.base = sprite(name, height=height, flip=flip, **lightkw)
        cs = rig.get('cshadow')
        if cs:      # soft contact shadow baked where one surface overlaps another (e.g. top hand onto the back hand)
            b = self.base.copy(); h_, w_ = b.shape[:2]
            m = np.zeros((h_, w_), np.float32)
            poly = np.array([(((1 - p[0]) if flip else p[0]) * w_, p[1] * h_) for p in cs['poly']], np.float32)
            cv2.fillPoly(m, [poly.round().astype(np.int32)], 1., cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), max(1., h_ * .0015)) * b[..., 3]
            dx, dy = cs.get('dx', .004) * h_ * (-1 if flip else 1), cs.get('dy', .004) * h_
            sh = cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (w_, h_))
            sh = cv2.GaussianBlur(sh, (0, 0), max(1., cs.get('blur', .005) * h_))
            sh = np.clip(sh - m, 0, 1) * b[..., 3] * cs.get('a', .35)
            b[..., :3] *= (1 - sh[..., None] * np.array([.78, .85, .92], np.float32))
            self.base = b
        h, w = self.base.shape[:2]; self.h, self.w = h, w
        self.pad = int(max(h, w) * rig.get('pad', .35))
        P = self.pad
        big = cv2.copyMakeBorder(self.base, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
        rest = big.copy(); self.parts = []
        def fx(p): return ((1 - p[0]) if flip else p[0]) * w + P, p[1] * h + P
        byname = {}
        for spec in rig['parts']:
            m = np.zeros(big.shape[:2], np.float32)
            poly = np.array([fx(p) for p in spec['poly']], np.float32)
            cv2.fillPoly(m, [poly.round().astype(np.int32)], 1., cv2.LINE_AA)
            piv = fx(spec['pivot']); rd = spec.get('disc', .02) * h
            disc = np.zeros_like(m); cv2.circle(disc, (int(piv[0]), int(piv[1])), max(2, int(rd)), 1., -1, cv2.LINE_AA)
            disc = cv2.GaussianBlur(disc, (0, 0), max(1., rd * .2))
            ov = max(3, int(round(h * rig.get('overlap', .004))))     # generous overlap at every joint, scaled to size
            fe = max(1.4, h * rig.get('feather', .0025))
            kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ov + 1, 2 * ov + 1))
            mp = cv2.GaussianBlur(cv2.dilate(m, kk), (0, 0), fe)
            mb = cv2.GaussianBlur(cv2.erode(m, kk), (0, 0), fe)
            src = byname[spec['parent']]['img'] if spec.get('parent') in byname else rest
            part = src.copy(); part[..., 3] = src[..., 3] * np.clip(mp + disc, 0, 1)
            # parent keeps an overlap band only AT the joint; away from it the cut is taken generously so no outline of
            # the moved limb is left behind in the parent (the ghost-edge problem)
            mpd = cv2.GaussianBlur(cv2.dilate(m, kk), (0, 0), fe)
            yy_, xx_ = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)
            wj = np.clip((np.hypot(xx_ - piv[0], yy_ - piv[1]) - rd * 1.5) / max(1., h * .05), 0, 1)
            keep = (1 - mb) * (1 - wj) + (1 - mpd) * wj
            src[..., 3] *= np.clip(keep + disc, 0, 1)        # parent keeps the joint cap
            if spec.get('inpaint'):
                # fill the parent UNDER the child inside the parent's convex outline (e.g. hair behind a forearm)
                pa = (src[..., 3] > .5).astype(np.uint8)
                cs_, _ = cv2.findContours(pa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hull = np.zeros_like(pa)
                if cs_: cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(cs_))], 1)
                hole = ((m > .3) & (hull > 0) & (pa == 0) & (big[..., 3] > .5)).astype(np.uint8)
                hole = cv2.erode(hole, np.ones((3, 3), np.uint8))
                if hole.any():
                    rgb8 = (np.clip(C.bleed(src)[..., :3], 0, 1) * 255).astype(np.uint8)
                    reg = cv2.dilate(hole, np.ones((41, 41), np.uint8))
                    msk = (hole | (reg & (pa == 0))).astype(np.uint8)
                    rgb8 = cv2.inpaint(rgb8, msk, 9, cv2.INPAINT_TELEA)
                    src[..., :3] = np.where(hole[..., None] > 0, rgb8.astype(np.float32) / 255., src[..., :3])
                    src[..., 3] = np.maximum(src[..., 3], cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.2))
            d_ = dict(name=spec['name'], parent=spec.get('parent'), img=part, pivot=piv)
            self.parts.append(d_); byname[spec['name']] = d_
        self.body = rest
        self.names = [p['name'] for p in self.parts]
    def render(self, angles=None, breath=0., sq=(1., 1.), part_scale=None):
        """angles: {part: degrees (clockwise +)}. returns RGBA canvas (size sprite+2pad) and the anchor offset."""
        angles = angles or {}
        hh, ww = self.body.shape[:2]
        mats = {}
        out = self.body.copy()
        layers = [out]
        for p in self.parts:
            a = angles.get(p['name'], 0.)
            M = cv2.getRotationMatrix2D(tuple(map(float, p['pivot'])), -a, 1.)
            M = np.vstack([M, [0, 0, 1]])
            if p['parent'] in mats: M = mats[p['parent']] @ M
            mats[p['name']] = M
            im = p['img'] if np.allclose(M, np.eye(3)) else _pwarp(p['img'], M[:2], (ww, hh))
            layers.append(im)
        comp = C.stack(layers)
        if breath or sq != (1., 1.):
            # breathing: scale-y about the feet (bottom of sprite) + tiny x
            sy = (1 + breath) * sq[1]; sx = (1 + breath * .3) * sq[0]
            fy = self.pad + self.h; cx_ = self.pad + self.w / 2
            M = np.float32([[sx, 0, cx_ * (1 - sx)], [0, sy, fy * (1 - sy)]])
            comp = _pwarp(comp, M, (ww, hh))
        return comp
    def put(self, f, x, y, anchor=(.5, 1.), angles=None, breath=0., s=1., rot=0., alpha=1., shadow=None, motion=None, sq=(1., 1.), wrap=.25):
        comp = self.render(angles, breath, sq)
        ax = (self.pad + anchor[0] * self.w) / comp.shape[1]; ay = (self.pad + anchor[1] * self.h) / comp.shape[0]
        C.put(f, comp, x, y, s, rot, anchor=(ax, ay), alpha=alpha, shadow=shadow, motion=motion, wrap=wrap)

def _pwarp(img, M, size):
    """premultiplied affine warp of a straight-alpha RGBA (no dark fringe from transparent texels)."""
    pre = np.dstack([img[..., :3] * img[..., 3:4], img[..., 3:4]])
    pre = cv2.warpAffine(pre, np.asarray(M, np.float32), size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = pre[..., 3:4]
    rgb = np.where(a > 1e-3, pre[..., :3] / np.maximum(a, 1e-4), img[..., :3] if img.shape[:2] == pre.shape[:2] else 0)
    return np.dstack([rgb, np.clip(a[..., 0], 0, 1)]).astype(np.float32)
def load_rigs():
    try: return json.load(open(D + 'rigs.json'))
    except Exception: return {}

# ------------------------------------------------------------------ pose swap (3-frame dissolve + vertical blur)
def pose_swap(f, t, poses, x, y, s=1., anchor=(.5, 1.), shadow=None, xfade=3):
    """poses = [(t_start, rgba, (dx,dy) offset, scale_mult), ...] sorted; shows the active pose; crossfades 3 f
    with a 6 px vertical smear at each swap."""
    cur = 0
    for i, p in enumerate(poses):
        if t >= p[0]: cur = i
    k = fr(t, poses[cur][0]) / xfade
    def draw(i, a, smear):
        _, img, off, sm = poses[i]
        C.put(f, img, x + off[0], y + off[1], s * sm, 0, anchor=anchor, alpha=a, shadow=shadow, motion=(0, smear) if smear >= 2 else None)
    if cur > 0 and k < 1:
        draw(cur - 1, 1 - k, 6 * (1 - k)); draw(cur, k, 6 * (1 - k))
    else: draw(cur, 1., 0)
    return f

# ------------------------------------------------------------------ STROBE: freeze-frame pose fan along a path
def strobe(f, t, items, ghost=.42, fade_after=None, tint=(.80, .88, 1.05), blur_in=True, hold_last=True, kill=None):
    """items = [(t_appear, rgba, x, y, scale, (vx,vy) entry velocity px/frame)] in order.
    Each pose pops in at t_appear with a 2-frame motion smear + light flash, is 'live' until the next appears,
    then becomes a cool ghost at `ghost` alpha. fade_after: time all ghosts fade out over 0.4 s. kill = time the
    sequence stops (poses after it never appear; those shown dim to ghost)."""
    n = len(items)
    for i, (ta, img, x, y, sc, vel) in enumerate(items):
        if t < ta: continue
        if kill is not None and ta > kill: continue
        live = (i == n - 1 or t < items[i + 1][0]) and (kill is None or t < kill)
        k = fr(t, ta)
        a = 1. if live else ghost
        if not live and i < n - 1:   # ease from live to ghost over 4 f
            kk = fr(t, items[i + 1][0] if kill is None or items[i + 1][0] <= kill else kill) / 4.
            a = lerp(1., ghost, ease_out(clamp(kk)))
        if fade_after is not None and t > fade_after: a *= 1 - ease_in(clamp((t - fade_after) / .4))
        if a <= .01: continue
        im = img
        if not live:
            im = img.copy(); im[..., :3] *= np.array(tint, np.float32)
        mot = (vel[0] * (1 - k / 2), vel[1] * (1 - k / 2)) if (blur_in and k < 2) else None
        C.put(f, im, x, y, sc, 0, anchor=(.5, .5), alpha=a, motion=mot)
        if k < 2 and live: glow(f, x, y, 120 * sc, (1., .95, .85), .22 * (1 - k / 2))
    return f

# ------------------------------------------------------------------ TRICK DIAGRAM (red ink)
def path_pts(kind, p0, p1, h=200, n=80):
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32); u = np.linspace(0, 1, n)[:, None]
    if kind == 'arc':      # parabola-ish arc above the chord
        mid = (p0 + p1) / 2 + np.array([0, -h], np.float32)
        return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * mid + u ** 2 * p1
    if kind == 'loop':     # circle-ish loop from p0 back to p1 (flip over the bar)
        c = (p0 + p1) / 2 + np.array([0, -h * .55], np.float32); r = h * .55
        a0 = math.atan2(p0[1] - c[1], p0[0] - c[0])
        ang = a0 - u[:, 0] * 2 * math.pi * .92
        return np.stack([c[0] + np.cos(ang) * r * 1.0, c[1] + np.sin(ang) * r], 1)
    return p0 + (p1 - p0) * u
def ink(f, t, pts, t0, dur=10, thick=7, dash=None, alpha=1., col=None, head=0):
    k = fr(t, t0) / dur
    if k <= 0: return f
    e = ease_io(clamp(k))
    m, x0, y0 = K._stroke_mask([np.asarray(pts, np.float32)], thick, e, dash=dash)
    K._marker(f, m, x0, y0, alpha, RED if col is None else col)
    if head and e > .97:
        P = np.asarray(pts, np.float32); tang = P[-1] - P[max(0, len(P) - 4)]; tang /= np.linalg.norm(tang) + 1e-6; nn = np.array([-tang[1], tang[0]])
        H1 = [P[-1] - tang * head + nn * head * .6, P[-1], P[-1] - tang * head - nn * head * .6]
        m2, x2, y2 = K._stroke_mask([np.array(H1, np.float32)], thick, 1.)
        K._marker(f, m2, x2, y2, alpha, RED if col is None else col)
    return f
def rot_arrow(f, t, x, y, r, t0, dur=6, cw=False, thick=6, alpha=1., turns=.78, a0=200.):
    """small circular rotation arrow (flip indicator)."""
    k = fr(t, t0) / dur
    if k <= 0: return f
    th = np.radians(a0) + (1 if cw else -1) * np.linspace(0, 2 * np.pi * turns, 50)
    P = np.stack([x + np.cos(th) * r, y + np.sin(th) * r * .82], 1)
    return ink(f, t, P, t0, dur, thick, alpha=alpha, head=int(r * .42))
def twist_helix(f, t, base_pts, t0, dur=12, amp=34, turns=3, thick=5, alpha=1.):
    P = np.asarray(base_pts, np.float32); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    nrm = np.stack([-d[:, 1], d[:, 0]], 1); u = np.linspace(0, 1, len(P))[:, None]
    Q = P + nrm * amp * np.sin(u * turns * 2 * np.pi) * np.sin(u * np.pi)[:, :]
    return ink(f, t, Q, t0, dur, thick, alpha=alpha)

def bottom_shade(f, a=.55, h=420):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    f[H - h:] *= 1 - (y ** 1.4) * a
    return f

# ------------------------------------------------------------------ TIMELINE
YEARS = [1972, 1977, 1978, 1980, 1984, 2017]
def timeline(f, t, t_in, cur, t_move=None, prev=None, y=1700, x0=110, x1=970, lit=None, t_out=None, big=False, alpha=1.):
    """steel line with gold year dots; red marker pill slides prev -> cur (move->hold, 8 f) at t_move.
    lit = years shown lit (gold); others steel. big = data-scene size."""
    k = fr(t, t_in) / 8.
    if k <= 0: return f
    ko = fr(t, t_out) / 5. if t_out is not None else -1
    if ko >= 1: return f
    A = alpha * ease_out(clamp(k)) * (1 - clamp(ko) if ko > 0 else 1)
    if not big: bottom_shade(f, .6 * A)
    xs = {yr: lerp(x0, x1, i / (len(YEARS) - 1)) for i, yr in enumerate(YEARS)}
    lw = int((x1 - x0) * ease_out(clamp(k)))
    sc = 1.5 if big else 1.
    ln = np.zeros((int(4 * sc), max(2, lw), 4), np.float32); ln[..., :3] = STEEL; ln[..., 3] = .85
    over(f, ln, x0, y - 2 * sc, A, shadow=(0, 2, 4, .5))
    lit = lit if lit is not None else [yy for yy in YEARS if yy <= cur]
    for yr in YEARS:
        x = xs[yr]
        if x > x0 + lw: continue
        on = yr in lit
        r_ = int((9 if on else 6) * sc)
        dot = np.zeros((2 * r_ + 4, 2 * r_ + 4), np.float32); cv2.circle(dot, (r_ + 2, r_ + 2), r_, 1., -1, cv2.LINE_AA)
        over(f, rgba_of(dot, GOLD if on else STEEL), x - r_ - 2, y - r_ - 2, A, shadow=(0, 2, 3, .5))
        label(f, t, str(yr), x, y + 46 * sc, t_in, None, size=int(38 * sc), col=(WHITE if on else STEEL), anchor='c', alpha=A * (1 if on else .7))
    if cur is not None:
        xc = xs[cur]
        if prev is not None and t_move is not None:
            u = ease_io(clamp(fr(t, t_move) / 8.)); xc = lerp(xs[prev], xs[cur], u)
            vel = (xs[cur] - xs[prev]) / 8 * (1 - abs(2 * u - 1)) if 0 < u < 1 else 0
        else: vel = 0
        pw, ph = int(26 * sc), int(26 * sc)
        pill = np.zeros((ph * 2 + 8, pw + 8), np.float32)
        cv2.circle(pill, (pw // 2 + 4, ph // 2 + 4), pw // 2, 1., -1, cv2.LINE_AA)
        tri = np.array([[4, ph // 2 + 8], [pw + 4, ph // 2 + 8], [pw // 2 + 4, ph + 10]], np.int32); cv2.fillPoly(pill, [tri], 1., cv2.LINE_AA)
        img = rgba_of(pill, RED)
        C.put(f, img, xc, y - 14 * sc, 1., 0, anchor=(.5, 1.), alpha=A, motion=(vel * .7, 0) if abs(vel) > 2 else None,
              shadow=dict(dx=0, dy=4, blur=5, a=.5))
    return f

# ------------------------------------------------------------------ CALENDAR tear-off (generic pages)
@functools.lru_cache(64)
def _cal_page(head, day, w=330, h=370):
    p = np.zeros((h, w, 4), np.float32); p[..., :3] = hexc('F3F0EA'); p[..., 3] = 1
    r = np.random.default_rng(len(head) + int(day) if str(day).isdigit() else 3)
    n = cv2.GaussianBlur(r.random((h, w)).astype(np.float32), (0, 0), 2); p[..., :3] *= (.97 + .05 * n)[..., None]
    p[:int(h * .25), :, :3] = RED * .92
    a, bl, xp = _text_alpha(head, 'cond', 52, 4.)
    yy = int(h * .125) - bl + int(52 * .36); xx = (w - a.shape[1]) // 2
    sl = p[yy:yy + a.shape[0], xx:xx + a.shape[1]]; aa = a[:sl.shape[0], :sl.shape[1], None]; sl[..., :3] = sl[..., :3] * (1 - aa) + WHITE * aa
    a, bl, xp = _text_alpha(str(day), 'bebas', 230)
    y0 = int(h * .25 + (h * .75) / 2 + 92 - bl); x0 = (w - a.shape[1]) // 2
    sl = p[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]; aa = a[:sl.shape[0], :sl.shape[1], None]; sl[..., :3] = sl[..., :3] * (1 - aa) + INKC * aa
    for xx in range(26, w - 10, 36): cv2.circle(p, (xx, 11), 5, (0, 0, 0, 0), -1, cv2.LINE_AA)
    return p
def calendar(f, t, x, y, pages, times, scale=1., alpha=1., t_in=None):
    """pages = [(head, day), ...]; page i tears off at times[i] (len(times) = len(pages)-1). Lands on the last."""
    if t_in is not None:
        k = fr(t, t_in) / 6.
        if k <= 0: return f
        alpha *= ease_out(clamp(k)); y = y + 60 * (1 - ease_out(clamp(k)))
    shown = sum(1 for tt in times if t >= tt)
    nxt = min(shown + 1, len(pages) - 1)
    C.put(f, _cal_page(*pages[nxt]), x + 7 * scale, y + 7 * scale, scale, 0, alpha=alpha * .65, shadow=dict(dx=4, dy=10, blur=10, a=.35))
    C.put(f, _cal_page(*pages[shown]), x, y, scale, 0, alpha=alpha, shadow=dict(dx=6, dy=14, blur=14, a=.5))
    for i, tt in enumerate(times):
        k = fr(t, tt) / 7.
        if 0 < k < 1:
            e = ease_in(k) * .6 + ease_out(k) * .4
            C.put(f, _cal_page(*pages[i]), x + 170 * e * scale, y - 430 * e * scale, scale * lerp(1, .85, e), lerp(0, 30, e),
                  alpha=alpha * (1 - k ** 2), sq=(1., lerp(1, .35, e)), motion=(20, -60) if k < .6 else None)
    return f

# ------------------------------------------------------------------ RULE-BOOK page (FIG code)
def _draw_text(d, xy, s, kind, size, fill, anchor='la', track=0):
    fo = font(kind, size)
    if track == 0: d.text(xy, s, font=fo, fill=fill, anchor=anchor); return fo.getlength(s)
    x, y = xy
    for ch in s:
        d.text((x, y), ch, font=fo, fill=fill, anchor=anchor); x += fo.getlength(ch) + track
    return x - xy[0]
def stick(d, x, y, s, kind, col=(40, 40, 46)):
    """tiny line-drawing gymnast diagrams for the code page."""
    w = max(2, int(3 * s))
    if kind == 'bars':
        d.line([(x - 50 * s, y), (x + 50 * s, y)], fill=col, width=w); d.line([(x - 40 * s, y), (x - 40 * s, y + 60 * s)], fill=col, width=w)
        d.line([(x + 40 * s, y), (x + 40 * s, y + 60 * s)], fill=col, width=w)
        d.ellipse([x - 6 * s, y - 52 * s, x + 6 * s, y - 40 * s], outline=col, width=w); d.line([(x, y - 40 * s), (x, y - 14 * s)], fill=col, width=w)
        d.line([(x, y - 14 * s), (x - 5 * s, y)], fill=col, width=w); d.line([(x, y - 14 * s), (x + 5 * s, y)], fill=col, width=w)
        d.line([(x, y - 36 * s), (x - 12 * s, y - 56 * s)], fill=col, width=w); d.line([(x, y - 36 * s), (x + 12 * s, y - 56 * s)], fill=col, width=w)
        d.arc([x - 42 * s, y - 118 * s, x + 42 * s, y - 34 * s], 200, 340, fill=col, width=w)
    elif kind == 'floor':
        d.line([(x - 60 * s, y), (x + 60 * s, y)], fill=col, width=w)
        d.arc([x - 50 * s, y - 90 * s, x + 30 * s, y - 10 * s], 190, 350, fill=col, width=w)
        d.ellipse([x + 26 * s, y - 22 * s, x + 46 * s, y - 2 * s], outline=col, width=w)
@functools.lru_cache(16)
def code_page(kind, w=860, h=1120):
    """kind: 'hook' | 'bars84' | 'floor17'. Returns (rgba, anchors dict of strike rows in page px)."""
    im = Image.new('RGBA', (w, h), (239, 233, 220, 255)); d = ImageDraw.Draw(im)
    r = np.random.default_rng(9)
    base = np.asarray(im, np.float32)
    n = cv2.GaussianBlur(r.random((h, w)).astype(np.float32), (0, 0), 1.2) * .5 + cv2.GaussianBlur(r.random((h, w)).astype(np.float32), (0, 0), 30) * .5
    base[..., :3] *= (.95 + .08 * n)[..., None]
    im = Image.fromarray(base.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    ink_ = (32, 33, 38, 255); grey = (120, 118, 112, 255); red = (200, 44, 36, 255)
    m = 64
    _draw_text(d, (m, 64), 'FIG', 'bebas', 64, ink_)
    _draw_text(d, (m + 110, 74), 'CODE OF POINTS', 'cond', 46, ink_, track=3)
    _draw_text(d, (m + 110, 122), "WOMEN'S ARTISTIC GYMNASTICS", 'mono', 22, grey)
    d.line([(m, 168), (w - m, 168)], fill=ink_, width=3)
    anchors = {}
    if kind in ('hook', 'bars84'):
        _draw_text(d, (m, 196), 'UNEVEN BARS', 'cond', 40, ink_, track=2)
        _draw_text(d, (m, 244), 'TABLE OF NAMED ELEMENTS', 'mono', 22, grey)
        rows = [('MUKHINA', 'Salto bwd stretched with 1/1 twist', 'from stand on HB to hang on HB'),
                ('KORBUT', 'Salto bwd stretched', 'from stand on HB to hang on HB'), None, None]
        if kind == 'hook': rows = [rows[1], None, rows[0], None]
        y = 300
        for row in rows:
            d.rectangle([m, y, w - m, y + 170], outline=(190, 184, 172, 255), width=2)
            if row is None:      # unnamed generic entries: grey type blocks only
                stick(d, m + 90, y + 140, 1.0, 'bars', col=(150, 146, 138))
                for k_, ww in enumerate((300, 420, 360)):
                    d.line([(m + 200, y + 50 + 40 * k_), (m + 200 + ww, y + 50 + 40 * k_)], fill=(178, 172, 162, 255), width=12)
                y += 196; continue
            nm, a, b = row
            stick(d, m + 90, y + 140, 1.0, 'bars')
            _draw_text(d, (m + 200, y + 26), nm, 'cond', 58, ink_, track=2)
            _draw_text(d, (m + 200, y + 96), a, 'mono', 24, ink_)
            _draw_text(d, (m + 200, y + 128), b, 'mono', 24, grey)
            anchors[nm] = (m + 196, y + 60, m + 200 + font('cond', 58).getlength(nm) + 2 * len(nm) + 14, y + 60)
            y += 196
    else:
        _draw_text(d, (m, 196), 'FLOOR EXERCISE', 'cond', 40, ink_, track=2)
        _draw_text(d, (m, 244), 'SECTION 14 · NOT PERMITTED', 'mono', 22, grey)
        y = 300
        for nm, a in [('SALTO', 'acro elements ... landing into roll'), ('THOMAS', '1½ salto bwd with 1½ twist to roll fwd')]:
            d.rectangle([m, y, w - m, y + 170], outline=(190, 184, 172, 255), width=2)
            stick(d, m + 90, y + 130, 1.0, 'floor')
            _draw_text(d, (m + 200, y + 26), nm, 'cond', 58, ink_, track=2)
            _draw_text(d, (m + 200, y + 100), a, 'mono', 24, ink_)
            anchors[nm] = (m + 196, y + 60, m + 200 + font('cond', 58).getlength(nm) + 2 * len(nm) + 14, y + 60)
            y += 196
        _draw_text(d, (m, y + 20), 'MEN  ·  WOMEN', 'cond', 46, ink_, track=6)
    for yy in range(h - 140, h - 60, 30):
        d.line([(m, yy), (w - m - r.integers(0, 260), yy)], fill=(178, 172, 160, 255), width=6)
    a = np.asarray(im, np.float32) / 255.
    return a, anchors

def page_card(kind, width=760):
    a, anch = code_page(kind)
    s = width / a.shape[1]
    img = cv2.resize(a, (width, int(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img, {k: tuple(v * s for v in vv) for k, vv in anch.items()}, s

def stamp(f, t, text, x, y, t_hit, rot=-6., size=150, hold=None):
    return K.stamp(f, t, text, x, y, t_hit, rot, size, hold)

# ------------------------------------------------------------------ re-exports
push, snap, crash, zoom_through, pull_in, pullout, movehold, zoom_frame, snap_blur = (
    K.push, K.snap, K.crash, K.zoom_through, K.pull_in, K.pullout, K.movehold, K.zoom_frame, K.snap_blur)
card_slide, card_throw, make_card, strike, circle, arrow, dip_black = K.card_slide, K.card_throw, K.make_card, K.strike, K.circle, K.arrow, K.dip_black
view, put, shake_at, float_cam, contact, Motes, puffs = C.view, C.put, C.shake_at, C.float_cam, C.contact, C.Motes, C.puffs
