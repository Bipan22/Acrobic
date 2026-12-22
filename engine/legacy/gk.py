# Emu War: NEW — "FIELD FILE" motion/type kit.
# Pure functions that draw onto a float32 RGB frame f (H x W x 3, values 0..1) at GLOBAL time t (seconds, 30 fps).
# Numbers come from reflearn/{video8,kaliya,alakshmi,yamuna,ameba,mehndi}/MOTION.md (see README.md).
import sys, math, re, functools
import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from core import (W, H, FPS, clamp, lerp, ease_io, ease_out, ease_in, back_out, smooth, damp,
                  put, motion_blur, shake_at, float_cam)

KIT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) + '/'   # repo root (fonts/)
FR = 1.0 / FPS

def hexc(h):
    h = h.lstrip('#'); return np.array([int(h[i:i + 2], 16) / 255. for i in (0, 2, 4)], np.float32)
RED, TEAL, INK, CREAM = hexc('E1352B'), hexc('D7A646'), hexc('0B0D12'), hexc('F4F1EA')
OCHRE, TBLACK, FLASH, GOLD = hexc('C98B4A'), hexc('07090D'), hexc('FFF3DF'), hexc('D7A646')
STEEL, CHALK, SPOT = hexc('8C97A3'), hexc('ECEAE4'), hexc('FFF3DF')

def fr(t, t0):            # frames elapsed since t0 (float)
    return (t - t0) * FPS

# ============================================================ fonts / text rendering
FONT_FILES = {'anton': 'Anton.ttf', 'bebas': 'Anton.ttf', 'mono': 'DMMono-Medium.ttf', 'plex': 'DMMono-Medium.ttf',
              'cond': 'BarlowCondensed-SemiBold.ttf', 'grot': 'SpaceGrotesk.ttf'}     # role -> file in fonts/ (style packs override)
@functools.lru_cache(64)
def font(kind, size):
    size = int(round(size))
    if kind in FONT_FILES:
        fo = ImageFont.truetype(KIT + 'fonts/' + FONT_FILES[kind], size)
        if kind == 'grot':
            try: fo.set_variation_by_axes([700])
            except Exception: pass
        return fo
    raise ValueError(kind)

def text_w(s, fo, track=0.):
    if not s: return 0.
    return fo.getlength(s) + track * (len(s) - 1)

@functools.lru_cache(512)
def _text_alpha(s, kind, size, track=0.):
    """alpha mask of a text run. returns (alpha float32 array, baseline_y, x_pad). canvas = pad + ascent + descent."""
    fo = font(kind, size); asc, desc = fo.getmetrics(); pad = int(size * .12) + 4
    w = int(math.ceil(text_w(s, fo, track))) + 2 * pad; h = asc + desc + 2 * pad
    im = Image.new('L', (max(w, 1), h), 0); d = ImageDraw.Draw(im)
    if track == 0: d.text((pad, pad + asc), s, font=fo, fill=255, anchor='ls')
    else:
        x = pad
        for ch in s:
            d.text((x, pad + asc), ch, font=fo, fill=255, anchor='ls'); x += fo.getlength(ch) + track
    return np.asarray(im, np.float32) / 255., pad + asc, pad

def cap_h(kind, size):
    return font(kind, size).getbbox('H', anchor='ls')[1] * -1.

def rgba_of(alpha, col):
    a = np.zeros(alpha.shape + (4,), np.float32); a[..., :3] = col; a[..., 3] = alpha; return a

def over(f, rgba, x0, y0, alpha=1., shadow=None, blend='over'):
    """composite RGBA with its top-left at integer (x0, y0); clips to the frame.
    shadow = (dx, dy, blur, a): neutral dark soft shadow from the alpha.  blend 'over' | 'multiply' | 'add'."""
    if alpha <= .003: return
    h, w = rgba.shape[:2]; x0, y0 = int(round(x0)), int(round(y0))
    if shadow:
        dx, dy, bl, sa = shadow; P = int(bl * 3) + 2
        A = cv2.copyMakeBorder(rgba[..., 3], P, P, P, P, cv2.BORDER_CONSTANT, value=0)
        A = cv2.GaussianBlur(A, (0, 0), bl) * sa * alpha
        _mul(f, A, x0 - P + dx, y0 - P + dy, np.array([.06, .06, .07], np.float32))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    src = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; reg = f[Y0:Y1, X0:X1]; a = src[..., 3:4] * alpha
    if blend == 'over': reg[:] = reg * (1 - a) + src[..., :3] * a
    elif blend == 'multiply': reg[:] = reg * (1 - a * (1 - src[..., :3]))
    else: reg[:] = reg + src[..., :3] * a

def _mul(f, A, x0, y0, col):
    """darken f toward col by mask A (shadow)."""
    h, w = A.shape; x0, y0 = int(round(x0)), int(round(y0))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    a = A[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None]
    f[Y0:Y1, X0:X1] = f[Y0:Y1, X0:X1] * (1 - a) + col * a

def _ss_canvas(w, h, ss=3):
    return np.zeros((int(h * ss), int(w * ss)), np.uint8), ss

def _ss_down(m, ss):
    return cv2.resize(m.astype(np.float32) / 255., (m.shape[1] // ss, m.shape[0] // ss), interpolation=cv2.INTER_AREA)

# ============================================================ overlay (screen-locked field notebook)
@functools.lru_cache(1)
def _overlay_base():
    r = np.random.default_rng(7)
    m = np.ones((H, W, 3), np.float32)
    # paper fibre: very low-frequency mottling (neutral)
    lo = cv2.resize(r.normal(0, 1, (H // 40, W // 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    m *= (1 - .018 * lo)[..., None]
    # cool off-white tint, not yellow
    m *= np.array([.975, .982, .99], np.float32)
    # faint 40 px grid
    g = np.zeros((H, W), np.float32); g[::40, :] = 1; g[:, ::40] = 1
    g = cv2.GaussianBlur(g, (0, 0), .5)
    m *= (1 - .055 * g)[..., None] * 1.0
    gl = np.array([.92, .95, .99], np.float32)          # grid lines read faintly blue-grey
    m = m * (1 - .03 * g[..., None]) + gl * .03 * g[..., None] * m
    # fold crease at x≈700: dark line + light shoulder
    xs = np.arange(W, dtype=np.float32)
    crease = np.exp(-((xs - 700) / 1.6) ** 2) * .10 + np.exp(-((xs - 706) / 10) ** 2) * .035
    shoulder = np.exp(-((xs - 694) / 6) ** 2) * .04
    m *= (1 - crease + shoulder)[None, :, None]
    # 3 punch holes down the left edge
    for cy in (int(H * .22), int(H * .50), int(H * .78)):
        hole = np.zeros((H, W), np.float32)
        cv2.circle(hole, (46, cy), 17, 1., -1, cv2.LINE_AA)
        sh = np.zeros((H, W), np.float32); cv2.circle(sh, (49, cy + 4), 21, 1., -1, cv2.LINE_AA)
        sh = cv2.GaussianBlur(sh, (0, 0), 4)
        ring = np.zeros((H, W), np.float32); cv2.circle(ring, (46, cy), 18, 1., 2, cv2.LINE_AA)
        m *= (1 - .22 * sh * (1 - hole))[..., None]
        m *= (1 - .55 * hole)[..., None]
        m *= (1 - .18 * ring)[..., None]
    return np.clip(m, 0, 1.05).astype(np.float32)

@functools.lru_cache(1)
def _grain_tiles():
    r = np.random.default_rng(11); out = []
    for k in range(6):
        g = r.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), .6)
        out.append(cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR))
    return out

def overlay(f, t=0., strength=1., grain=.035):
    """screen-locked notebook layer (multiply) + animated fine grain. Apply after camera, before text."""
    m = _overlay_base()
    if strength >= .999: f *= m
    else: f *= 1 - strength * (1 - m)
    g = _grain_tiles()[int(round(t * FPS)) % 6]
    lum = f.mean(axis=2, keepdims=True)
    f += (g * grain)[..., None] * (.35 + .65 * (1 - np.abs(lum - .5) * 2))
    np.clip(f, 0, 1, out=f)
    return f

# ============================================================ grades
GRADES = {
    #          gain RGB             lift RGB              sat   contrast  gamma
    'setup':  ((1.05, .99, .88),  (.055, .045, .035),   .88,  .94,  .97),   # golden dusty
    'army':   ((1.00, 1.0, .97),  (.045, .045, .045),   .90,  .97,  1.0),   # neutral daylight
    'field':  ((1.09, .96, .80),  (.065, .045, .025),   .92,  .98,  .97),   # hot ochre
    'grey':   ((.96, .965, .975), (.055, .057, .062),   .10,  .92,  1.0),   # drained (jam)
    'chase':  ((1.10, .96, .79),  (.06, .04, .02),     .95,  1.05, .96),   # hot ochre, punchier
    'cold':   ((.88, .95, 1.06),  (.035, .048, .065),   .55,  .95,  1.03),  # retreat blue-grey
    'sunset': ((1.12, .93, .76),  (.065, .035, .035),   1.05, 1.0,  .96),   # warm gold
    'data':   ((.97, 1.0, 1.0),   (.055, .078, .086),   1.0,  1.0,  1.0),   # teal-black lift (#0E1416)
    'none':   ((1., 1., 1.),      (0., 0., 0.),         1.0,  1.0,  1.0),
}

def _grade_arr(f, name):
    gain, lift, sat, con, gam = GRADES[name]
    x = f
    if con != 1: x = (x - .5) * con + .5
    if sat != 1:
        l = (x[..., :1] * .3 + x[..., 1:2] * .59 + x[..., 2:3] * .11); x = l + (x - l) * sat
    x = np.clip(x, 0, 1)
    if gam != 1: x = x ** gam
    lift = np.array(lift, np.float32); gain = np.array(gain, np.float32)
    return lift + x * (gain - lift)

def grade(f, name):
    f[:] = np.clip(_grade_arr(f, name), 0, 1); return f

def xgrade(f, a, b, k):
    """cross-grade a→b by k (0..1; feed ease_io of 6–10 f, or 15 f for the drain to grey)."""
    k = clamp(k)
    if k <= 0: return grade(f, a)
    if k >= 1: return grade(f, b)
    f[:] = np.clip(_grade_arr(f, a) * (1 - k) + _grade_arr(f, b) * k, 0, 1); return f

# ============================================================ rolling counter (odometer)
CNT_RE = re.compile(r'\{cnt:([-\d.]+):([-\d.]+):([\d.]+):([\d.]+)(?::(,))?\}')

def counter_value(t, a, b, t0, dur):
    return lerp(a, b, ease_out((t - t0) / dur)) if dur > 0 else b

@functools.lru_cache(16)
def _digit_strip(kind, size):
    """vertical strip '0..9,0' alpha, fixed cell height; returns (strip, cell_h, digit_w, baseline_in_cell)."""
    fo = font(kind, size); asc, desc = fo.getmetrics(); ch = int(asc * 1.0) + int(size * .08)
    dw = int(math.ceil(max(fo.getlength(str(d)) for d in range(10)))) + 2
    im = Image.new('L', (dw, ch * 11), 0); d = ImageDraw.Draw(im)
    bl = int(asc * .95)
    for i in range(11):
        d.text((dw / 2, i * ch + bl), str(i % 10), font=fo, fill=255, anchor='ms')
    return np.asarray(im, np.float32) / 255., ch, dw, bl

def counter_alpha(v, vmax, kind, size, commas=False, rate=0.):
    """odometer render of value v (float); vmax sets the column count; rate = |dv/dframe| for blur.
    returns (alpha, baseline_y)."""
    strip, ch, dw, bl = _digit_strip(kind, size)
    nd = max(1, len(str(int(abs(vmax)))))
    v = max(0., v)
    cols = []
    for p in range(nd - 1, -1, -1):
        q = v / 10 ** p; d = math.floor(q)
        if p == 0: pos = q % 10
        else:
            low = v - d * 10 ** p                     # remainder below this place
            carry = clamp(low - (10 ** p - 1))        # roll during the last unit of the lower places
            pos = (d % 10) + carry
        vis = 1. if (p == 0 or v >= 10 ** p - .5) else clamp((v - (10 ** p - 1)) / 1.)
        spd = rate / 10 ** p                          # digits per frame
        cols.append((p, pos, vis, spd))
    fo = font(kind, size); cw = int(fo.getlength(',')) + 2 if commas else 0
    shown = [c for c in cols if c[2] > 0]
    nshow = len(shown)
    wtot = nshow * dw + (cw * ((nshow - 1) // 3) if commas else 0)
    out = np.zeros((ch, max(wtot, 1)), np.float32); x = 0
    for i, (p, pos, vis, spd) in enumerate(shown):
        if spd > .6:      # spinning faster than the eye: show the live digit, smeared vertically
            dd = int(v // 10 ** p) % 10; cell = strip[dd * ch:dd * ch + ch].copy() * .9
            L = ch * min(.10, .05 + .01 * spd)
        else:
            y = pos * ch; y0 = int(math.floor(y)); fr_ = y - y0
            win = strip[y0:y0 + ch + 1]
            if win.shape[0] < ch + 1: win = np.vstack([win, strip[:ch + 1 - win.shape[0]]])
            cell = win[:-1] * (1 - fr_) + win[1:] * fr_
            L = min(ch * .10, spd * ch * .35)
        if L >= 2:
            k = np.zeros((int(L) * 2 + 1, 1), np.float32); k[:] = 1; k /= k.sum()
            cell = cv2.filter2D(cell, -1, k, borderType=cv2.BORDER_CONSTANT)
        out[:, x:x + dw] = np.maximum(out[:, x:x + dw], cell * vis); x += dw
        if commas and p > 0 and p % 3 == 0:
            ca, cbl, cpad = _text_alpha(',', kind, size)
            cc = ca[max(0, cbl - bl):max(0, cbl - bl) + ch, cpad - 1:cpad - 1 + cw]
            out[:cc.shape[0], x:x + cc.shape[1]] = np.maximum(out[:cc.shape[0], x:x + cc.shape[1]], cc); x += cw
    return out, bl

# ============================================================ headline
HL_ROWS = (300, 495)     # cap-centre y of row 0 / row 1 (upper third)
HL_SIZE, HL_MAXW, HL_TRACK = 200, 900, 2.
HL_SHADOW = [(0, 5, 9, .55), (0, 10, 26, .28)]

def _split_line(text):
    """-> list of segments ('txt', s) | ('cnt', (a, b, t0, dur, commas))."""
    segs, pos = [], 0
    for m in CNT_RE.finditer(text):
        if m.start() > pos: segs.append(('txt', text[pos:m.start()]))
        segs.append(('cnt', (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), bool(m.group(5)))))
        pos = m.end()
    if pos < len(text): segs.append(('txt', text[pos:]))
    return segs

def _seg_width(seg, size, track):
    fo = font('bebas', size)
    if seg[0] == 'txt': return text_w(seg[1], fo, track)
    a, b, t0, dur, cm = seg[1]
    vmax = max(abs(a), abs(b)); nd = len(str(int(vmax)))
    strip, ch, dw, bl = _digit_strip('bebas', size)
    return nd * dw + ((int(fo.getlength(',')) + 2) * ((nd - 1) // 3) if cm else 0)

@functools.lru_cache(256)
def _fit_size(text, size_max):
    segs = _split_line(text)
    sp = font('bebas', size_max).getlength(' ')
    w = sum(_seg_width(s, size_max, HL_TRACK) for s in segs)
    return int(min(size_max, size_max * HL_MAXW / max(w, 1)))

def _headline_line_layer(text, t, size, punch, t_punch):
    """render one line at time t -> (rgba, baseline_y, punch_info) with punch word separate."""
    segs = _split_line(text)
    # break txt segments around the punch word
    parts = []
    for kind, val in segs:
        if kind == 'txt' and punch and punch not in ('CNT',) and punch in val:
            i = val.index(punch)
            if val[:i]: parts.append(('txt', val[:i], False))
            parts.append(('txt', punch, True))
            if val[i + len(punch):]: parts.append(('txt', val[i + len(punch):], False))
        else:
            parts.append((kind, val, kind == 'cnt' and punch == 'CNT'))
    fo = font('bebas', size); asc, desc = fo.getmetrics(); pad = int(size * .25) + 8
    rend = []
    for kind, val, isp in parts:
        if kind == 'txt':
            a, bl, xp = _text_alpha(val, 'bebas', size, HL_TRACK)
            w = text_w(val, fo, HL_TRACK); rend.append((a, bl, xp, w, isp))
        else:
            ca, cb, t0, dur, cm = val
            v = counter_value(t, ca, cb, t0, dur); v1 = counter_value(t + FR, ca, cb, t0, dur)
            if abs(cb - ca) >= 1 and t >= t0 + dur: v = cb
            disp = float(round(v)) if t >= t0 + dur or dur == 0 else v
            a, bl = counter_alpha(disp, max(abs(ca), abs(cb)), 'bebas', size, cm, rate=abs(v1 - v))
            rend.append((a, bl, 0, a.shape[1], isp))
    gap = HL_TRACK
    wtot = sum(r[3] for r in rend) + gap * (len(rend) - 1)
    Hc = asc + desc + 2 * pad; Wc = int(wtot + 2 * pad); base = pad + asc
    can = np.zeros((Hc, Wc), np.float32); pun = np.zeros((Hc, Wc), np.float32)
    x = pad; pinfo = None
    for a, bl, xp, w, isp in rend:
        y0 = base - bl; x0 = int(round(x - xp))
        tgt = pun if isp else can
        ys, xs = max(0, y0), max(0, x0); ye, xe = min(Hc, y0 + a.shape[0]), min(Wc, x0 + a.shape[1])
        tgt[ys:ye, xs:xe] = np.maximum(tgt[ys:ye, xs:xe], a[ys - y0:ye - y0, xs - x0:xe - x0])
        if isp: pinfo = (x, x + w)
        x += w + gap
    return can, pun, base, pinfo, Wc

def headline(f, t, lines, rows=HL_ROWS, size_max=HL_SIZE, slide=3, fade=5):
    """lines = [(text, t_in, t_out, punch) ...] with optional 5th = row (0/1, default list index % 2)
    and optional 6th = t_punch (default t_in).  t_in = the frame the line LANDS (slide runs the 3 f before).
    t_out = fade start (fade lasts `fade` f, drifts up 8 px).  punch = word to colour red (or 'CNT' for the counter).
    Counter token inside text: {cnt:A:B:t0:dur} or {cnt:A:B:t0:dur:,} for thousands commas."""
    for i, L in enumerate(lines):
        text, t_in, t_out, punch = L[:4]
        row = L[4] if len(L) > 4 and L[4] is not None else i % 2
        t_p = L[5] if len(L) > 5 and L[5] is not None else t_in
        k_in = (fr(t, t_in) + slide) / slide
        if k_in <= 0: continue
        k_out = fr(t, t_out) / fade if t_out is not None else -1
        if k_out >= 1: continue
        size = _fit_size(text, size_max)
        can, pun, base, pinfo, Wc = _headline_line_layer(text, t, size, punch, t_p)
        ch = cap_h('bebas', size)
        cy = rows[row] if row < len(rows) else rows[-1] + (row - len(rows) + 1) * (rows[1] - rows[0])
        y_base = cy + ch / 2
        alpha = 1. - ease_in(clamp(k_out)) if k_out > 0 else 1.
        drift = -8 * ease_out(clamp(k_out)) if k_out > 0 else 0.
        e = ease_out(clamp(k_in))
        off = (1 - e) * (ch + size * .18)
        # punch scale 1.12 -> 1 over 4 f
        kp = fr(t, t_p) / 4.
        if pinfo is not None and pun.max() > 0:
            ps = lerp(1.12, 1., ease_out(clamp(kp))) if kp >= 0 else 1.
            if ps != 1:
                cxp = (pinfo[0] + pinfo[1]) / 2; cyp = base - ch / 2
                M = np.float32([[ps, 0, cxp * (1 - ps)], [0, ps, cyp * (1 - ps)]])
                pun = cv2.warpAffine(pun, M, (pun.shape[1], pun.shape[0]), flags=cv2.INTER_LINEAR)
        # mask slide-up: shift content down by `off`, clip to the window [cap top - m, base + desc]
        def shift(a):
            if off < .01: return a
            M = np.float32([[1, 0, 0], [0, 1, off]])
            s = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR)
            top = int(base - ch - size * .10); s[:max(0, top)] = 0
            bot = int(base + size * .08); s[bot:] = 0
            return s
        can_s, pun_s = shift(can), shift(pun)
        rgb = np.zeros(can.shape + (3,), np.float32)
        aa = np.clip(can_s + pun_s, 0, 1)
        rgb[:] = CREAM
        rgb = rgb * (1 - pun_s[..., None]) + RED * pun_s[..., None]
        layer = np.dstack([rgb, aa])
        x0 = W / 2 - Wc / 2; y0 = y_base - base + drift
        # shadows (two passes) then text
        for (dx, dy, bl, sa) in HL_SHADOW:
            P = int(bl * 3) + 2
            A = cv2.copyMakeBorder(aa, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
            A = cv2.GaussianBlur(A, (0, 0), bl) * sa * alpha
            _mul(f, A, x0 - P + dx, y0 - P + dy, np.array([.05, .05, .06], np.float32))
        over(f, layer, x0, y0, alpha)
        # underline: red 120x6 grows from the centre over 8 f, starting 2 f after the punch
        if pinfo is not None and kp >= .5:
            ku = ease_out(clamp((fr(t, t_p) - 2) / 8.))
            if ku > 0:
                uw = 120 * ku; ucx = x0 + (pinfo[0] + pinfo[1]) / 2; uy = y0 + base + size * .12
                ul = np.zeros((6, int(math.ceil(uw)) + 2, 4), np.float32); ul[..., :3] = RED; ul[:, 1:-1, 3] = 1
                ul[:, 0, 3] = ul[:, -1, 3] = (uw % 1) or 1
                over(f, ul, ucx - ul.shape[1] / 2, uy, alpha * clamp(e * 2 - 1), shadow=(0, 3, 4, .35))
    return f

# ============================================================ mono chip (typewriter)
CHIP_STYLES = {
    'teal': dict(bg=TBLACK, bga=.90, fg=hexc('7FD3D6'), bar=TEAL),
    'red':  dict(bg=RED, bga=.96, fg=CREAM, bar=None),
    'ink':  dict(bg=CREAM, bga=.95, fg=INK, bar=RED),
}

def _wrap(text, fo, maxw):
    words, lines, cur = text.split(' '), [], ''
    for w_ in words:
        cand = (cur + ' ' + w_).strip()
        if cur and fo.getlength(cand) > maxw: lines.append(cur); cur = w_
        else: cur = cand
    if cur: lines.append(cur)
    return lines

def chip(f, t, text, x, y, t_in, t_out=None, style='teal', size=40, cps=2.5, anchor='c', maxw=880, fade=3, cursor=True):
    """typewriter chip. x,y = centre (anchor 'c') or left-centre (anchor 'l') of the FINAL box. cps = chars per frame.
    box height pops in 2 f, width grows with the typed text; block cursor blinks after typing; fades 3 f from t_out."""
    k = fr(t, t_in)
    if k < 0: return f
    ko = fr(t, t_out) / fade if t_out is not None else -1
    if ko >= 1: return f
    alpha = 1 - clamp(ko) if ko > 0 else 1.
    st = CHIP_STYLES[style]; fo = font('mono', size)
    lines = _wrap(text, fo, maxw)
    n = int(k * cps) + 1
    padx, pady, lh = int(size * .55), int(size * .38), int(size * 1.28)
    bar = 8 if st['bar'] is not None else 0
    fullw = max(fo.getlength(l) for l in lines); full_h = len(lines) * lh + 2 * pady - (lh - size * 1.05)
    # typed lines
    typed, left = [], n
    for l in lines:
        if left <= 0: break
        typed.append(l[:left]); left -= len(l) + 1
    done = n >= sum(len(l) + 1 for l in lines)
    curw = max([fo.getlength(l) for l in typed] + [size * .3])
    bw = int(padx * 2 + bar + (curw if not done else fullw) + size * .7)
    bh_full = int(full_h)
    hk = ease_out(clamp(k / 2.))
    nl = max(1, len(typed)); bh = int((nl * lh + 2 * pady - (lh - size * 1.05)) * hk)
    if bh < 2: return f
    fw = int(padx * 2 + bar + fullw + size * .7)
    bx = x - fw / 2 if anchor == 'c' else x
    by = y - bh_full / 2
    box = np.zeros((bh, bw, 4), np.float32); box[..., :3] = st['bg']; box[..., 3] = st['bga']
    if bar: box[:, :bar, :3] = st['bar']; box[:, :bar, 3] = 1
    over(f, box, bx, by, alpha, shadow=(0, 6, 10, .35))
    if hk < 1: return f
    for i, l in enumerate(typed):
        a, bl, xp = _text_alpha(l, 'mono', size)
        over(f, rgba_of(a, st['fg']), bx + bar + padx - xp, by + pady + i * lh + size * .82 - bl, alpha)
    if cursor:
        blink = (not done) or (int(t * 2.2) % 2 == 0)
        if blink and (t_out is None or t < t_out):
            lx = fo.getlength(typed[-1]) if typed else 0
            cur = np.zeros((int(size * .9), int(size * .55), 4), np.float32); cur[..., :3] = st['fg']; cur[..., 3] = .9
            over(f, cur, bx + bar + padx + lx + 4, by + pady + (len(typed) - 1) * lh + size * .82 - size * .78, alpha)
    return f

# ============================================================ HUD
def hud(f, t, fig_no, t_shot=None, alpha=.7):
    """top-centre 'FIELD FILE · 1932' (alpha .7) + bottom-left 'FIG 07'. If t_shot is given, the number rolls in
    (3 f slide-up) at the shot start."""
    a, bl, xp = _text_alpha('FIELD FILE · 1932', 'mono', 30, 4.)
    over(f, rgba_of(a, CREAM), W / 2 - (a.shape[1]) / 2, 92 - bl, alpha, shadow=(0, 2, 7, .75))
    # small rules either side
    for sx in (-1, 1):
        r_ = np.zeros((2, 46, 4), np.float32); r_[..., :3] = CREAM; r_[..., 3] = 1
        over(f, r_, W / 2 + sx * (a.shape[1] / 2 + 14) - (46 if sx < 0 else 0), 92 - 11, alpha * .8)
    lab, lbl, lxp = _text_alpha('FIG', 'mono', 30, 3.)
    x0, yb = 66, H - 112
    over(f, rgba_of(lab, CREAM), x0 - lxp, yb - lbl, alpha, shadow=(0, 2, 7, .75))
    num = '%02d' % int(fig_no)
    na, nbl, nxp = _text_alpha(num, 'mono', 30, 3.)
    k = ease_out(clamp(fr(t, t_shot) / 3.)) if t_shot is not None else 1.
    off = (1 - k) * 30
    if off > .3:
        M = np.float32([[1, 0, 0], [0, 1, off]]); na = cv2.warpAffine(na, M, (na.shape[1], na.shape[0]))
        na[int(nbl + 4):] = 0
    over(f, rgba_of(na, RED), x0 + lab.shape[1] - 2 * lxp + 12 - nxp, yb - nbl, min(1, alpha + .2), shadow=(0, 2, 4, .45))
    tick = np.zeros((3, 22, 4), np.float32); tick[..., :3] = CREAM; tick[..., 3] = 1
    over(f, tick, x0, yb + 14, alpha)
    return f

# ============================================================ stamp
STAMP_KEYS = [1.35, .95, .60, .72, .85, .92, .97, .99, 1.0]   # kaliya LEAVE. slam, per frame

@functools.lru_cache(16)
def _stamp_img(text, size):
    a, bl, xp = _text_alpha(text, 'bebas', size, size * .06)
    ys, xs = np.where(a > .05); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    th, tw = a.shape; px, py = int(size * .28), int(size * .22); b1, b2 = int(size * .07), int(size * .025)
    Hh, Ww = th + 2 * py, tw + 2 * px
    m = np.zeros((Hh + 40, Ww + 40), np.float32)
    o = 20
    m[o + py:o + py + th, o + px:o + px + tw] = a
    cv2.rectangle(m, (o + b1 // 2, o + b1 // 2), (o + Ww - b1 // 2, o + Hh - b1 // 2), 1., b1, cv2.LINE_AA)
    g = int(b1 + size * .05)
    cv2.rectangle(m, (o + g, o + g), (o + Ww - g, o + Hh - g), 1., b2, cv2.LINE_AA)
    r = np.random.default_rng(len(text) * 31 + size)
    hh, ww = m.shape
    n1 = cv2.resize(r.random((hh // 6 + 1, ww // 6 + 1)).astype(np.float32), (ww, hh), interpolation=cv2.INTER_CUBIC)
    n2 = r.random((hh, ww)).astype(np.float32); n2 = cv2.GaussianBlur(n2, (0, 0), 1.2)
    n2 = (n2 - n2.mean()) / (n2.std() + 1e-6)
    ink = np.clip(.85 + .3 * n1, 0, 1)                                  # uneven ink density
    holes = (n2 < -1.7).astype(np.float32); holes = cv2.GaussianBlur(holes, (0, 0), .7)
    big = cv2.resize(r.random((hh // 30 + 2, ww // 30 + 2)).astype(np.float32), (ww, hh), interpolation=cv2.INTER_CUBIC)
    wear = np.clip((big - .18) * 4, 0, 1)                                # a few worn patches
    m = m * ink * (1 - holes) * (.55 + .45 * wear)
    m = cv2.GaussianBlur(m, (0, 0), .6)
    out = np.zeros(m.shape + (4,), np.float32); out[..., :3] = RED * .95; out[..., 3] = np.clip(m * 1.05, 0, 1)
    return out

def stamp(f, t, text, x, y, t_hit, rot=-5., size=150, hold=None):
    """red rubber stamp, multiply blend. t_hit = first frame (scale 1.35). Pair with shake_at(t, [(t_hit, 8)])."""
    k = fr(t, t_hit)
    if k < 0: return f
    if hold is not None and t > hold: return f
    img = _stamp_img(text, size)
    i = int(k); u = k - i
    s = STAMP_KEYS[-1] if i >= len(STAMP_KEYS) - 1 else lerp(STAMP_KEYS[i], STAMP_KEYS[i + 1], u)
    a = clamp(.55 + k * .45) if k < 1 else 1.
    _put_blend(f, img, x, y, s, rot, a, 'multiply')
    _put_blend(f, img, x, y, s, rot, a * .45, 'over')      # body so it reads on dark/brown plates
    return f

def _put_blend(f, img, x, y, s=1., rot=0., alpha=1., blend='multiply'):
    h, w = img.shape[:2]
    c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    M = np.float32([[c * s, -sn * s, 0], [sn * s, c * s, 0]])
    M[0, 2] = x - (M[0, 0] * w / 2 + M[0, 1] * h / 2); M[1, 2] = y - (M[1, 0] * w / 2 + M[1, 1] * h / 2)
    cs = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float32) @ M.T
    x0, y0 = int(max(0, cs[:, 0].min() - 2)), int(max(0, cs[:, 1].min() - 2))
    x1, y1 = int(min(W, cs[:, 0].max() + 2)), int(min(H, cs[:, 1].max() + 2))
    if x1 <= x0 or y1 <= y0: return
    M[0, 2] -= x0; M[1, 2] -= y0
    o = cv2.warpAffine(img, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    over(f, o, x0, y0, alpha, blend=blend)

# ============================================================ cards
def make_card(img, width=620, border=18, col=(.96, .955, .94)):
    """photo (RGB/RGBA float array or path) -> RGBA print with an off-white border (clean edges, no deckle)."""
    if isinstance(img, str): img = np.asarray(Image.open(img).convert('RGBA'), np.float32) / 255.
    if img.shape[2] == 3: img = np.dstack([img, np.ones(img.shape[:2], np.float32)])
    h, w = img.shape[:2]; s = (width - 2 * border) / w
    ph = cv2.resize(img, (width - 2 * border, int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((ph.shape[0] + 2 * border + int(border * .8), width, 4), np.float32)
    out[..., :3] = col; out[..., 3] = 1
    out[border:border + ph.shape[0], border:border + ph.shape[1], :3] = ph[..., :3] * ph[..., 3:4] + np.array(col) * (1 - ph[..., 3:4])
    return out

def bg_blur(f, r):
    if r < .3: return f
    small = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), r / 2)
    f[:] = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR); return f

def card_slide(f, t, img, x, y, t_in, t_out=None, rot=(-9., -5.), blur=8., dur=10):
    """card rises from below (ease_out 10 f, rot −9→−5, soft shadow); blurs the frame under it by blur*k first.
    t_out: drops out ease_in 8 f. Returns k (0..1)."""
    k = fr(t, t_in) / dur
    if k <= 0: return 0.
    e = ease_out(k); h = img.shape[0]
    yy = lerp(H + h * .6 + 40, y, e); r_ = lerp(rot[0], rot[1], e); kb = e
    if t_out is not None and t > t_out:
        ko = ease_in(fr(t, t_out) / 8.); yy = lerp(y, H + h * .6 + 40, ko); kb = 1 - ko
        if ko >= 1: return 0.
    bg_blur(f, blur * kb)
    vel = 0. if k >= 1 else (lerp(H + h * .6 + 40, y, ease_out(k + 1 / dur)) - yy)
    put(f, img, x, yy, 1., r_, motion=(0, vel * .5) if abs(vel) > 8 else None, shadow=dict(dx=6, dy=16, blur=18, a=.5))
    return kb

def card_throw(f, t, img, x, y, t_land, rot0=28., rot1=-14., frm=(1.2, -.55), drift=(6., -3.), dur=5):
    """thrown photo card: flies in from direction frm (screen fractions off-frame) over 5 f with spin rot0→rot1
    (small overshoot settle), motion blur, shadow lifts→lands; then drifts drift px/s and 0.4°/s."""
    k = fr(t, t_land) + dur
    if k < 0: return f
    u = clamp(k / dur); e = ease_out(u)
    sx, sy = x + frm[0] * W, y + frm[1] * H
    px, py = lerp(sx, x, e), lerp(sy, y, e)
    tt = max(0., t - t_land)
    px += drift[0] * tt; py += drift[1] * tt
    r = lerp(rot0, rot1, e) + (rot1 - rot0) * -.06 * damp(tt, 18, 9) + .4 * tt
    s = lerp(1.18, 1., e) * (1 + .03 * damp(tt, 22, 12) if tt > 0 else 1)
    mot = None
    if u < 1:
        e2 = ease_out(clamp((k + 1) / dur)); mot = ((lerp(sx, x, e2) - px) * .6, (lerp(sy, y, e2) - py) * .6)
    lift = 1 - e
    put(f, img, px, py, s, r, motion=mot, shadow=dict(dx=8 + 30 * lift, dy=16 + 40 * lift, blur=14 + 20 * lift, a=.5 - .2 * lift))
    return f

def tape(f, t, text, x, y, t_in, rot=-3., size=30, alpha=1.):
    """mono label on a strip of masking tape; drops 14 px and fades in over 2 f (lands at t_in+2f)."""
    k = fr(t, t_in) / 2.
    if k <= 0: return f
    e = ease_out(k)
    a, bl, xp = _text_alpha(text, 'mono', size, 1.)
    ys, xs = np.where(a > .02); a = a[ys.min() - 2:ys.max() + 3, xs.min() - 2:xs.max() + 3]
    th, tw = a.shape; ph, pw = int(size * .45), int(size * .7)
    img = np.zeros((th + 2 * ph, tw + 2 * pw, 4), np.float32)
    img[..., :3] = hexc('E6E1D3'); img[..., 3] = .92
    r = np.random.default_rng(len(text))
    n = cv2.GaussianBlur(r.random(img.shape[:2]).astype(np.float32), (0, 0), 3); img[..., :3] *= (.97 + .06 * n)[..., None]
    # zig-zag torn tape ends
    for side in (0, 1):
        for yy in range(img.shape[0]):
            d = int(3 + 3 * abs(((yy // 4) % 2) - .5) * 2 + r.random() * 2)
            if side == 0: img[yy, :d, 3] = 0
            else: img[yy, -d:, 3] = 0
    img[ph:ph + th, pw:pw + tw, :3] = img[ph:ph + th, pw:pw + tw, :3] * (1 - a[..., None]) + INK * a[..., None]
    put(f, img, x, y - 14 * (1 - e), lerp(1.08, 1., e), rot, alpha=alpha * e, shadow=dict(dx=2, dy=4, blur=4, a=.3))
    return f

# ============================================================ marker draw-ons
def _stroke_mask(polys, thick, upto, ss=2, dash=None, bbox=None):
    """draw polyline(s) up to arc length fraction `upto` into a supersampled mask; returns (mask, x0, y0)."""
    pts = np.concatenate([p for p in polys], 0)
    x0, y0 = int(pts[:, 0].min() - thick * 3 - 4), int(pts[:, 1].min() - thick * 3 - 4)
    x1, y1 = int(pts[:, 0].max() + thick * 3 + 4), int(pts[:, 1].max() + thick * 3 + 4)
    m = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    for p in polys:
        seg = np.hypot(*np.diff(p, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)]); L = cum[-1] * upto
        q = []
        for i in range(len(p)):
            if cum[i] <= L: q.append(p[i])
            else:
                if i > 0:
                    u = (L - cum[i - 1]) / max(seg[i - 1], 1e-6); q.append(p[i - 1] + (p[i] - p[i - 1]) * u)
                break
        if len(q) < 2: continue
        q = np.array(q)
        qs = ((q - [x0, y0]) * ss * 16).astype(np.int32)
        if dash:
            dl, gl = dash; segq = np.hypot(*np.diff(q, axis=0).T); cq = np.concatenate([[0], np.cumsum(segq)])
            for j in range(len(q) - 1):
                mid = (cq[j] + cq[j + 1]) / 2
                if (mid % (dl + gl)) < dl:
                    cv2.line(m, tuple(qs[j]), tuple(qs[j + 1]), 255, int(thick * ss), cv2.LINE_AA, shift=4)
        else:
            cv2.polylines(m, [qs], False, 255, int(thick * ss), cv2.LINE_AA, shift=4)
    return _ss_down(m, ss), x0, y0

def _marker(f, mask, x0, y0, alpha=1., col=RED):
    r = np.random.default_rng(3)
    tex = .88 + .12 * cv2.GaussianBlur(r.random(mask.shape).astype(np.float32), (0, 0), 1.0)
    over(f, rgba_of(np.clip(mask * tex * .96, 0, 1), col), x0, y0, alpha, shadow=(0, 3, 3, .25))

def circle(f, t, x, y, rx, ry, t0, dur=5, thick=9, rot=-8., alpha=1., seed=1):
    """hand-drawn red marker ellipse, draws on in 5 f (ease_out), ~1.12 turns with a wobble."""
    k = fr(t, t0) / dur
    if k <= 0: return f
    r = np.random.default_rng(seed); n = 90; turns = 1.12
    th = np.linspace(0, 2 * np.pi * turns, n) + np.radians(200)
    wob = 1 + .05 * np.sin(th * 2 + r.random() * 6) + .03 * np.sin(th * 5 + r.random() * 6)
    grow = 1 + .06 * np.linspace(0, 1, n)
    px, py = np.cos(th) * rx * wob * grow, np.sin(th) * ry * wob * grow
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    P = np.stack([x + px * c - py * s, y + px * s + py * c], 1)
    m, x0, y0 = _stroke_mask([P], thick, ease_out(k))
    _marker(f, m, x0, y0, alpha); return f

def arrow(f, t, p0, p1, t0, dur=6, bend=.18, thick=8, dash=(26, 16), head=34, alpha=1.):
    """dashed red marker arrow p0→p1 along a gentle curve, draws on in 6 f; the head appears as the line lands."""
    k = fr(t, t0) / dur
    if k <= 0: return f
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    d = p1 - p0; nrm = np.array([-d[1], d[0]]) * bend
    u = np.linspace(0, 1, 60)[:, None]
    P = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * (p0 + d / 2 + nrm) + u ** 2 * p1
    e = ease_out(k)
    m, x0, y0 = _stroke_mask([P[:-3]], thick, e, dash=dash)
    _marker(f, m, x0, y0, alpha)
    hk = clamp((k - .7) / .3)
    if hk > 0:
        tang = P[-1] - P[-5]; tang /= np.linalg.norm(tang) + 1e-6; nn = np.array([-tang[1], tang[0]])
        hs = head * lerp(.5, 1, hk)
        H1 = [P[-1] - tang * hs + nn * hs * .62, P[-1], P[-1] - tang * hs - nn * hs * .62]
        m2, x2, y2 = _stroke_mask([np.array(H1)], thick, 1.)
        _marker(f, m2, x2, y2, alpha * hk)
    return f

def strike(f, t, x0, y0, x1, y1, t0, dur=3, thick=11, alpha=1.):
    """red marker strike-through, 3 f, slight upward bow."""
    k = fr(t, t0) / dur
    if k <= 0: return f
    u = np.linspace(0, 1, 30)[:, None]; a, b = np.array([x0, y0], np.float32), np.array([x1, y1], np.float32)
    P = a + (b - a) * u + np.array([0, -6], np.float32) * np.sin(u * np.pi)
    m, mx, my = _stroke_mask([P], thick, ease_out(k)); _marker(f, m, mx, my, alpha); return f

# ============================================================ reticle
def reticle(f, t, x, y, t_lock, size=230, col=RED, alpha=1.):
    """lock-on: scale 2.2→1 over the 10 f BEFORE t_lock (ease_out, no spin); at t_lock brackets snap in 4 px,
    2 f white lock flash. Pair with shake_at(t, [(t_lock, 6)])."""
    k = (fr(t, t_lock) + 10) / 10.
    if k <= 0: return f
    s = lerp(2.2, 1., ease_out(k)); a_in = clamp(k * 3)
    kl = fr(t, t_lock)
    R = int(size * s / 2); P = R + 40
    ss = 2; m = np.zeros((2 * P * ss, 2 * P * ss), np.uint8); c = P * ss
    th = max(2, int(5 * ss))
    cv2.circle(m, (c, c), int(R * .62 * ss), 255, th, cv2.LINE_AA)
    for ang in (0, 90, 180, 270):          # cross ticks
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        cv2.line(m, (int(c + ca * R * .40 * ss), int(c + sa * R * .40 * ss)), (int(c + ca * R * .80 * ss), int(c + sa * R * .80 * ss)), 255, th, cv2.LINE_AA)
    cv2.circle(m, (c, c), 3 * ss, 255, -1, cv2.LINE_AA)
    pull = 4 * ease_out(clamp(kl / 2.)) if kl >= 0 else 0
    b = R - pull; bl = R * .32
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = c + sx * b * ss, c + sy * b * ss
            cv2.line(m, (int(cx), int(cy)), (int(cx - sx * bl * ss), int(cy)), 255, th + ss, cv2.LINE_AA)
            cv2.line(m, (int(cx), int(cy)), (int(cx), int(cy - sy * bl * ss)), 255, th + ss, cv2.LINE_AA)
    mask = _ss_down(m, ss)
    colr = col
    if 0 <= kl < 2: colr = col * (1 - .7) + np.ones(3, np.float32) * .7
    over(f, rgba_of(mask, colr), x - P, y - P, alpha * a_in, shadow=(0, 2, 3, .35))
    if 0 <= kl < 4:                         # lock flash ring
        fk = kl / 4.
        rr = np.zeros((2 * P, 2 * P), np.float32)
        cv2.circle(rr, (P, P), int(R * (.62 + .5 * fk)), 1., 3, cv2.LINE_AA)
        over(f, rgba_of(cv2.GaussianBlur(rr, (0, 0), 1.5), np.ones(3, np.float32)), x - P, y - P, (1 - fk) * .9, blend='add')
    if kl >= 0:
        a, bl_, xp = _text_alpha('LOCK', 'mono', 26, 2.)
        over(f, rgba_of(a, col), x + R * .55, y + R + 10 - bl_, alpha * clamp(kl / 2.), shadow=(0, 2, 3, .4))
    return f

# ============================================================ checklist
def checklist(f, t, items, ticks, x=W / 2, y=1420, w=760, t_in=None, size=40, title=None):
    """card fixed on screen (ink mono on cream); items = list of str; ticks = list of times (or None) per item;
    each ✓ strokes on over 6 f in red marker. t_in: card rises 8 f ease_out (None = already there)."""
    k = 1. if t_in is None else ease_out(fr(t, t_in) / 8.)
    if k <= 0: return f
    lh = int(size * 1.7); pad = 36; th_ = int(size * 1.3) if title else 0
    h = pad * 2 + lh * len(items) + th_
    card = np.zeros((h, w, 4), np.float32); card[..., :3] = CREAM; card[..., 3] = .97
    card[:, :8, :3] = TEAL
    yy = pad
    if title:
        a, bl, xp = _text_alpha(title, 'mono', int(size * .7), 2.)
        ys = int(yy + size * .6 - bl); hh = min(a.shape[0], h - max(ys, 0))
        card[max(ys, 0):max(ys, 0) + hh, 40:40 + a.shape[1], :3] = card[max(ys, 0):max(ys, 0) + hh, 40:40 + a.shape[1], :3] * (1 - a[:hh, :, None]) + RED * a[:hh, :, None]
        yy += th_
    boxes = []
    for i, it in enumerate(items):
        cy = yy + i * lh + lh // 2
        bx = 46; bs = int(size * .85)
        cv2.rectangle(card, (bx, cy - bs // 2), (bx + bs, cy + bs // 2), tuple(float(v) for v in INK) + (1.,), 4, cv2.LINE_AA)
        a, bl, xp = _text_alpha(it, 'mono', size)
        tx, ty = bx + bs + 28 - xp, int(cy + size * .36 - bl)
        reg = card[ty:ty + a.shape[0], tx:tx + a.shape[1]]
        aa = a[:reg.shape[0], :reg.shape[1], None]; reg[..., :3] = reg[..., :3] * (1 - aa) + INK * aa
        boxes.append((bx, cy, bs))
    X0, Y0 = x - w / 2, y - h / 2 + (1 - k) * 260
    over(f, card, X0, Y0, clamp(k * 1.5), shadow=(4, 14, 16, .45))
    for (bx, cy, bs), tk in zip(boxes, ticks):
        if tk is None: continue
        kt = fr(t, tk) / 6.
        if kt <= 0: continue
        p = np.array([[bx + bs * .12, cy + bs * .02], [bx + bs * .42, cy + bs * .38], [bx + bs * 1.15, cy - bs * .75]], np.float32)
        p += [X0, Y0]
        u = np.linspace(0, 1, 12)[:, None]
        P = np.concatenate([p[0] + (p[1] - p[0]) * u, p[1] + (p[2] - p[1]) * u[1:]], 0)
        m, mx, my = _stroke_mask([P], 10, ease_out(kt)); _marker(f, m, mx, my)
    return f

# ============================================================ data scenes (teal-black)
@functools.lru_cache(1)
def _data_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = 1 - .55 * np.clip(((xx / W - .5) ** 2 + (yy / H - .5) ** 2) * 1.6, 0, 1)
    bg = TBLACK[None, None] * (.75 + .5 * v[..., None])
    return bg.astype(np.float32)

def data_bg(f):
    f[:] = _data_bg(); return f

@functools.lru_cache(8)
def emu_icon(size=72):
    """simple vector emu silhouette (alpha mask, size x size): side view facing right."""
    ss = 6; S = size * ss; m = np.zeros((S, S), np.uint8)
    def P(x, y): return (int(x * S), int(y * S))
    cv2.ellipse(m, P(.42, .50), (int(.27 * S), int(.17 * S)), -8, 0, 360, 255, -1, cv2.LINE_AA)       # body
    cv2.ellipse(m, P(.20, .47), (int(.10 * S), int(.13 * S)), 25, 0, 360, 255, -1, cv2.LINE_AA)       # tail fluff
    neck = np.array([P(.58, .42), P(.66, .26), P(.69, .12), P(.75, .12), P(.73, .27), P(.67, .46)], np.int32)
    cv2.fillPoly(m, [neck], 255, cv2.LINE_AA)
    cv2.ellipse(m, P(.725, .11), (int(.055 * S), int(.045 * S)), 0, 0, 360, 255, -1, cv2.LINE_AA)  # head
    beak = np.array([P(.76, .09), P(.86, .125), P(.76, .14)], np.int32); cv2.fillPoly(m, [beak], 255, cv2.LINE_AA)
    t_ = int(.035 * S)
    cv2.line(m, P(.40, .62), P(.37, .80), 255, t_, cv2.LINE_AA); cv2.line(m, P(.37, .80), P(.40, .95), 255, t_, cv2.LINE_AA)
    cv2.line(m, P(.50, .62), P(.55, .80), 255, t_, cv2.LINE_AA); cv2.line(m, P(.55, .80), P(.52, .95), 255, t_, cv2.LINE_AA)
    cv2.line(m, P(.40, .95), P(.46, .96), 255, int(t_ * .8), cv2.LINE_AA); cv2.line(m, P(.52, .95), P(.58, .96), 255, int(t_ * .8), cv2.LINE_AA)
    return cv2.resize(m.astype(np.float32) / 255., (size, size), interpolation=cv2.INTER_AREA)

def crowd(f, t, t0, t_red0=None, t_red1=None, n_red=45, cx=W / 2, cy=1150, cell=88, icon=70, row_stagger=.06,
          bg=True, seed=4, col=CREAM):
    """10x10 emu-icon grid on teal-black. rows pop in from t0 (row_stagger s apart, back_out 5 f each);
    n_red random icons turn red between t_red0..t_red1 with 4 f fades."""
    if bg: data_bg(f)
    ic = emu_icon(icon)
    r = np.random.default_rng(seed); order = r.permutation(100)[:n_red]
    tr = {}
    if t_red0 is not None:
        times = np.sort(r.uniform(t_red0, t_red1, n_red)); tr = {int(i): float(tt) for i, tt in zip(order, times)}
    x0, y0 = cx - cell * 4.5, cy - cell * 4.5
    for j in range(10):
        k = fr(t, t0 + j * row_stagger) / 5.
        if k <= 0: continue
        s = back_out(clamp(k), 2.0)
        for i in range(10):
            idx = j * 10 + i
            c = col
            if idx in tr:
                kr = clamp(fr(t, tr[idx]) / 4.); c = col * (1 - kr) + RED * kr
            img = rgba_of(ic, c)
            if s > .02:
                put(f, img, x0 + i * cell, y0 + j * cell + (1 - clamp(k)) * 20, s, 0., alpha=clamp(k * 2))
    return f

# --- Australia (lon, lat), clockwise from Cape York; rough but recognisable
AUS = [(142.5, -10.7), (143.8, -14.0), (145.3, -15.0), (146.3, -18.9), (149.0, -20.5), (150.8, -23.0), (153.2, -25.5),
       (153.6, -28.2), (153.1, -31.0), (152.0, -32.8), (150.8, -34.6), (150.0, -37.5), (147.8, -37.9), (146.3, -39.1),
       (144.8, -38.3), (143.2, -38.7), (140.6, -38.0), (139.6, -37.0), (139.8, -35.9), (138.1, -35.6), (138.5, -34.6),
       (137.8, -34.2), (137.5, -35.1), (136.8, -35.3), (136.0, -34.8), (135.6, -34.9), (134.2, -32.8), (131.2, -31.5),
       (128.9, -31.7), (126.0, -32.3), (124.0, -33.0), (123.5, -33.9), (121.0, -33.8), (119.0, -34.4), (117.9, -35.1),
       (116.6, -35.0), (115.0, -34.3), (115.1, -33.6), (115.7, -33.3), (115.8, -32.0), (115.0, -29.5), (114.6, -28.5),
       (113.4, -26.5), (113.9, -26.0), (113.4, -24.5), (113.7, -22.3), (114.6, -21.8), (116.7, -20.6), (118.8, -20.3),
       (121.0, -19.5), (122.2, -18.0), (123.6, -16.4), (125.0, -14.6), (126.9, -13.7), (128.2, -14.9), (129.6, -14.9),
       (130.0, -13.2), (130.6, -12.3), (132.0, -11.4), (132.6, -12.1), (134.0, -11.9), (135.9, -12.2), (136.8, -12.2),
       (136.5, -13.4), (135.6, -14.8), (137.7, -16.2), (139.3, -17.4), (140.8, -17.4), (141.6, -15.0), (141.5, -12.5),
       (142.5, -10.7)]
TAS = [(144.6, -40.7), (148.3, -40.9), (148.3, -42.2), (147.0, -43.6), (145.9, -43.4), (145.2, -42.2), (144.6, -40.7)]
WHEATBELT = [(115.9, -29.0), (117.5, -28.6), (119.5, -30.2), (120.0, -32.0), (119.5, -33.6), (117.5, -34.3), (116.2, -33.4), (115.9, -31.5)]
EMU_WAR_PIN = (118.3, -31.0)      # Campion district, WA wheatbelt

def _proj(lon, lat):              # equirectangular with cos-lat squash, in "map px" at z=1 (Australia ≈ 960 wide)
    return (lon - 133.5) * 23.0, -(lat + 26.5) * 23.0 * 1.12

@functools.lru_cache(1)
def _led_dots():
    def poly(P):
        c = np.array(P, np.float32).reshape(-1, 1, 2)
        class _P:
            def contains_points(self, pts): return np.array([cv2.pointPolygonTest(c, (float(a), float(b)), False) >= 0 for a, b in pts])
        return _P()
    pa, pt, pw = poly(AUS), poly(TAS), poly(WHEATBELT)
    step = .62
    lons, lats = np.meshgrid(np.arange(112, 155, step), np.arange(-44, -10, step * .9))
    pts = np.stack([lons.ravel(), lats.ravel()], 1)
    inside = pa.contains_points(pts) | pt.contains_points(pts)
    pts = pts[inside]; wb = pw.contains_points(pts)
    xy = np.array([_proj(a, b) for a, b in pts], np.float32)
    return xy, wb, pts

def ledmap(f, t, t0, t1, t_pin, z1=3.0, target=EMU_WAR_PIN, cy=1060, bg=True):
    """dotted LED map of Australia (teal dots on black). camera zooms z 1→z1 (ease_io t0..t1) onto `target`;
    red pin drops at t_pin (back_out 0.3 s) with a ring pulse every 0.6 s; wheatbelt dots turn ochre outward from the pin."""
    if bg: data_bg(f)
    xy, wb, ll = _led_dots()
    k = ease_io((t - t0) / max(t1 - t0, 1e-3))
    z = lerp(1., z1, k); tx, ty = _proj(*target)
    camx, camy = lerp(0, tx, k), lerp(0, ty, k)
    sx = W / 2 + (xy[:, 0] - camx) * z; sy = cy + (xy[:, 1] - camy) * z
    ss = 2; L = np.zeros((H * ss // 2, W * ss // 2), np.float32)   # half-res at ss=2 = full res
    Lo = np.zeros_like(L)
    rad = 5.4 * z ** .85
    kp = t - t_pin
    d_pin = np.hypot(xy[:, 0] - tx, xy[:, 1] - ty)
    for i in range(len(xy)):
        x_, y_ = sx[i], sy[i]
        if x_ < -20 or x_ > W + 20 or y_ < -20 or y_ > H + 20: continue
        tw = .82 + .18 * math.sin(t * 3 + i * 1.7)
        ochre = wb[i] and kp > 0 and kp * 900 > d_pin[i]
        tgt = Lo if ochre else L
        cv2.circle(tgt, (int(x_ * 16), int(y_ * 16)), max(1, int(rad * 16)), float(tw), -1, cv2.LINE_AA, shift=4)
    glow = cv2.GaussianBlur(cv2.resize(L, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3)
    glowo = cv2.GaussianBlur(cv2.resize(Lo, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3)
    gl = cv2.resize(glow, (W, H)); glo = cv2.resize(glowo, (W, H))
    f += (gl[..., None] * TEAL * .9 + glo[..., None] * OCHRE * .9)
    a = L[..., None]; f[:] = f * (1 - a * .9) + (TEAL * 1.15) * a * .9
    a = Lo[..., None]; f[:] = f * (1 - a) + (OCHRE * 1.1) * a
    np.clip(f, 0, 1, out=f)
    if kp > 0:
        px, py = W / 2 + (tx - camx) * z, cy + (ty - camy) * z
        drop = back_out(clamp(kp / .3), 1.6)
        pyy = py - (1 - drop) * 140
        # pulsing rings
        for n in range(4):
            pk = (kp - n * .6) / .9
            if 0 < pk < 1:
                rr = np.zeros((420, 420), np.float32)
                cv2.ellipse(rr, (210, 210), (int(30 + 170 * ease_out(pk)), int((30 + 170 * ease_out(pk)) * .45)), 0, 0, 360, 1., 4, cv2.LINE_AA)
                over(f, rgba_of(rr, RED), px - 210, py - 210, (1 - pk) * .9)
        pin = np.zeros((130, 90), np.uint8)
        cv2.circle(pin, (45, 42), 34, 255, -1, cv2.LINE_AA)
        cv2.fillPoly(pin, [np.array([[16, 62], [74, 62], [45, 124]], np.int32)], 255, cv2.LINE_AA)
        pa_ = pin.astype(np.float32) / 255.
        img = rgba_of(pa_, RED)
        hole = np.zeros((130, 90), np.float32); cv2.circle(hole, (45, 42), 13, 1., -1, cv2.LINE_AA)
        img[..., :3] = img[..., :3] * (1 - hole[..., None]) + CREAM * hole[..., None]
        put(f, img, px, pyy, 1., 0, anchor=(.5, .96), alpha=clamp(kp * 15), shadow=dict(dx=6, dy=8, blur=6, a=.6))
    return f

# ============================================================ calendar (tear-off)
@functools.lru_cache(64)
def _cal_page(day, w=300, h=330):
    p = np.zeros((h, w, 4), np.float32); p[..., :3] = hexc('F4F1EA'); p[..., 3] = 1
    p[:int(h * .26), :, :3] = RED
    a, bl, xp = _text_alpha('NOV 1932', 'mono', 34, 3.)
    p[int(h * .13) - bl + 12:int(h * .13) - bl + 12 + a.shape[0], (w - a.shape[1]) // 2:(w + a.shape[1]) // 2, :3] = \
        p[int(h * .13) - bl + 12:int(h * .13) - bl + 12 + a.shape[0], (w - a.shape[1]) // 2:(w + a.shape[1]) // 2, :3] * (1 - a[..., None]) + CREAM * a[..., None]
    a, bl, xp = _text_alpha(str(day), 'bebas', 210)
    y0 = int(h * .26 + (h * .74) / 2 + 72 - bl)
    sl = p[y0:y0 + a.shape[0], (w - a.shape[1]) // 2:(w - a.shape[1]) // 2 + a.shape[1]]
    aa = a[:sl.shape[0], :sl.shape[1], None]; sl[..., :3] = sl[..., :3] * (1 - aa) + INK * aa
    for xx in range(24, w - 10, 34):            # binding holes
        cv2.circle(p, (xx, 10), 5, (0, 0, 0, 0), -1, cv2.LINE_AA)
    return p

def calendar(f, t, x, y, d0, d1, t0, t1, scale=1., alpha=1.):
    """tear-off pad: pages d0→d1 tear off between t0..t1 (first ones every ~2 f, slowing to land on d1);
    each torn page flips up and away over 7 f."""
    n = d1 - d0
    times = [t0 + (t1 - t0) * (1 - (1 - (i + 1) / n) ** 1.0) ** 1.6 for i in range(n)] if n > 0 else []
    # stack: underlying pages
    shown = d0 + sum(1 for tt in times if t >= tt)
    put(f, _cal_page(min(shown + 1, d1) if shown < d1 else d1), x + 6 * scale, y + 6 * scale, scale, 0, alpha=alpha * .6,
        shadow=dict(dx=4, dy=10, blur=10, a=.35))
    put(f, _cal_page(shown), x, y, scale, 0, alpha=alpha, shadow=dict(dx=4, dy=10, blur=10, a=.4))
    for i, tt in enumerate(times):
        k = fr(t, tt) / 7.
        if 0 < k < 1:
            e = ease_in(k) * .6 + ease_out(k) * .4
            put(f, _cal_page(d0 + i), x + 160 * e * scale, y - 420 * e * scale, scale * lerp(1, .85, e), lerp(0, 28, e),
                anchor=(.5, .5), alpha=alpha * (1 - k ** 2), sq=(1., lerp(1, .35, e)), motion=(20, -60) if k < .6 else None)
    return f

# ============================================================ race bars
def racebars(f, t, t0, t_over, t1=None, y=1500, x0=150, w=780, labels=('EMUS', 'TRUCK')):
    """teal-black strip; EMUS vs TRUCK bars grow from t0; EMUS overtakes at t_over (bar turns red, flash)."""
    t1 = t1 or t_over + .8
    strip = np.zeros((300, W, 4), np.float32); strip[..., :3] = TBLACK; strip[..., 3] = .97
    over(f, strip, 0, y - 150, 1., shadow=(0, 8, 14, .4))
    u = clamp((t - t0) / (t1 - t0)); uo = (t_over - t0) / (t1 - t0)
    truck = .62 * ease_out(clamp(u / max(uo, .05) * .85)) + .1 * clamp((u - uo) / (1 - uo))
    # emus: slower start, accelerate, equal truck at uo
    tr_o = .62 * ease_out(.85)
    emus = tr_o * (u / max(uo, 1e-3)) ** 1.8 if u <= uo else tr_o + (1. - tr_o) * ease_out((u - uo) / (1 - uo))
    ko = clamp(fr(t, t_over) / 4.)
    for i, (lab, val) in enumerate(zip(labels, (emus, truck))):
        yy = y - 60 + i * 110
        a, bl, xp = _text_alpha(lab, 'mono', 34, 2.)
        over(f, rgba_of(a, CREAM), x0 - xp, yy - 18 - bl - 6, .9)
        bw = int(w * clamp(val)) if val > 0 else 0
        track = np.zeros((26, w, 4), np.float32); track[..., :3] = CREAM; track[..., 3] = .08
        over(f, track, x0, yy - 4, 1.)
        if bw > 1:
            col = (TEAL * (1 - ko) + RED * ko) if i == 0 else CREAM * .8
            b = np.zeros((26, bw, 4), np.float32); b[..., :3] = col; b[..., 3] = 1
            over(f, b, x0, yy - 4, 1.)
    if 0 <= fr(t, t_over) < 6:
        fl = np.zeros((300, W, 4), np.float32); fl[..., :3] = RED; fl[..., 3] = .25 * (1 - fr(t, t_over) / 6)
        over(f, fl, 0, y - 150, 1., blend='add')
    return f

# ============================================================ peel (card breaks into 18 pieces)
@functools.lru_cache(8)
def _peel_pieces(key, h, w, n=18, seed=5):
    r = np.random.default_rng(seed)
    pts = np.stack([r.uniform(0, w, n), r.uniform(0, h, n)], 1)
    # Voronoi labels on a coarse grid
    yy, xx = np.mgrid[0:h, 0:w]
    lab = np.argmin((xx[..., None] - pts[:, 0]) ** 2 + (yy[..., None] - pts[:, 1]) ** 2, axis=2)
    return lab, pts

def peel(f, t, img, x, y, t0, dur=.5, rot=-4., seed=5):
    """the card img (RGBA) breaks into 18 Voronoi pieces that fly up-left with spin, motion blur and fade;
    starts staggered from the top-left corner over `dur` s; each piece lives 0.45 s."""
    h, w = img.shape[:2]
    if t < t0:
        put(f, img, x, y, 1., rot, shadow=dict(dx=6, dy=16, blur=18, a=.5)); return f
    sc = .25
    lab, pts = _peel_pieces(id(img) if False else (h, w), int(h * sc), int(w * sc), 18, seed)
    lab = cv2.resize(lab.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    pts = pts / sc
    r = np.random.default_rng(seed + 1)
    order = np.argsort(pts[:, 0] + pts[:, 1])            # top-left pieces go first
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    for rank, i in enumerate(order):
        st = t0 + dur * rank / 18.; life = .45
        k = (t - st) / life
        if k >= 1: continue
        ys, xs = np.where(lab == i)
        if len(ys) == 0: continue
        y0_, y1_, x0_, x1_ = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pc = img[y0_:y1_, x0_:x1_].copy(); pc[..., 3] *= (lab[y0_:y1_, x0_:x1_] == i)
        pcx, pcy = (x0_ + x1_) / 2 - w / 2, (y0_ + y1_) / 2 - h / 2
        bx, by = x + pcx * c - pcy * s, y + pcx * s + pcy * c
        if k <= 0:
            put(f, pc, bx, by, 1., rot, shadow=dict(dx=6, dy=16, blur=18, a=.5)); continue
        e = ease_in(k)
        vx, vy = -r.uniform(500, 900), -r.uniform(900, 1500)
        spin = r.uniform(-260, 260)
        px, py = bx + vx * e, by + vy * e
        e2 = ease_in(min(1, k + 1 / (life * FPS)))
        mot = ((vx * (e2 - e)) * .7, (vy * (e2 - e)) * .7)
        put(f, pc, px, py, lerp(1, 1.12, e), rot + spin * e, alpha=1 - k ** 1.5, motion=mot,
            shadow=dict(dx=10 + 40 * e, dy=20 + 60 * e, blur=12 + 20 * e, a=.4 * (1 - k)))
    return f

# ============================================================ shock / flashes
def shock(f, t, x, y, t_hit, r0=120, r1=375):
    """gold ring 120→375 px in 6 f (ease_out, thinning, fading) + warm white flash (peak frame 0, gone by 5 f)."""
    k = fr(t, t_hit)
    if k < 0: return f
    if k < 6:
        u = k / 6.; R = lerp(r0, r1, ease_out(u)); P = int(R + 40)
        m = np.zeros((2 * P, 2 * P), np.float32)
        cv2.circle(m, (P, P), int(R), 1., max(2, int(lerp(26, 4, u))), cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), lerp(1.5, 4, u))
        over(f, rgba_of(m, GOLD), x - P, y - P, 1 - u ** 2, blend='add')
        over(f, rgba_of(cv2.GaussianBlur(m, (0, 0), 14), GOLD), x - P, y - P, (1 - u) * .8, blend='add')
    if k < 5:
        a = (1 - k / 5.) ** 1.6 * .85
        f[:] = f * (1 - a) + hexc('FFF1D6') * a
    return f

DIP = [1, .55, .08, .25, .5, .75, .92, 1]
def dip_black(f, t, t0):
    """7-frame dip to black (ameba): gains [1,.55,.08,.25,.5,.75,.92,1] per frame from t0."""
    i = int(round(fr(t, t0)))
    if 0 <= i < len(DIP): f *= DIP[i]
    return f

def cream_flash(f, t, t0, hold=2, fade=8):
    """#FDF6E3 flash: 2 f full hold, then 8 f fade (ease_in on the alpha)."""
    k = fr(t, t0)
    if k < 0 or k >= hold + fade: return f
    a = 1. if k < hold else 1 - ease_out((k - hold) / fade)
    f[:] = f * (1 - a) + FLASH * a; return f

# ============================================================ camera helpers (return zoom / values)
def push(t, t0, t1, z0=1.0, z1=1.07):
    """default slow eased push (video8: 1.04–1.10 over the shot)."""
    return lerp(z0, z1, ease_io((t - t0) / max(t1 - t0, 1e-3)))

def snap(t, t0, A, dur=6):
    """mehndi snap: z = 1 + A*(1-(1-u)^5) over 6 f, then dead hold. Use snap_blur for frames 1–2."""
    u = clamp(fr(t, t0) / dur)
    return 1 + A * (1 - (1 - u) ** 5) if t >= t0 else 1.

def crash(t, t0, z1=2.2, dur=7):
    """alakshmi crash push z 1→2.2 in 7 f ease_out, lands dead."""
    return lerp(1., z1, ease_out(fr(t, t0) / dur)) if t >= t0 else 1.

def zoom_through(t, t0, z1=1.6, dur=6):
    """yamuna/kaliya zoom-through: ease_in 1→1.6 over 6 f (hard cut after; next shot: pull_in(t, cut, 15))."""
    return lerp(1., z1, ease_in(fr(t, t0) / dur)) if t >= t0 else 1.

def pull_in(t, t0, z0=1.35, dur=15):
    """incoming shot after a zoom-through / speed hand-off: z0→1 ease_out over dur f (motion continues across the cut)."""
    return lerp(z0, 1., ease_out(fr(t, t0) / dur)) if t >= t0 else z0

def pullout(t, t0, z0=1.8, dur=30):
    """reveal at shot start: z 1.8→1.0 ease_out 30 f."""
    return lerp(z0, 1., ease_out(fr(t, t0) / dur)) if t >= t0 else z0

def movehold(t, keys):
    """keys = [(t, value, ease_fn_or_None), ...] sorted by time; value = float or tuple.
    Between key i and i+1 the value moves with key i+1's ease (default ease_io); equal values = hold."""
    if t <= keys[0][0]: return keys[0][1]
    for (ta, va, _), (tb, vb, eb) in zip(keys, keys[1:]):
        if t <= tb:
            u = (eb or ease_io)((t - ta) / max(tb - ta, 1e-6))
            if isinstance(va, (tuple, list)): return tuple(lerp(a, b, u) for a, b in zip(va, vb))
            return lerp(va, vb, u)
    return keys[-1][1]

def zoom_frame(f, z, cx=W / 2, cy=H / 2, ox=0., oy=0., rot=0.):
    """scale an already-composited frame about (cx,cy) by z (+offset, roll deg). For plates prefer core.view(z=...)."""
    if abs(z - 1) < 1e-4 and abs(ox) < .01 and abs(oy) < .01 and abs(rot) < 1e-3: return f
    M = cv2.getRotationMatrix2D((cx, cy), rot, z); M[0, 2] += ox; M[1, 2] += oy
    f[:] = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); return f

def snap_blur(f, z_prev, z_now, cx=W / 2, cy=H / 2, n=6):
    """radial zoom blur between two zoom levels (use on frames 1–2 of a snap/crash or the first frame after a cut)."""
    if abs(z_now - z_prev) < .01: return f
    acc = np.zeros_like(f)
    for i in range(n):
        s = lerp(z_prev / z_now, 1., i / (n - 1))
        M = cv2.getRotationMatrix2D((cx, cy), 0, s)
        acc += cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f[:] = acc / n; return f
