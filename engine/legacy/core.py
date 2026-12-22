# Emu War ANIMATED - core 2.5D engine (float32 numpy/cv2), 1080x1920.
# Adapted from the teaching pack (teachpack/demo/demo.py + pipeline/actions.py: light, bend, split_hinge, hinge,
# hinge_blur, motion_blur, shake_at, put/comp_rgba, finish) and our emuwar/ew.py (plate depth view, history finish).
import math, os, json, functools
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage

W, H, FPS = 1080, 1920, 30
import os as _os
ENGINE = _os.path.dirname(_os.path.abspath(__file__))
JOB = _os.environ.get('JOB_DIR', '.').rstrip('/') + '/'
D = JOB
PL = D + 'plates/'
SP = D + 'sprites/'
cv2.setNumThreads(1)

def clamp(x, a=0., b=1.): return a if x < a else b if x > b else x
def lerp(a, b, k): return a + (b - a) * k
def ease_io(t): t = clamp(t); return 4 * t ** 3 if t < .5 else 1 - (-2 * t + 2) ** 3 / 2
def ease_out(t): t = clamp(t); return 1 - (1 - t) ** 3
def ease_in(t): t = clamp(t); return t * t * t
def back_out(t, s=1.70158): t = clamp(t) - 1; return 1 + t * t * ((s + 1) * t + s)
def smooth(t): t = clamp(t); return t * t * (3 - 2 * t)
def damp(t, f=14., d=7.):     # damped oscillation 1..0 (for settles / bounces)
    return math.exp(-d * t) * math.cos(f * t) if t >= 0 else 0.

# ---------------------------------------------------------------- cut-outs
def clean_edges(im):
    """teachpack load(): erode alpha 1 px, blur 0.8 px, pull fringe colour from the interior (no halo), despill."""
    im = im.astype(np.float32).copy()
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    lim = np.maximum(r, b); im[..., 1] = np.where(g > lim, lim + (g - lim) * .1, g)
    a = cv2.GaussianBlur(cv2.erode(im[..., 3], np.ones((3, 3), np.uint8)), (0, 0), .8)
    inner = cv2.erode((a > .5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    num = cv2.GaussianBlur(im[..., :3] * inner[..., None], (0, 0), 3); den = cv2.GaussianBlur(inner, (0, 0), 3)[..., None] + 1e-4
    edge = ((1 - inner) * (a > .02))[..., None]
    im[..., :3] = im[..., :3] * (1 - edge) + np.where(den > .05, num / den, im[..., :3]) * edge
    im[..., 3] = a
    return im

def bleed(im, iters=6):
    """push colour from opaque pixels outward into transparent ones (alpha unchanged), so any later straight-alpha
    resample, warp or blur never mixes in black."""
    im = im.copy(); a = im[..., 3:4]
    known = (a > .5).astype(np.float32)
    rgb = im[..., :3] * known; k = known.copy()
    acc_r, acc_k = rgb.copy(), k.copy()
    for i in range(iters):
        s_ = 2 ** i
        acc_r = acc_r + cv2.GaussianBlur(rgb, (0, 0), s_) ; acc_k = acc_k + cv2.GaussianBlur(k, (0, 0), s_)[..., None]
    fill = acc_r / np.maximum(acc_k, 1e-5)
    w = np.clip(a * 2, 0, 1)            # keep the real colour where alpha is solid
    im[..., :3] = im[..., :3] * w + fill * (1 - w)
    return im

def close_slivers(a, px=2):
    """fill 1-4 px keying slivers/pinholes INSIDE a matte (between overlapping parts), leave real gaps alone."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    c = cv2.morphologyEx(a, cv2.MORPH_CLOSE, k)
    return np.maximum(a, c)

WARM_KEY = np.array([1.0, .93, .78], np.float32)
WARM_RIM = np.array([1.0, .74, .44], np.float32)
def light(rgba, sun=(-1., -1.), key=.28, rim=.40, ao=.34, amb=(1.03, 1.0, .93), edge_px=None):
    """warm sepia version of teachpack light(): warm key from the plate's sun side, WARM rim on the
    edges facing away from the sun (bounce off red dirt), darker underside (AO)."""
    rgb, a = rgba[..., :3].copy(), rgba[..., 3]; h, w = a.shape
    e = edge_px or max(2., min(h, w) * .012)
    rgb *= np.array(amb, np.float32)
    sx, sy = sun; n = math.hypot(sx, sy); sx, sy = sx / n, sy / n
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = ((xx / w - .5) * sx + (yy / h - .5) * sy)           # +.5 toward the sun
    rgb *= (1 + key * .9 * proj)[..., None]
    def edge(dx, dy):
        M = np.float32([[1, 0, dx], [0, 1, dy]]); sh = cv2.warpAffine(a, M, (w, h))
        return cv2.GaussianBlur(np.clip(a - sh, 0, 1), (0, 0), max(.8, e * .3)) * a
    kedge = edge(-sx * e, -sy * e)          # edges facing the sun
    redge = edge(sx * e * .8, sy * e * .8)  # edges facing away
    rgb = rgb + kedge[..., None] * WARM_KEY * key * 1.1
    rgb = 1 - (1 - np.clip(rgb, 0, 1)) * (1 - redge[..., None] * WARM_RIM * rim)
    dist = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
    under = np.clip((yy / h - .55) / .45, 0, 1)
    rgb *= (1 - ao * np.clip(under * .7 + np.exp(-dist / max(4, h * .05)) * under, 0, 1))[..., None]
    return np.dstack([rgb, a]).astype(np.float32)

_raw = {}
def raw_cut(name):
    if name not in _raw:
        im = np.asarray(Image.open(SP + name + '.png').convert('RGBA'), np.float32) / 255.
        _raw[name] = im
    return _raw[name]

_cut = {}
def cut(name, width=None, height=None, flip=False, sun=(-1., -1.), lit=True, key=.28, rim=.40, ao=.34, amb=(1.03, 1., .93),
        dark=1.0, blur=0., crop=None):
    """cleaned + relit cut-out at a working size (cached)."""
    k = (name, width, height, flip, sun, lit, key, rim, ao, amb, dark, blur, crop)
    if k in _cut: return _cut[k]
    im = raw_cut(name)
    if crop: h0, w0 = im.shape[:2]; im = im[int(crop[1] * h0):int(crop[3] * h0), int(crop[0] * w0):int(crop[2] * w0)]
    h0, w0 = im.shape[:2]
    s = (width / w0) if width else (height / h0) if height else 1.
    nw, nh = max(2, int(round(w0 * s))), max(2, int(round(h0 * s)))
    pre = np.dstack([im[..., :3] * im[..., 3:4], im[..., 3:4]])
    pre = cv2.resize(pre, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    im = np.dstack([pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4), np.clip(pre[..., 3], 0, 1)])
    if flip: im = im[:, ::-1].copy()
    im = clean_edges(im)
    if lit: im = light(im, sun=sun, key=key, rim=rim, ao=ao, amb=amb)
    if dark != 1.0: im[..., :3] *= dark
    if blur > 0:
        p = int(blur * 3) + 2
        im = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        pre = np.dstack([im[..., :3] * im[..., 3:4], im[..., 3:4]]); pre = cv2.GaussianBlur(pre, (0, 0), blur)
        im = np.dstack([pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4), pre[..., 3]])
    im = np.ascontiguousarray(im, np.float32)
    _cut[k] = im; return im

def from_pil(im):
    return np.asarray(im.convert('RGBA'), np.float32) / 255.

def motion_blur(img, dx, dy):
    """teachpack motion_blur: linear blur along (dx,dy) px, premultiplied, canvas grown so nothing clips."""
    L = int(max(abs(dx), abs(dy)))
    if L < 2: return img, 0
    k = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
    cv2.line(k, (L - int(dx / 2), L - int(dy / 2)), (L + int(dx / 2), L + int(dy / 2)), 1, 1, cv2.LINE_AA); k /= k.sum()
    pre = np.dstack([img[..., :3] * img[..., 3:4], img[..., 3]])
    pre = cv2.copyMakeBorder(pre, L, L, L, L, cv2.BORDER_CONSTANT, value=0)
    pre = cv2.filter2D(pre, -1, k)
    a = pre[..., 3:4]
    return np.dstack([pre[..., :3] / np.maximum(a, 1e-4), a]).astype(np.float32), L

def bend(img, t, amp, freq=.9, start=.35, head_right=True, axis_len=None, phase=0.):
    """teachpack bend(): travelling sine wave, zero at the head, growing toward the tail."""
    if abs(amp) < .3: return img
    h, w = img.shape[:2]; xs = np.arange(w, dtype=np.float32)
    kk = (1 - xs / w) if head_right else (xs / w)
    kk = np.clip((kk - start) / (1 - start), 0, 1) ** 1.6
    dy = amp * kk * np.sin(t * freq * 2 * np.pi - xs / w * 3.0 + phase)
    pad = int(abs(amp)) + 2; img = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)
    mx = np.repeat(xs[None], h + 2 * pad, 0); my = (np.arange(h + 2 * pad, dtype=np.float32)[:, None] - dy[None]).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR)

def sway(img, t, amp, freq=.6, base_frac=1.0, seed=0., vert=True):
    """plant / cloth sway: x displacement grows with height above the base (base at bottom)."""
    if abs(amp) < .2: return img
    h, w = img.shape[:2]
    yy = np.arange(h, dtype=np.float32); kk = np.clip(1 - yy / (h * base_frac), 0, 1) ** 1.5
    xs = np.arange(w, dtype=np.float32)
    dx = amp * kk[:, None] * (np.sin(t * freq * 6.283 + xs[None] / w * 4 + seed) * .7 + .3 * np.sin(t * freq * 2.3 * 6.283 + xs[None] / w * 9 + seed * 2))
    pad = int(abs(amp)) + 2; img2 = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mx = (xs[None] + pad - dx).astype(np.float32); mx = np.pad(mx, ((0, 0), (pad, pad)), mode='edge') + 0
    mx = (np.arange(w + 2 * pad, dtype=np.float32)[None].repeat(h, 0) - np.pad(dx, ((0, 0), (pad, pad)), mode='edge')).astype(np.float32)
    my = np.repeat(yy[:, None], w + 2 * pad, 1).astype(np.float32)
    return cv2.remap(img2, mx, my, cv2.INTER_LINEAR)

def split_hinge(rgba, poly, feather=2.5, overlap=3):
    h, w = rgba.shape[:2]
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [np.array(poly, np.float32).round().astype(np.int32)], 1, cv2.LINE_AA)
    kk = np.ones((2 * overlap + 1, 2 * overlap + 1), np.uint8)
    mp = cv2.GaussianBlur(cv2.dilate(m, kk), (0, 0), feather); mb = cv2.GaussianBlur(cv2.erode(m, kk), (0, 0), feather)
    part = rgba.copy(); part[..., 3] *= mp
    body = rgba.copy(); body[..., 3] *= (1 - mb)
    return body, part

def hinge(part, pivot, angle, pad):
    big = cv2.copyMakeBorder(part, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    M = cv2.getRotationMatrix2D((pivot[0] + pad, pivot[1] + pad), -angle, 1.)
    return cv2.warpAffine(big, M, (big.shape[1], big.shape[0]), flags=cv2.INTER_LINEAR)

def hinge_blur(part, pivot, a0, a1, pad, n=7, bias=1.6):
    acc = None; ws = 0
    for k in range(n):
        u = k / (n - 1); wg = (u + .15) ** bias
        im = hinge(part, pivot, lerp(a0, a1, u), pad)
        pre = np.dstack([im[..., :3] * im[..., 3:4], im[..., 3:4]]) * wg
        acc = pre if acc is None else acc + pre; ws += wg
    acc /= ws; a = acc[..., 3:4]
    return np.dstack([acc[..., :3] / np.maximum(a, 1e-4), a]).astype(np.float32)

def stack(layers):
    out = np.zeros_like(layers[0])
    for L in layers:
        a = L[..., 3:4]; oa = out[..., 3:4]; na = a + oa * (1 - a)
        out[..., :3] = (L[..., :3] * a + out[..., :3] * oa * (1 - a)) / np.maximum(na, 1e-5); out[..., 3:4] = na
    return out

def shake_at(t, hits, amp=16, decay=7., freq=(23, 29, 17)):
    """teachpack shake_at: damped, non-repeating (dx, dy, roll)."""
    dx = dy = rr = 0.
    for h in hits:
        th, a = (h if isinstance(h, tuple) else (h, amp))
        if t >= th:
            e = math.exp(-(t - th) * decay) * a
            dx += e * math.sin((t - th) * freq[0] * 3.14 + 1.3); dy += e * .7 * math.sin((t - th) * freq[1] * 3.14)
            rr += e * .04 * math.sin((t - th) * freq[2] * 3.14)
    return dx, dy, rr

def float_cam(t, ax=9., ay=7., seed=0.):
    """slow living float, different sines on x and y."""
    return (ax * (math.sin(t * .53 + seed) * .7 + .3 * math.sin(t * 1.31 + 2 * seed)),
            ay * (math.sin(t * .41 + 1.7 + seed) * .7 + .3 * math.sin(t * 1.07 + seed)))

# ---------------------------------------------------------------- compositing
def put(f, img, x, y, s=1., rot=0., anchor=(.5, .5), alpha=1., motion=None, shadow=None, sq=(1., 1.), wrap=0.):
    """composite float RGBA at screen (x,y) (anchor = fraction of the image). ROI only.
    motion=(dx,dy) px/frame -> straight blur; shadow=dict(dx,dy,blur,a) drop/contact shadow from the alpha.
    sq = squash (sx, sy) about the anchor."""
    if alpha <= 0.003: return
    h, w = img.shape[:2]
    ax, ay = w * anchor[0], h * anchor[1]
    sx, sy = s * sq[0], s * sq[1]
    c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    M = np.float32([[c * sx, -sn * sy, 0], [sn * sx, c * sy, 0]])
    M[0, 2] = x - (M[0, 0] * ax + M[0, 1] * ay); M[1, 2] = y - (M[1, 0] * ax + M[1, 1] * ay)
    L = 0
    if motion is not None and max(abs(motion[0]), abs(motion[1])) >= 2:
        L = int(max(abs(motion[0]), abs(motion[1])))
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float32) @ M.T
    pad = L + 2
    sb = 0
    if shadow: sb = int(shadow.get('blur', 10) * 2.5 + abs(shadow.get('dx', 0)) + abs(shadow.get('dy', 0))) + 2
    P = pad + sb
    x0 = int(max(0, math.floor(corners[:, 0].min()) - P)); x1 = int(min(W, math.ceil(corners[:, 0].max()) + P))
    y0 = int(max(0, math.floor(corners[:, 1].min()) - P)); y1 = int(min(H, math.ceil(corners[:, 1].max()) + P))
    if x1 <= x0 or y1 <= y0: return
    M2 = M.copy(); M2[0, 2] -= x0; M2[1, 2] -= y0
    # premultiplied warp: transparent pixels carry no colour, so bilinear filtering can never pull a dark matte in
    pre = np.dstack([img[..., :3] * img[..., 3:4], img[..., 3:4]])
    pre = cv2.warpAffine(pre, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = np.dstack([pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4), np.clip(pre[..., 3], 0, 1)]).astype(np.float32)
    out[..., :3] = np.where(pre[..., 3:4] > 1e-3, out[..., :3], 0)
    if L >= 2:
        out, LL = motion_blur(out, motion[0], motion[1]); out = out[LL:-LL, LL:-LL]
    reg = f[y0:y1, x0:x1]
    a = out[..., 3:4] * alpha
    if shadow:
        sa = out[..., 3]
        Ms = np.float32([[1, 0, shadow.get('dx', 0)], [0, 1, shadow.get('dy', 0)]])
        if shadow.get('squash'): Ms = np.float32([[1, shadow.get('skew', 0), shadow.get('dx', 0)], [0, shadow['squash'], shadow.get('dy', 0)]])
        sa = cv2.warpAffine(sa, Ms, (sa.shape[1], sa.shape[0]))
        sa = cv2.GaussianBlur(sa, (0, 0), max(.5, shadow.get('blur', 10))) * shadow.get('a', .4) * alpha
        reg *= (1 - sa[..., None] * np.array([.85, .72, .58], np.float32))
    if wrap > 0:     # light wrap: the blurred background bleeds into the cut-out's outer 2-4 px, so edges sit IN the plate
        bgb = cv2.GaussianBlur(reg, (0, 0), 6)
        aa = out[..., 3]
        rim_ = np.clip(aa - cv2.GaussianBlur(cv2.erode(aa, np.ones((5, 5), np.uint8)), (0, 0), 2.), 0, 1)[..., None]
        out[..., :3] = out[..., :3] * (1 - rim_ * wrap) + bgb * rim_ * wrap
        a = cv2.GaussianBlur(aa, (0, 0), .6)[..., None] * alpha
    reg[:] = reg * (1 - a) + out[..., :3] * a

def contact(f, x, y, w, h, a=.45, blur=None):
    """soft dark contact ellipse on the ground."""
    bl = blur or max(2, h * .45)
    P = int(bl * 3) + 2
    x0, x1 = int(max(0, x - w / 2 - P)), int(min(W, x + w / 2 + P)); y0, y1 = int(max(0, y - h / 2 - P)), int(min(H, y + h / 2 + P))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(m, (int(x - x0), int(y - y0)), (max(1, int(w / 2)), max(1, int(h / 2))), 0, 0, 360, 1., -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), bl) * a
    f[y0:y1, x0:x1] *= (1 - m[..., None] * np.array([.85, .72, .58], np.float32))

def over_full(f, layer_rgba, alpha=1.):
    a = layer_rgba[..., 3:4] * alpha; f[:] = f * (1 - a) + layer_rgba[..., :3] * a

def put_pil(f, im, x, y, s=1., rot=0., alpha=1., anchor=(.5, .5), shadow=None, motion=None):
    put(f, from_pil(im) if isinstance(im, Image.Image) else im, x, y, s, rot, anchor, alpha, motion, shadow)

# ---------------------------------------------------------------- plates (depth view)
_pc = {}
def plate_arr(n):
    if n not in _pc:
        P = np.asarray(Image.open(PL + n + '.png').convert('RGB'))
        try:
            d = np.load(PL + 'd_' + n + '.npy'); Dm = cv2.resize(d, (P.shape[1], P.shape[0]), interpolation=cv2.INTER_CUBIC)
        except Exception:
            Dm = np.full(P.shape[:2], .5, np.float32)
        _pc[n] = (P, Dm.astype(np.float32))
    return _pc[n]
XX, YY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

def view(n, z, fx, fy, ox=0., oy=0., par=0., dolly=0., dref=.5, pc=(W / 2, H * .55), warp=None, t=0.):
    """plate n -> float RGB frame. z zoom (1 = cover), fx/fy plate-fraction centre, ox/oy camera float px (moves near
    layers more than far: depth parallax by z), par extra lateral parallax at depth 1, dolly = depth push-in,
    warp(t, X, Y, dep) -> (dx, dy) extra displacement in PLATE px (sway, ripple, shimmer)."""
    P, Dm = plate_arr(n)
    s = max(W / P.shape[1], H / P.shape[0]) * z
    nw, nh = P.shape[1] * s, P.shape[0] * s
    x0 = fx * nw - W / 2; y0 = fy * nh - H / 2
    x0 = min(max(x0, 40), nw - W - 40); y0 = min(max(y0, 40), nh - H - 40)
    # screen -> plate coords (affine)
    mx = (XX + x0) / s; my = (YY + y0) / s
    dep = cv2.remap(Dm, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    k = dep - dref
    cx, cy = pc
    f = 1.0 / (1.0 + dolly * k)
    sx = cx + (XX - cx) * f - (par + ox * .9) * k - ox * .25
    sy = cy + (YY - cy) * f - oy * .9 * k - oy * .25
    mx = (sx + x0) / s; my = (sy + y0) / s
    if warp is not None:
        dx, dy = warp(t, mx, my, dep)
        if dx is not None: mx = mx + dx
        if dy is not None: my = my + dy
    img = cv2.remap(P, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img.astype(np.float32) / 255., (s, x0, y0), dep

def to_screen(geom, px, py):
    """plate-pixel point -> screen (ignores parallax)."""
    s, x0, y0 = geom
    return px * s - x0, py * s - y0

# ---------------------------------------------------------------- particles (3 depths)
class Motes:
    """drifting particles at 3 depths (z .5 / 1 / 1.7). near ones big + blurred. They drift even with a still camera."""
    def __init__(self, n=120, seed=1, col=(1., .92, .76), vx=10., vy=-4., size=(1.2, 2.6), alpha=(.35, .55), near=True):
        r = np.random.default_rng(seed)
        self.p = r.random((n, 2)); self.z = r.choice([.5, 1., 1.7] if near else [.5, 1.], n, p=[.45, .4, .15] if near else [.55, .45])
        self.ph = r.random(n) * 6.28; self.sz = r.uniform(*size, n); self.al = r.uniform(*alpha, n)
        self.col = np.array(col, np.float32); self.vx, self.vy = vx, vy
    def draw(self, f, t, cam=(0, 0), amt=1., region=None):
        if amt <= 0: return
        L1 = np.zeros((H // 2, W // 2), np.float32); L2 = np.zeros((H // 4, W // 4), np.float32)
        for (px, py), z, ph, sz, al in zip(self.p, self.z, self.ph, self.sz, self.al):
            x = (px * W + t * self.vx * z + math.sin(t * .9 + ph) * 10 * z + cam[0] * z) % W
            y = (py * H + t * self.vy * z + math.cos(t * .7 + ph) * 8 * z + cam[1] * z) % H
            tw = .65 + .35 * math.sin(t * 2.3 + ph * 3)
            if z < 1.5:
                cv2.circle(L1, (int(x / 2), int(y / 2)), max(1, int(sz * z * .5 + .5)), float(al * tw), -1, cv2.LINE_AA)
            else:
                cv2.circle(L2, (int(x / 4), int(y / 4)), max(1, int(sz * z * 1.6 / 4 + .5)), float(al * tw * .55), -1, cv2.LINE_AA)
        L1 = cv2.GaussianBlur(L1, (0, 0), .7); L2 = cv2.GaussianBlur(L2, (0, 0), 1.6)
        a = cv2.resize(L1, (W, H), interpolation=cv2.INTER_LINEAR) + cv2.resize(L2, (W, H), interpolation=cv2.INTER_LINEAR)
        a = np.clip(a * amt, 0, 1)[..., None]
        f[:] = f * (1 - a) + self.col * a

# ---------------------------------------------------------------- dust / smoke puffs
def puff_img(S=160, seed=1, col=(206, 186, 156)):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S - .5
    nn = ndimage.gaussian_filter(r.normal(0, 1, (S, S)), S / 12); nn = nn / (np.abs(nn).max() + 1e-6)
    al = np.exp(-(xx ** 2 + yy ** 2) / .05) * np.clip(.6 + .7 * nn, 0, 1)
    a = np.zeros((S, S, 4), np.float32); a[..., :3] = (np.array(col) + 16 * nn[..., None]) / 255.; a[..., 3] = np.clip(al, 0, 1)
    return a
DUST = [puff_img(160, k, (196, 160, 118)) for k in range(4)]
SMOKE = [puff_img(160, k + 10, (214, 208, 196)) for k in range(4)]

def puffs(f, t, t0, x, y, n=6, seed=3, life=1.2, spread=120, rise=60, size=1.0, alpha=.55, kind=DUST, dirx=0., cam=(0, 0)):
    if t < t0: return
    r = np.random.default_rng(seed)
    for i in range(n):
        st = t0 + r.uniform(0, .08); u = (t - st) / (life * r.uniform(.8, 1.2))
        if u <= 0 or u >= 1: continue
        ang = r.uniform(-math.pi, 0) if dirx == 0 else r.uniform(-.6, .2) + (0 if dirx > 0 else math.pi)
        e = ease_out(u)
        px = x + math.cos(ang) * spread * e * r.uniform(.5, 1.1) + dirx * 80 * e + cam[0]
        py = y + math.sin(ang) * spread * .35 * e - rise * e + cam[1]
        s = size * lerp(.35, 1.4, e) * r.uniform(.7, 1.2)
        put(f, kind[i % 4], px, py, s, r.uniform(0, 360), alpha=alpha * (1 - u) ** 1.3 * clamp(u * 8))

def trail(f, t, path, t_from, t_to, every=.05, life=.9, size=.5, alpha=.4, seed=0, drift=(0, -30), kind=DUST):
    """dust trail: puffs spawned along path(t) and left behind (they expand + fade)."""
    k0 = int(max(t_from, t - life) / every); k1 = int(min(t, t_to) / every)
    for k in range(k0, k1 + 1):
        st = k * every
        if st < t_from or st > t: continue
        u = (t - st) / life
        if u >= 1: continue
        x, y = path(st)
        rr = (k * 7919 + seed) % 97 / 97.
        e = ease_out(u)
        put(f, kind[k % 4], x + drift[0] * e + (rr - .5) * 30, y + drift[1] * e, size * lerp(.4, 1.3, e) * (.8 + .4 * rr), rr * 360,
            alpha=alpha * (1 - u) ** 1.4 * clamp(u * 10))

# ---------------------------------------------------------------- finish
YYn, XXn = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - .22 * np.clip(((XXn / W - .5) ** 2 + (YYn / H - .5) ** 2) * 2.2, 0, 1))[..., None].astype(np.float32)
del YYn, XXn
def guide_finish(f):
    """from the guide: mild bloom, mild vignette, filmic highlight roll-off. (no cyan grade, no CA)"""
    small = cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = cv2.GaussianBlur(np.clip(small - .74, 0, 1), (0, 0), 5)
    f = f + cv2.resize(br, (W, H), interpolation=cv2.INTER_LINEAR) * np.array([.30, .26, .2], np.float32)
    f = f * VIG
    f = f / (1 + np.maximum(f - .82, 0) * 1.3)
    return f

def to_pil(f):
    return Image.fromarray((np.clip(f, 0, 1) * 255 + .5).astype(np.uint8)).convert('RGBA')
