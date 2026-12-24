"""Typography: real fonts (Google Fonts, OFL/Apache) via FreeType, rendered at 2x and stored as
premultiplied float RGBA. Supports tracking, per-letter reveal (fade + rise + blur, as in the refs),
lit/embossed wall lettering and paper labels."""
import os, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from .anim import EASE

FONT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'assets', 'fonts')
FONTS = {
    'playfair': 'PlayfairDisplay[wght].ttf', 'playfair_italic': 'PlayfairDisplay-Italic[wght].ttf',
    'anton': 'Anton-Regular.ttf', 'typewriter': 'SpecialElite-Regular.ttf', 'inter': 'Inter[opsz,wght].ttf',
    'archivo': 'ArchivoBlack-Regular.ttf', 'oswald': 'Oswald[wght].ttf',
}
_cache = {}
LIB_DIR = os.path.join(FONT_DIR, '..', 'fontlib')
_lib = None


def font_path(name):
    """A font by short name, by file name in assets/fonts, or from the font library (assets/fontlib):
    'lib:<family id>' (first file) or any library file name such as 'MartianMono[wdth,wght].ttf'."""
    global _lib
    p = os.path.join(FONT_DIR, FONTS.get(name, name))
    if os.path.exists(p): return p
    if _lib is None:
        import json
        _lib = {}
        try:
            for fam in json.load(open(os.path.join(LIB_DIR, 'fonts.json')))['families']:
                files = [os.path.join(LIB_DIR, f) for f in fam['files']]
                _lib['lib:' + fam['id']] = next((f for f in files if 'Italic' not in f), files[0])
                for f in files: _lib[os.path.basename(f)] = f
        except FileNotFoundError:
            pass
    if name in _lib: return _lib[name]
    raise FileNotFoundError(f'font {name!r} not in assets/fonts or the font library')


def font(name, size, weight=None):
    key = (name, size, weight)
    if key not in _cache:
        f = ImageFont.truetype(font_path(name), size)
        if weight is not None:
            try:
                axes = f.get_variation_axes()
                vals = []
                for a in axes:
                    nm = a.get('name', b'')
                    nm = nm.decode() if isinstance(nm, bytes) else str(nm)
                    if nm.lower().startswith('weight') or nm == 'wght': vals.append(weight)
                    elif nm.lower().startswith('optical'): vals.append(min(max(size / 2, a['minimum']), a['maximum']))
                    else: vals.append(a.get('default', a['minimum']))
                f.set_variation_by_axes(vals)
            except Exception:
                pass
        _cache[key] = f
    return _cache[key]


def hex2rgb(c):
    c = c.lstrip('#'); return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def premul(rgba_u8):
    a = rgba_u8.astype(np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    return a


class Glyphs:
    """A line of text split into glyph images with positions (kerning kept by measuring prefixes)."""
    def __init__(self, text, fname, size, color='#ffffff', tracking=0.0, weight=None, ss=2):
        f = font(fname, size * ss, weight)
        self.ss = ss
        asc, desc = f.getmetrics()
        self.h = asc + desc + 8 * ss
        xs, x = [], 4 * ss
        trk = tracking * size * ss
        for i, ch in enumerate(text):
            xs.append(x + f.getlength(text[:i]) + i * trk)
        self.w = int(xs[-1] + f.getlength(text[-1]) + 12 * ss) if text else 1
        rgb = tuple(int(c * 255) for c in hex2rgb(color))
        self.glyphs = []
        for ch, x0 in zip(text, xs):
            if ch == ' ': self.glyphs.append(None); continue
            gw = int(f.getlength(ch) + size * ss * 0.6) + 8
            im = Image.new('RGBA', (gw, self.h), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((4, 4 * ss), ch, font=f, fill=rgb + (255,))
            self.glyphs.append((int(x0) - 4, premul(np.array(im))))

    def render(self, reveal=None):
        """reveal: function(i)-> (alpha, dy_px, blur_px). None = fully visible."""
        out = np.zeros((self.h + 40 * self.ss, self.w, 4), np.float32)
        top = 20 * self.ss
        for i, g in enumerate(self.glyphs):
            if g is None: continue
            x0, im = g
            a, dy, bl = (1.0, 0.0, 0.0) if reveal is None else reveal(i)
            if a <= 0.002: continue
            if bl > 0.3:
                k = int(bl * self.ss) * 2 + 1
                im = cv2.GaussianBlur(im, (k, k), 0)
            y0 = top + int(round(dy * self.ss))
            h, w = im.shape[:2]
            x1, y1 = min(x0 + w, out.shape[1]), min(y0 + h, out.shape[0])
            if x1 <= max(x0, 0) or y1 <= max(y0, 0): continue
            sx, sy = max(0, -x0), max(0, -y0)
            out[max(y0, 0):y1, max(x0, 0):x1] += im[sy:sy + y1 - max(y0, 0), sx:sx + x1 - max(x0, 0)] * a
        np.clip(out, 0, 1, out=out)
        return out


def letter_reveal(n, start, stagger=0.045, dur=0.35, rise=18, blur=6, ease='cubic_out'):
    """Per-letter fade/rise/blur-in, measured from ref A ('Pai'->'Paint': ~1.5 frames per letter)."""
    f = EASE[ease]
    def at(t):
        def r(i):
            u = (t - start - i * stagger) / dur
            u = 0.0 if u < 0 else (1.0 if u > 1 else u)
            e = f(u)
            return e, (1 - e) * rise, (1 - e) * blur
        return r
    return at


def emboss(img, depth=3.0, light=(0, -1), hi=0.55, lo=0.55):
    """Lettering pressed into / standing off a lit wall: bevel from the alpha gradient, lit from above
    (the lamp), plus a soft contact shadow below. Matches ref A 'THE SCREAM' on the wall."""
    a = img[..., 3]
    k = max(3, int(depth) * 2 + 1)
    b = cv2.GaussianBlur(a, (k, k), 0)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    lx, ly = light
    shade = -(gx * lx + gy * ly)
    shade /= (np.abs(shade).max() + 1e-6)
    out = img.copy()
    rgb = out[..., :3]
    pos = np.clip(shade, 0, 1)[..., None]; neg = np.clip(-shade, 0, 1)[..., None]
    rgb += (a[..., None] - rgb) * pos * hi      # highlight toward white (premultiplied)
    rgb *= (1 - neg * lo)
    # contact shadow (below, soft) composited behind the letters
    sh = np.zeros_like(a); d = int(depth * 1.6)
    sh[d:, :] = a[:-d, :] if d > 0 else a
    sh = cv2.GaussianBlur(sh, (k * 2 + 1, k * 2 + 1), 0) * 0.55
    res = np.empty_like(out)
    res[..., :3] = out[..., :3]
    res[..., 3] = a
    under = sh * (1 - a)
    res[..., 3] = a + under
    return res


def paper_label(text, fname='archivo', size=40, ink='#d81e1e', paper='#ffe23a', pad=(26, 14), seed=1, ss=2):
    """Torn paper name label (ref A 'EDVARD MUNCH'): ragged edges, slight fibre texture, ink text."""
    g = Glyphs(text, fname, size, ink, tracking=0.02, ss=ss)
    t = g.render()
    ys = np.where(t[..., 3].max(1) > 0.02)[0]
    t = t[ys[0]:ys[-1] + 1]
    h, w = t.shape[0] + 2 * pad[1] * ss, t.shape[1] + 2 * pad[0] * ss
    rng = np.random.default_rng(seed)
    m = np.zeros((h, w), np.float32)
    def edge(n, amp):
        e = np.cumsum(rng.normal(0, 1, n)); e -= np.linspace(e[0], e[-1], n)
        e = e / (np.abs(e).max() + 1e-6) * amp
        return e + rng.normal(0, amp * .25, n)
    top = edge(w, 5 * ss) + 6 * ss; bot = h - 6 * ss + edge(w, 5 * ss)
    lft = edge(h, 4 * ss) + 5 * ss; rgt = w - 5 * ss + edge(h, 4 * ss)
    yy, xx = np.mgrid[0:h, 0:w]
    m[(yy > top[None, :]) & (yy < bot[None, :]) & (xx > lft[:, None]) & (xx < rgt[:, None])] = 1
    m = cv2.GaussianBlur(m, (3, 3), 0)
    fib = (rng.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32))
    fib = cv2.resize(fib, (w, h), interpolation=cv2.INTER_CUBIC)[:h, :w] * 0.035
    col = np.array(hex2rgb(paper), np.float32)
    out = np.zeros((h, w, 4), np.float32)
    out[..., :3] = (col[None, None] * (1 + fib[..., None])) * m[..., None]
    out[..., 3] = m
    y0, x0 = pad[1] * ss, pad[0] * ss
    reg = out[y0:y0 + t.shape[0], x0:x0 + t.shape[1]]
    reg[...] = t + reg * (1 - t[..., 3:4])
    return out
