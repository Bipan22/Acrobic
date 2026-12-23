"""Style test (10 s): proves the engine can reach the reference look - a lamp-lit gallery wall, a
framed painting that swings in and lands, lettering lit by the same lamp, spatial labels, a whip
transition with real motion blur and a dolly-through into a light flash. Public-domain painting
(Edvard Munch, The Scream, 1893, National Gallery of Norway, via Wikimedia Commons)."""
import os
import numpy as np, cv2
from acro.anim import K
from acro.film import Film, Layer, Camera, Light, load_image
from acro.prep import asset
from acro.voice import Timing
from acro.render import Glow
from acro.text import Glyphs, letter_reveal, emboss, hex2rgb

PLATE_W = 1300.0  # world width of the wall plate
REVEAL, EMBOSS = True, True


def solid(w, h, color, a=1.0):
    im = np.zeros((h, w, 4), np.float32); im[..., :3] = np.array(hex2rgb(color)) * a; im[..., 3] = a; return im


def text_layer(name, text, fname, size, color, start, end, x, y, z=0, stagger=0.045, weight=None, tracking=0.0,
               emb=False, rise=18, blur=6, **kw):
    g = Glyphs(text, fname, size, color, tracking=tracking, weight=weight)
    rv = letter_reveal(len(text), start, stagger=stagger, rise=rise, blur=blur) if REVEAL else \
        letter_reveal(len(text), start, stagger=0.0, dur=0.25, rise=0, blur=0)
    cache = {}
    done_t = start + stagger * len(text) + 0.4
    def content(t):
        key = 'done' if t >= done_t else round(t * 60)
        if key not in cache:
            im = g.render(rv(t))
            if emb and EMBOSS: im = emboss(im, depth=4.0)
            if len(cache) > 4: cache.clear()
            cache[key] = im
        return cache[key], key
    L = Layer(name, content, start=start, end=end, x=x, y=y, z=z, ppu=g.ss, role='text', **kw)
    n = sum(1 for c in text if c != ' ')
    ticks = [(start + i * stagger + 0.03, 'tick', {'strength': 0.8}) for i, c in enumerate(text) if c != ' ']
    return L, ticks


def build(root, cfg=None):
    F = (cfg or {}).get('features', {})
    global REVEAL, EMBOSS
    REVEAL = F.get('letter_reveals', True); EMBOSS = F.get('embossed_lettering', True)
    A = lambda f: asset(root, f)  # prepared (upscaled / cut out) version when there is one
    T = Timing(root)
    D = max(10.0, round(T.duration + 0.35, 2)) if T.ok else 10.0  # the film is as long as its narration
    E = D - 10.0  # shift for everything keyed to the ending
    def at(word, default, nth=1, after=0.0, lead=0.0):  # picture follows the narration when there is one
        if not T.ok: return default
        try: return T.word(word, nth, after).start - lead
        except KeyError: return default
    plate = load_image(A('wall_plate.png'))
    ppu_plate = plate.shape[1] / PLATE_W
    s = PLATE_W / plate.shape[1]
    lamp = (540 + (384 - 384) * s, 960 + (221 - plate.shape[0] / 2) * s)

    # framed painting baked once (static): painting behind the gilt frame's opening
    frame = load_image(A('gold_frame.png'), despill=True)
    fs = frame.shape[1] / 928.0  # frame geometry below is measured on the 928 px original
    pa = load_image(A('scream.jpg'))
    il, it, ir, ib = [int(round(v * fs)) for v in (252, 280, 678, 876)]
    m8 = int(round(8 * fs))
    ow, oh = ir - il + 2 * m8, ib - it + 2 * m8
    sc = max(ow / pa.shape[1], oh / pa.shape[0])
    pr = cv2.resize(pa, (int(pa.shape[1] * sc) + 1, int(pa.shape[0] * sc) + 1), interpolation=cv2.INTER_AREA)
    y0, x0 = (pr.shape[0] - oh) // 2, (pr.shape[1] - ow) // 2
    framed = np.zeros_like(frame)
    framed[it - m8:it - m8 + oh, il - m8:il - m8 + ow] = pr[y0:y0 + oh, x0:x0 + ow]
    # inner shadow cast by the frame lip onto the painting
    lip = cv2.GaussianBlur(frame[..., 3], (0, 0), 6 * fs)
    framed[..., :3] *= (1 - 0.45 * lip * (1 - frame[..., 3]))[..., None]
    framed = frame + framed * (1 - frame[..., 3:4])
    framed = framed[int(60 * fs):int(1100 * fs), int(40 * fs):int(890 * fs)]  # trim to the frame's alpha bounds
    FR_W = 600.0

    layers, cues = [], []
    # --- shot A: hook over a macro of the painting (dark, soft), 0 - 2.6 s, world region y = -3000
    macro = pa[220:900, 300:1000]
    layers.append(Layer('macro', macro, end=2.75, x=540, y=-1100, z=0, scale=K((0, 2.75), (2.75, 3.05, 'linear')),
                        ppu=macro.shape[1] / 1080, opacity=0.5, blur=2.5))
    hook = [('What if', 'playfair_italic', 46, '#f3ece2', 0.25, -1430, 600),
            ('Fear', 'playfair_italic', 210, '#d9262b', 0.45, -1280, 900),
            ('could be turned into a', 'inter', 42, '#f3ece2', 0.95, -1140, 500),
            ('Painting?', 'playfair_italic', 118, '#f3ece2', 1.25, -1030, 800)]
    spoken = {'What if': 'what', 'Fear': 'fear', 'could be turned into a': 'could', 'Painting?': 'painting'}
    for txt, fn, sz, col, st, y, wt in hook:
        st = at(spoken[txt], st, lead=0.06)
        L, tk = text_layer('hook_' + txt, txt, fn, sz, col, st, 2.75, 540, y, z=-80, weight=wt, stagger=0.05,
                           rise=26, blur=8)
        layers.append(L); cues += tk[:1] + [(st, 'whoosh', {'dur': 0.35, 'strength': 0.35})]

    # --- wall world (y around 960) from 2.4 s
    layers.append(Layer('wall', plate, start=1.9, x=540, y=960, z=0, ppu=ppu_plate))
    t19, tk = text_layer('1893', '1893', 'anton', 150, '#eadbc4', at('1893', 3.0, lead=0.15), 5.4, 540, 470, z=-2, stagger=0.07,
                         emb=True, lit=True, rise=0, blur=10,
                         opacity=K((4.7, 1.0), (5.2, 0.0, 'cubic_in')))
    layers.append(t19); cues += tk
    under = solid(300, 10, '#c4161c')
    layers.append(Layer('underline', under, start=3.3, end=5.4, x=540, y=560, z=-2,
                        scale=K((3.3, 0.001), (3.75, 1.0, 'expo_out')), lit=True,
                        opacity=K((4.7, 1.0), (5.2, 0.0, 'cubic_in')), mblur=False))
    cues.append((3.3, 'paper', {'strength': 0.6}))

    # painting swings in from the right, lands with a spring, casts a real shadow from the lamp
    layers.append(Layer('painting', framed, start=4.6, x=K((4.6, 1700), (5.45, 540, 'spring')), y=640,
                        z=K((4.6, -260), (5.45, -6, 'expo_out')), ry=K((4.6, -48), (5.6, 0, 'spring')),
                        rz=K((4.6, 22), (5.7, 0, 'spring')), ppu=framed.shape[1] / FR_W, lit=True,
                        shadow=(26, 16, 0.6)))
    cues += [(5.25, 'impact', {'strength': 0.9}), (5.3, 'paper', {'strength': 0.5})]
    ts, tk = text_layer('title', 'THE SCREAM', 'anton', 104, '#e7d6bd', min(at('scream', 5.7, lead=0.3), 6.2), 99, 540, 1025, z=-2, stagger=0.05,
                        emb=True, lit=True, tracking=0.04, rise=0, blur=10)
    layers.append(ts); cues += tk

    labels = [('Oil', 270, 420, 7.7), ('Tempera', 745, 470, 7.95), ('Pastel', 760, 880, 8.2),
              ('Cardboard', 290, 940, 8.45)]
    for txt, x, y, st in labels:
        st = min(max(at(txt.lower(), st, lead=0.05), 6.6), D - 1.5)
        L, tk = text_layer('lab_' + txt, txt, 'inter', 40, '#f6efe4', st, 99, x, y, z=-20, weight=560,
                           stagger=0.035, rise=10, blur=5)
        layers.append(L); cues += tk[:2]

    glow = Glow('flash', 8.9 + E, 99, x=540, y=640, radius=K((8.9 + E, 260), (D, 1600, 'expo_in')),
                intensity=K((8.9 + E, 0.0), (9.55 + E, 0.9, 'cubic_in'), (D, 1.6, 'linear')), z=-30)
    layers.append(glow)
    lamp_glow = Glow('lampflare', 2.3, 99, x=lamp[0], y=lamp[1] + 6, radius=60, intensity=0.18, z=-40)
    layers.append(lamp_glow)
    cues += [(8.7 + E, 'riser', {'dur': 1.3, 'strength': 0.8})]

    cam = Camera(
        x=K((0, 540), (8.6 + E, 540), (D, 540)),
        y=K((0, -1100), (2.25, -1100), (2.75, 620, 'expo_inout'), (4.5, 600, 'cubic_inout'), (6.5, 660),
            (D, 650)),
        z=K((0, 0), (2.25, 260, 'cubic_out'), (2.75, 200, 'expo_inout'), (7.5 + E, 520, 'linear'),
            (8.7 + E, 560, 'cubic_inout'), (D, 2050, 'expo_in')),
        rz=K((0, 0), (2.4, -4), (2.75, 0, 'expo_out')),
        aperture=6.0, focus=0)
    lights = [Light(lamp[0], lamp[1], z=-40, intensity=1.05, ambient=0.32, sx=360, sy=640, drop=420)]
    return Film(D, 30, camera=cam, layers=layers, lights=lights, cues=cues,
                finish=(cfg or {}).get('style', {}).get('finish') or {'grain': 0.035, 'vignette': 0.42, 'halftone': 0.10}, name='scream-test', cfg=cfg)
