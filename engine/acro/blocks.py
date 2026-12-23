"""Change-only rendering.

The timeline is cut into blocks (at most 15 frames, cut finer where frames are heavy). Every frame gets a
fingerprint of everything that decides its pixels: each visible layer's content signature and transform
(sampled across the shutter, so motion blur is covered), the camera, glows and grain phase. A block's key is
the hash of its frames' fingerprints plus a global digest (engine code, finish, switches, render size,
encoder settings). Blocks whose key is already in the cache are not rendered again.

Each block is encoded on its own at final quality (keyframe at its first frame, identical x264 settings),
so the final video is joined by stream copy: no re-encode, about one second at any length."""
import hashlib, json, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PIXEL_CODE = ['anim.py', 'film.py', 'render.py', 'text.py', 'blocks.py']
WINDOW = 15
ENC_VERSION = 'x264-v1'


def enc_args(fps, crf=19):
    return ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-profile:v', 'high',
            '-level', '4.2', '-x264-params', 'keyint=600:min-keyint=1:scenecut=0:bframes=2:threads=1',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
            '-video_track_timescale', str(fps * 512), '-an']


def _h(*parts):
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode()); h.update(b'|')
    return h.hexdigest()


def arr_digest(a):
    a = np.ascontiguousarray(a)
    return _h(a.shape, a.dtype.str, hashlib.blake2b(a.tobytes(), digest_size=16).digest())


def engine_digest():
    h = hashlib.blake2b(digest_size=16)
    for f in PIXEL_CODE:
        h.update(open(os.path.join(ROOT, 'engine', 'acro', f), 'rb').read())
    return h.hexdigest()


def _r(x):
    return round(float(x), 3)


def layer_signature(L, duration):
    """What the layer IS (its pixels and fixed settings), independent of time."""
    from .render import Glow
    if isinstance(L, Glow):
        return _h('glow', L.color)
    if callable(L.content):
        t0 = max(L.start, 0.0) + 1e-3
        t1 = min(L.end, duration) - 1e-3
        a = arr_digest(L.image(t0)[0]); b = arr_digest(L.image(max(t0, t1))[0])
        c = _h(a, b)
    else:
        c = arr_digest(L.content)
    return _h(c, L.ppu, L.lit, L.shadow, L.mblur, L.dof, L.additive, getattr(L, 'role', ''), getattr(L, 'screen', False))


def global_digest(film, R, crf):
    from dataclasses import asdict, is_dataclass
    lights = [{k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in vars(l).items()} for l in film.lights]
    pic = {k: v for k, v in film.features.items() if k in (
        'motion_blur', 'depth_of_field', 'lighting', 'shadows', 'glow', 'grain', 'vignette', 'halftone')}
    return _h(engine_digest(), ENC_VERSION, crf, film.fps, film.size, R.ow, R.oh, json.dumps(film.finish, sort_keys=True),
              json.dumps(pic, sort_keys=True), json.dumps(lights, sort_keys=True), film.camera.shutter)


def frame_fingerprints(film, R, sigs):
    from .render import Glow
    from .anim import val
    fps = film.fps; dt = 0.5 / fps
    out = []
    for i in range(film.frames):
        t = i / fps
        parts = [(i // 2) % 6 if R._grain is not None else 0]
        for tt in (t - dt, t, t + dt):
            c = R._cam(tt); parts.append([_r(c[k]) for k in sorted(c)])
        for L in film.layers:
            if not (L.start <= t < L.end): continue
            if isinstance(L, Glow):
                parts.append([L.name, sigs[id(L)], _r(val(L.x, t)), _r(val(L.y, t)), _r(val(L.z, t)),
                              _r(val(L.radius, t)), _r(val(L.intensity, t))])
                continue
            pr = []
            for tt in (t - dt, t, t + dt):
                p = L.props(tt); pr.append([_r(p[k]) for k in sorted(p)])
            key = L.image(t)[1] if callable(L.content) else 0
            parts.append([L.name, sigs[id(L)], pr, str(key)])
        out.append(_h(json.dumps(parts)))
    return out


def make_blocks(proxy, tmax):
    """Fixed 15-frame grid; a window heavier than tmax is halved until it is not (or is one frame).
    Depends only on the scene (proxy costs use fixed coefficients), so unchanged parts keep their blocks."""
    N = len(proxy); out = []
    def split(s, e):
        if e - s > 1 and float(proxy[s:e].sum()) > tmax:
            m = (s + e) // 2; split(s, m); split(m, e)
        else:
            out.append((s, e))
    for w0 in range(0, N, WINDOW):
        split(w0, min(w0 + WINDOW, N))
    return out


def block_keys(gd, blocks, fps_list):
    return [_h(gd, s, e, *fps_list[s:e])[:24] for s, e in blocks]
