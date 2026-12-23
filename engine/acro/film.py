"""Scene description: a Film is a world of 2.5D layers seen through one animated camera, lit by
motivated lights, finished with real texture. Everything is a pure function of time."""
import math
import numpy as np, cv2
from PIL import Image
from .anim import val

W, H = 1080, 1920


def load_image(path, max_side=3000, despill=False):
    im = Image.open(path).convert('RGBA')
    if max(im.size) > max_side:
        s = max_side / max(im.size); im = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255.0
    if despill:  # remove chroma-green spill left by keying (green never exceeds max(red, blue))
        a[..., 1] = np.minimum(a[..., 1], np.maximum(a[..., 0], a[..., 2]))
    a[..., :3] *= a[..., 3:4]
    return a


class Layer:
    """content: premultiplied RGBA float32 array, or a callable t -> (array, key) for animated content.
    Transform props (numbers or Tracks): x, y, z (world px, z=0 is the reference plane, +z away),
    rx, ry, rz (degrees), scale, opacity. ppu: pixels of content per world px (2 for 2x text)."""
    def __init__(self, name, content, start=0.0, end=1e9, x=540, y=960, z=0, rx=0, ry=0, rz=0, scale=1.0,
                 opacity=1.0, ppu=1.0, lit=False, shadow=None, mblur=True, dof=True, blur=0.0, additive=False,
                 cut_in=None, role='art', screen=False):
        self.name, self.content, self.start, self.end = name, content, start, end
        self.screen = screen  # True: placed in frame pixels (1080x1920), ignores the camera (full-frame footage, cards)
        self.p = dict(x=x, y=y, z=z, rx=rx, ry=ry, rz=rz, scale=scale, opacity=opacity, blur=blur)
        self.role = role
        self.ppu, self.lit, self.shadow, self.mblur, self.dof, self.additive = ppu, lit, shadow, mblur, dof, additive

    def props(self, t):
        return {k: val(v, t) for k, v in self.p.items()}

    def image(self, t):
        if callable(self.content):
            return self.content(t)
        return self.content, 0

    def size(self, t):
        im, _ = self.image(t)
        return im.shape[1], im.shape[0]


class Camera:
    """Pinhole camera at (x, y, -dist + z) looking along +z. zoom = focal length in px.
    At default the z=0 plane maps 1:1 onto the 1080x1920 frame."""
    def __init__(self, x=540, y=960, z=0, zoom=2400, rz=0, focus=0.0, aperture=0.0, shutter=180):
        self.p = dict(x=x, y=y, z=z, zoom=zoom, rz=rz, focus=focus, aperture=aperture)
        self.shutter = shutter

    def props(self, t):
        return {k: val(v, t) for k, v in self.p.items()}


class Light:
    """A motivated light (picture lamp, desk lamp) at a world position. Lights lit layers with a soft
    downward cone; the plate already carries the same light baked in, so objects added to it match."""
    def __init__(self, x, y, z=-40, color='#ffd9a8', intensity=1.0, ambient=0.35, sx=420, sy=900, drop=380):
        self.x, self.y, self.z = x, y, z
        self.color = color; self.intensity = intensity; self.ambient = ambient
        self.sx, self.sy, self.drop = sx, sy, drop


class Film:
    def __init__(self, duration, fps=30, size=(W, H), camera=None, layers=(), lights=(), finish=None, cues=(),
                 name='film', cfg=None):
        self.duration, self.fps, self.size = duration, fps, size
        self.camera = camera or Camera()
        self.layers = list(layers); self.lights = list(lights)
        self.finish = finish or {}
        self.cues = list(cues)  # explicit sound cues: (time, kind, params)
        self.name = name
        from .config import FEATURES
        self.cfg = cfg or {}
        self.features = dict((cfg or {}).get('features') or {k: v[1] for k, v in FEATURES.items()})

    @property
    def frames(self):
        return int(round(self.duration * self.fps))


def rot(rx, ry, rz):
    a, b, c = map(math.radians, (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def project(cam, pts, size=(W, H)):
    """pts: Nx3 world -> Nx2 screen, plus depth."""
    cw, ch = size
    d = pts[:, 2] - (cam['z'] - 2400.0)  # camera sits 2400 px in front of z=0 at cam z=0
    d = np.maximum(d, 1.0)
    s = cam['zoom'] / d
    x = (pts[:, 0] - cam['x']) * s; y = (pts[:, 1] - cam['y']) * s
    if cam['rz']:
        r = math.radians(cam['rz']); c, sn = math.cos(r), math.sin(r)
        x, y = x * c - y * sn, x * sn + y * c
    # scale result so 1080 frame width maps to output width
    k = cw / W
    return np.stack([cw / 2 + x * k, ch / 2 + y * k], 1), d


def layer_quad(layer, t, cam, size=(W, H)):
    p = layer.props(t)
    w, h = layer.size(t)
    ww, hh = w / layer.ppu * p['scale'], h / layer.ppu * p['scale']
    loc = np.array([[-ww / 2, -hh / 2, 0], [ww / 2, -hh / 2, 0], [ww / 2, hh / 2, 0], [-ww / 2, hh / 2, 0]])
    R = rot(p['rx'], p['ry'], p['rz'])
    if getattr(layer, 'screen', False):
        k = size[0] / W
        pts = (loc @ R.T)[:, :2] + np.array([p['x'], p['y']])
        return pts * k, np.full(4, 2400.0), p
    world = loc @ R.T + np.array([p['x'], p['y'], p['z']])
    scr, d = project(cam, world, size)
    return scr, d, p
