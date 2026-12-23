"""Frame renderer: perspective-warps only the region each layer covers (never full-frame unless it
is full-frame), adaptive motion blur (samples scale with how far a layer travels inside the shutter,
static layers cost one warp), depth-of-field per layer, motivated lighting, real contact shadows,
and a film finish (grain, vignette, optional halftone screen). Pure numpy + OpenCV: no browser."""
import math, time
import numpy as np, cv2
from .film import layer_quad, project, W, H
from .text import hex2rgb
from .anim import val


class Glow:
    """Additive light bloom (lamp flare, flash transition). Screen-blended at quarter resolution."""
    def __init__(self, name, start, end, x, y, radius, intensity, color='#fff1dc', z=-50):
        self.name, self.start, self.end = name, start, end
        self.x, self.y, self.z, self.radius, self.intensity, self.color = x, y, z, radius, intensity, color


class Renderer:
    def __init__(self, film, scale=1.0):
        self.film = film
        self.s = scale
        self.ow, self.oh = int(round(film.size[0] * scale)) // 2 * 2, int(round(film.size[1] * scale)) // 2 * 2
        self._mip = {}
        self.stats = {'warps': 0, 'px': 0}
        self.f = film.features
        rng = np.random.default_rng(7)
        g = self.film.finish.get('grain', 0.0) if self.f.get('grain') else 0.0
        self._grain = [cv2.resize(rng.normal(0, 1, (self.oh // 2, self.ow // 2)).astype(np.float32),
                                  (self.ow, self.oh), interpolation=cv2.INTER_LINEAR) for _ in range(6)] if g else None
        v = self.film.finish.get('vignette', 0.0) if self.f.get('vignette') else 0.0
        if v:
            yy, xx = np.mgrid[0:self.oh, 0:self.ow].astype(np.float32)
            r = np.sqrt(((xx - self.ow / 2) / (self.ow * .62)) ** 2 + ((yy - self.oh / 2) / (self.oh * .62)) ** 2)
            self._vig = (1 - v * np.clip(r - 0.35, 0, 1) ** 1.6)[..., None].astype(np.float32)
        else:
            self._vig = None
        ht = self.film.finish.get('halftone', 0.0) if self.f.get('halftone') else 0.0
        if ht:
            per = max(3, int(6 * scale))
            yy, xx = np.mgrid[0:self.oh, 0:self.ow].astype(np.float32)
            c, sn = math.cos(math.radians(45)), math.sin(math.radians(45))
            u, w = (xx * c - yy * sn) / per, (xx * sn + yy * c) / per
            d = (np.cos(u * 2 * math.pi) * np.cos(w * 2 * math.pi)) * 0.5 + 0.5
            self._ht = (1 - ht + ht * (0.75 + 0.5 * d))[..., None].astype(np.float32)
        else:
            self._ht = None

    # ---------- helpers
    def _cam(self, t):
        return self.film.camera.props(t)

    def _src(self, layer, img, key, shrink):
        """Mip-mapped source to avoid aliasing when a layer is drawn much smaller than its pixels."""
        lvl = 0
        while shrink < 0.5 and lvl < 4:
            shrink *= 2; lvl += 1
        if lvl == 0: return img, 1.0
        k = (id(layer), key, lvl)
        if k not in self._mip:
            if len(self._mip) > 64: self._mip.clear()
            f = 0.5 ** lvl
            self._mip[k] = cv2.resize(img, (max(1, int(img.shape[1] * f)), max(1, int(img.shape[0] * f))),
                                      interpolation=cv2.INTER_AREA)
        return self._mip[k], 0.5 ** lvl

    def _lightmap(self, cam):
        q = 4
        lw, lh = self.ow // q, self.oh // q
        yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        acc = np.zeros((lh, lw, 3), np.float32)
        amb = 1.0
        for L in self.film.lights:
            scr, d = project(cam, np.array([[L.x, L.y, L.z]], float), (self.ow, self.oh))
            lx, ly = scr[0] / q
            s = cam['zoom'] / d[0] * self.s / q
            cy = ly + L.drop * s
            f = np.exp(-(((xx - lx) / (L.sx * s)) ** 2 + ((yy - cy) / (L.sy * s)) ** 2) / 2)
            f *= 1 / (1 + np.exp(-(yy - ly) / (25 * s + 1e-3)))
            acc += f[..., None] * np.array(hex2rgb(L.color), np.float32) * L.intensity
            amb = min(amb, L.ambient)
        m = amb + acc
        return cv2.resize(m, (self.ow, self.oh), interpolation=cv2.INTER_LINEAR)

    def _light_pos(self, cam):
        if not self.film.lights: return None
        L = self.film.lights[0]
        scr, _ = project(cam, np.array([[L.x, L.y, L.z]], float), (self.ow, self.oh))
        return scr[0]

    # ---------- per-layer
    def sample_count(self, layer, t, cam_at):
        if not layer.mblur or not self.f.get('motion_blur'): return 1
        dt = self.film.camera.shutter / 360.0 / self.film.fps / 2
        a, _, _ = layer_quad(layer, t - dt, cam_at(t - dt), (self.ow, self.oh))
        b, _, _ = layer_quad(layer, t + dt, cam_at(t + dt), (self.ow, self.oh))
        disp = float(np.max(np.linalg.norm(a - b, axis=1)))
        return int(min(48, max(1, math.ceil(disp / 2.0))))

    def draw_layer(self, canvas, layer, t, cam, lightmap, lpos):
        img, key = layer.image(t)
        p = layer.props(t)
        if p['opacity'] <= 0.002: return
        n = self.sample_count(layer, t, self._cam)
        dt = self.film.camera.shutter / 360.0 / self.film.fps
        times = [t] if n == 1 else [t + (i + 0.5) / n * dt - dt / 2 for i in range(n)]
        quads = [layer_quad(layer, ts, self._cam(ts), (self.ow, self.oh)) for ts in times]
        allp = np.concatenate([q[0] for q in quads])
        d_mean = float(np.mean(quads[len(quads) // 2][1]))
        # depth of field + explicit blur
        blur = p['blur'] * self.s
        if layer.dof and cam['aperture'] > 0 and self.f.get('depth_of_field'):
            fd = cam['focus'] - (cam['z'] - 2400.0)
            blur += cam['aperture'] * abs(d_mean - fd) / d_mean * self.s
        m = int(blur * 2.5) + 2
        if layer.shadow: m += int((layer.shadow[0] + 3 * layer.shadow[1]) * self.s) + 2
        x0, y0 = np.floor(allp.min(0)).astype(int) - m
        x1, y1 = np.ceil(allp.max(0)).astype(int) + m
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, self.ow), min(y1, self.oh)
        if x1 <= x0 or y1 <= y0: return
        bw, bh = x1 - x0, y1 - y0
        h, w = img.shape[:2]
        q0 = quads[0][0]
        area = abs(cv2.contourArea(q0.astype(np.float32)))
        shrink = math.sqrt(max(area, 1) / (w * h))
        src, f = self._src(layer, img, key, shrink)
        sh, sw = src.shape[:2]
        S = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32)
        acc = None
        for (scr, _, _) in quads:
            Hm = cv2.getPerspectiveTransform(S, (scr - [x0, y0]).astype(np.float32))
            wimg = cv2.warpPerspective(src, Hm, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            acc = wimg if acc is None else acc + wimg
            self.stats['warps'] += 1; self.stats['px'] += bw * bh
        if n > 1: acc /= n
        if blur > 0.4:
            k = blur
            if k > 6:
                ds = max(2, int(k / 3))
                small = cv2.resize(acc, (max(1, bw // ds), max(1, bh // ds)), interpolation=cv2.INTER_AREA)
                small = cv2.GaussianBlur(small, (0, 0), k / ds)
                acc = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_LINEAR)
            else:
                acc = cv2.GaussianBlur(acc, (0, 0), k)
        op = p['opacity']
        if layer.lit and lightmap is not None and self.f.get('lighting'):
            acc[..., :3] *= lightmap[y0:y1, x0:x1]
        reg = canvas[y0:y1, x0:x1]
        if layer.shadow and lpos is not None and self.f.get('shadows'):
            dist, sblur, sop = layer.shadow
            c = allp.mean(0)
            v = c - lpos; v = v / (np.linalg.norm(v) + 1e-6)
            dx, dy = v * dist * self.s
            a = acc[..., 3]
            ds = 2
            sm = cv2.resize(a, (max(1, bw // ds), max(1, bh // ds)), interpolation=cv2.INTER_AREA)
            sm = cv2.GaussianBlur(sm, (0, 0), max(0.5, sblur * self.s / ds))
            sm = cv2.resize(sm, (bw, bh), interpolation=cv2.INTER_LINEAR)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            sm = cv2.warpAffine(sm, M, (bw, bh), borderMode=cv2.BORDER_CONSTANT)
            reg *= (1 - sm * sop * op)[..., None]
        if layer.additive:
            reg += acc[..., :3] * op
        else:
            reg[...] = acc[..., :3] * op + reg * (1 - acc[..., 3:4] * op)

    def draw_glow(self, canvas, g, t, cam):
        I = val(g.intensity, t)
        if I <= 0.002: return
        q = 4
        lw, lh = self.ow // q, self.oh // q
        scr, d = project(cam, np.array([[val(g.x, t), val(g.y, t), g.z]], float), (self.ow, self.oh))
        s = cam['zoom'] / d[0] * self.s / q
        yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        r = val(g.radius, t) * s
        f = np.exp(-(((xx - scr[0][0] / q) ** 2 + (yy - scr[0][1] / q) ** 2) / (2 * r * r))) * I
        f = cv2.resize(f, (self.ow, self.oh), interpolation=cv2.INTER_LINEAR)[..., None]
        col = np.array(hex2rgb(g.color), np.float32)
        canvas[...] = 1 - (1 - canvas) * (1 - np.clip(f * col, 0, 1))

    # ---------- frame
    def frame(self, i):
        t = i / self.film.fps
        cam = self._cam(t)
        canvas = np.zeros((self.oh, self.ow, 3), np.float32)
        vis = [L for L in self.film.layers if L.start <= t < L.end]
        lit = any(getattr(L, 'lit', False) for L in vis)
        lightmap = self._lightmap(cam) if (lit and self.film.lights and self.f.get('lighting')) else None
        lpos = self._light_pos(cam)
        def depth(L):
            z = val(L.z, t) if isinstance(L, Glow) else L.props(t)['z']
            return -z
        for L in sorted(vis, key=depth):  # stable: list order breaks ties (later = on top)
            if isinstance(L, Glow):
                if self.f.get('glow'): self.draw_glow(canvas, L, t, cam)
            else: self.draw_layer(canvas, L, t, cam, lightmap, lpos)
        if self._ht is not None: canvas *= self._ht
        if self._vig is not None: canvas *= self._vig
        if self._grain is not None:
            g = self._grain[(i // 2) % len(self._grain)]
            lum = canvas.mean(2, keepdims=True)
            canvas += g[..., None] * self.film.finish['grain'] * (0.35 + 0.65 * np.sqrt(np.clip(lum, 0, 1)))
        np.clip(canvas, 0, 1, out=canvas)
        return (canvas * 255 + 0.5).astype(np.uint8)
