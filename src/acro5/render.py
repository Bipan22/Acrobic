"""render_frame(timeline, i): a pure function of the compiled timeline and the frame index.

Order (matches the colour study): world layers and elements composited in LINEAR light (premultiplied
float32) -> ropes/rigs drawn per frame between their anchors -> light (pool, flash) -> whip motion blur ->
grade -> TYPE (after the grade, so brand colours stay exact) -> grain seeded by (seed, frame) -> dither ->
sRGB uint8. No module state changes output; the caches below hold pure data only.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import colour as C
from . import easing as E
from . import geom as G
from .fonts import Registry, REPO
from .prep import load_asset, testcard


def _over(dst: np.ndarray, src_rgb: np.ndarray, src_a: np.ndarray, x0: int, y0: int, dst_a: np.ndarray | None = None):
    """Premultiplied 'over' of a sub-image into dst at (x0, y0) (and into dst_a, the layer's alpha, if given)."""
    h, w = src_a.shape[:2]
    H, W = dst.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb:
        return
    s_rgb = src_rgb[ya - y0:yb - y0, xa - x0:xb - x0]
    s_a = src_a[ya - y0:yb - y0, xa - x0:xb - x0]
    d = dst[ya:yb, xa:xb]
    d *= (1.0 - s_a)[..., None]
    d += s_rgb
    if dst_a is not None:
        da = dst_a[ya:yb, xa:xb]
        da *= (1.0 - s_a)
        da += s_a


def polyline_mask(pts: np.ndarray, width: float, W: int, H: int):
    """Anti-aliased thick polyline coverage via distance to segments, computed in its bbox only."""
    pad = width + 2
    x0 = int(max(0, math.floor(pts[:, 0].min() - pad)))
    y0 = int(max(0, math.floor(pts[:, 1].min() - pad)))
    x1 = int(min(W, math.ceil(pts[:, 0].max() + pad)))
    y1 = int(min(H, math.ceil(pts[:, 1].max() + pad)))
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    P = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], 1)
    best = np.full(len(P), 1e9, np.float32)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = (b - a).astype(np.float32)
        L2 = float(ab @ ab) or 1e-6
        t = np.clip(((P - a) @ ab) / L2, 0, 1)
        d = np.hypot(*(P - (a + t[:, None] * ab)).T)
        best = np.minimum(best, d)
    cov = np.clip(width / 2 + 0.5 - best, 0, 1).reshape(y1 - y0, x1 - x0)
    return cov, x0, y0


class Renderer:
    def __init__(self, tl: dict, root: str = REPO):
        self.tl = tl
        self.root = root
        self.W, self.H, self.fps = tl['width'], tl['height'], tl['fps']
        self.fonts = Registry(root)
        self._tex: dict = {}
        self._masks: dict = {}
        self._mip: dict = {}
        self._pool: dict = {}

    # ------------------------------------------------------------------ helpers
    def shots_at(self, f: int):
        return [s for s in self.tl['shots'] if s['live'][0] <= f < s['live'][1]]

    def _texture(self, key, build):
        if key not in self._tex:
            self._tex[key] = build()
        return self._tex[key]

    def _warp_full(self, tex: np.ndarray, M: np.ndarray, border=cv2.BORDER_REFLECT) -> np.ndarray:
        return cv2.warpAffine(tex, M[:2].astype(np.float64), (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=border)

    def _mipped(self, key, img: np.ndarray, scale: float):
        """Pre-shrink with INTER_AREA when drawing below 0.75x (audit R6: bilinear minification shimmer)."""
        if scale >= 0.75:
            return img, 1.0
        lvl = 0
        s = scale
        while s < 0.75 and lvl < 6:
            s *= 2
            lvl += 1
        f = 0.5 ** lvl
        k = (key, lvl)
        if k not in self._mip:
            h, w = img.shape[:2]
            self._mip[k] = cv2.resize(img, (max(1, int(round(w * f))), max(1, int(round(h * f)))), interpolation=cv2.INTER_AREA)
        return self._mip[k], f

    # ------------------------------------------------------------------ world
    def _layer(self, canvas, L, cam, k, sid, f):
        W, H = self.W, self.H
        off = (cam['whipx'][k], cam['whipy'][k])
        dep = L.get('depth', 1.0)
        Mc = G.camera_matrix(cam, k, dep if isinstance(dep, (int, float)) else 1.0, W, H, off)
        kind = L['kind']
        if kind in ('gradient', 'testcard'):
            os_ = 1.6

            def build():
                tw, th = int(W * os_), int(H * os_)
                if kind == 'testcard':
                    return cv2.resize(testcard(W, H), (tw, th), interpolation=cv2.INTER_LINEAR)
                ys = np.linspace(-(os_ - 1) / 2, 1 + (os_ - 1) / 2, th)
                pos = [p for p, _ in L['stops']]
                cols = np.array([C.hex_linear(c) for _, c in L['stops']])
                col = np.stack([np.interp(ys, pos, cols[:, j]) for j in range(3)], 1).astype(np.float32)
                return np.repeat(col[:, None, :], tw, 1)
            tex = self._texture((sid, id(L), kind), build)
            th, tw = tex.shape[:2]
            M = Mc @ G.translate(-(tw - W) / 2, -(th - H) / 2)
            canvas[:] = self._warp_full(tex, M)
        elif kind == 'plate':
            a = self.tl['assets'][L['asset']]
            pw, ph = a['size']
            cover = max(W / pw, H / ph) * L['overscan']

            def build():
                full = load_asset(a, self.root)['full']
                return cv2.resize(np.ascontiguousarray(full[..., :3]), (int(round(pw * cover)), int(round(ph * cover))), interpolation=cv2.INTER_AREA)
            tex = self._texture(('plate', L['asset'], L['overscan']), build)
            th, tw = tex.shape[:2]
            x0 = W / 2 - tw / 2 + L['offset'][0] * W
            y0 = H / 2 - th / 2 + L['offset'][1] * H
            canvas[:] = self._warp_full(tex, Mc @ G.translate(x0, y0))
        elif kind == 'haze':
            cy = G.apply(Mc, [[W / 2, L['y'] * H]])[0][1]
            hh = L['height'] * H * (cam['zoom'][k] ** L['depth'])
            ys = (np.arange(H, dtype=np.float32) - cy) / (hh / 2 + 1e-6)
            prof = np.exp(-ys * ys * 2.0) * L['opacity']
            col = C.hex_linear(L['color'])
            canvas *= (1 - prof)[:, None, None]
            canvas += (prof[:, None] * col)[:, None, :]
        elif kind == 'particles':
            p = L['p']
            t = f / self.fps
            col = C.hex_linear(L['color'])
            acc = np.zeros((H, W), np.float32)
            for x, y, sz, al, dp, ph in zip(p['x'], p['y'], p['size'], p['alpha'], p['depth'], p['phase']):
                px = ((x * W + L['drift_px_s'][0] * dp * t + 6 * math.sin(0.6 * t + ph)) % (W * 1.2)) - 0.1 * W
                py = ((y * H + L['drift_px_s'][1] * dp * t) % (H * 1.2)) - 0.1 * H
                Mp = G.camera_matrix(cam, k, dp, W, H, off)
                q = G.apply(Mp, [[px, py]])[0]
                r = sz * (cam['zoom'][k] ** dp)
                blur = 0.6 + abs(dp - 1.0) * 2.5          # depth of field: far and near motes are soft
                rad = int(math.ceil(r + 2 * blur)) + 1
                cx, cy = int(q[0]), int(q[1])
                if cx + rad < 0 or cy + rad < 0 or cx - rad >= W or cy - rad >= H:
                    continue
                yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
                d = np.hypot(xx - (q[0] - cx), yy - (q[1] - cy))
                spr = np.clip((r - d) / blur + 0.5, 0, 1) * al
                ya, xa = cy - rad, cx - rad
                y0, x0 = max(0, ya), max(0, xa)
                y1, x1 = min(H, cy + rad + 1), min(W, cx + rad + 1)
                sl = acc[y0:y1, x0:x1]
                sl += spr[y0 - ya:y1 - ya, x0 - xa:x1 - xa] * (1 - sl)
            canvas *= (1 - acc)[..., None]
            canvas += acc[..., None] * col

    def _part_matrices(self, s, e, k, frac=0.0):
        """Screen matrices of each part of an element at frame index k (+ fractional offset for motion blur)."""
        a = self.tl['assets'][e['asset']]
        sw, sh = a['size']
        tr = e['track']
        n = len(tr['x'])

        def at(arr):
            kk = min(max(k + frac, 0), n - 1)
            i0 = int(math.floor(kk))
            i1 = min(i0 + 1, n - 1)
            u = kk - i0
            return arr[i0] * (1 - u) + arr[i1] * u
        cam = s['camera']
        Mc = G.camera_matrix(cam, k, e['depth'], self.W, self.H, (cam['whipx'][k], cam['whipy'][k]))
        Me = Mc @ G.element_matrix(at(tr['x']), at(tr['y']), at(tr['scale']), at(tr['rot']), e['flip'], sw, sh)
        mats = {}
        parts = a.get('parts') or []
        for p in parts:
            Mp = Me
            if p.get('parent'):
                th = at(e['follow'][p['id']]) if p['id'] in e['follow'] else 0.0
                piv = (p['pivot'][0] * sw, p['pivot'][1] * sh)
                Mp = mats.get(p['parent'], Me) @ G.pivot_matrix(piv[0], piv[1], th)
            mats[p['id']] = Mp
        return Me, mats, at(tr['scale'])

    def _draw_image(self, canvas, img, M, key, scale, alpha=None):
        src, f = self._mipped(key, img, abs(scale))
        M2 = M @ G.scale(1 / f)
        h, w = src.shape[:2]
        pts = G.apply(M2, G.rect_corners(0, 0, w, h))
        x0 = int(max(0, math.floor(pts[:, 0].min()) - 1))
        y0 = int(max(0, math.floor(pts[:, 1].min()) - 1))
        x1 = int(min(self.W, math.ceil(pts[:, 0].max()) + 2))
        y1 = int(min(self.H, math.ceil(pts[:, 1].max()) + 2))
        if x1 <= x0 or y1 <= y0:
            return
        Mw = G.translate(-x0, -y0) @ M2
        out = cv2.warpAffine(src, Mw[:2], (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        _over(canvas, out[..., :3], out[..., 3], x0, y0, alpha)

    def _draw_element(self, canvas, s, e, k):
        a = self.tl['assets'][e['asset']]
        A = load_asset(a, self.root)
        tr = e['track']
        n = len(tr['x'])
        k0, k1 = max(k - 1, 0), min(k + 1, n - 1)
        speed = math.hypot(tr['x'][k1] - tr['x'][k0], tr['y'][k1] - tr['y'][k0]) / max(k1 - k0, 1)
        # motion blur only on fast moves (judder band starts ~5 px/frame); 180-degree shutter, ~1 sample / 2 px
        samples = 1 if speed < 4 else int(min(16, math.ceil(speed * 0.5 / 2)) + 1)
        if samples == 1:
            self._draw_element_once(canvas, None, s, e, k, 0.0, a, A)
            return
        acc_rgb = np.zeros_like(canvas)
        acc_a = np.zeros(canvas.shape[:2], np.float32)
        for o in np.linspace(-0.25, 0.25, samples):
            rgb = np.zeros_like(canvas)
            al = np.zeros(canvas.shape[:2], np.float32)
            self._draw_element_once(rgb, al, s, e, k, float(o), a, A)
            acc_rgb += rgb
            acc_a += al
        acc_rgb /= samples
        acc_a /= samples
        canvas *= (1.0 - acc_a)[..., None]
        canvas += acc_rgb

    def _draw_element_once(self, canvas, alpha, s, e, k, frac, a, A):
        Me, mats, sc = self._part_matrices(s, e, k, frac)
        parts = a.get('parts') or []
        if not parts:
            self._draw_image(canvas, A['full'], Me, (a['id'], 'full'), sc, alpha)
            return
        roots = [p for p in parts if not p.get('parent')]
        kids = [p for p in parts if p.get('parent')]
        for p in roots:
            img, (px, py) = A['parts'][p['id']]
            self._draw_image(canvas, img, mats[p['id']] @ G.translate(px, py), (a['id'], p['id']), sc, alpha)
        self._draw_ropes(canvas, s, e, mats, alpha)          # ropes: from the parent's anchors to the child's, every frame
        for p in kids:
            img, (px, py) = A['parts'][p['id']]
            self._draw_image(canvas, img, mats[p['id']] @ G.translate(px, py), (a['id'], p['id']), sc, alpha)

    def _draw_ropes(self, canvas, s, e, mats, alpha=None):
        a = self.tl['assets'][e['asset']]
        sw, sh = a['size']
        for c in s['ropes']:
            if c['asset'] != e['asset'] or c['a']['part'] not in mats or c['b']['part'] not in mats:
                continue
            pa = G.apply(mats[c['a']['part']], [[c['a']['at'][0] * sw, c['a']['at'][1] * sh]])[0]
            pb = G.apply(mats[c['b']['part']], [[c['b']['at'][0] * sw, c['b']['at'][1] * sh]])[0]
            st = c.get('style') or {'width_px': 3.0, 'color': '#3A2E24', 'slack': 0.04}
            d = float(np.hypot(*(pb - pa)))
            sag = 0.5 * math.sqrt(max(((1 + st['slack']) * d) ** 2 - d * d, 0.0))
            mid = (pa + pb) / 2
            u = (pb - pa) / (d + 1e-6)
            down = np.array([0.0, 1.0])
            perp = down - (down @ u) * u                 # gravity, minus the part along the rope: a taut vertical rope stays straight
            ctrl = mid + perp * sag * 2
            tt = np.linspace(0, 1, 25)[:, None]
            pts = (1 - tt) ** 2 * pa + 2 * (1 - tt) * tt * ctrl + tt ** 2 * pb
            scale = math.hypot(mats[c['a']['part']][0, 0], mats[c['a']['part']][1, 0])
            m = polyline_mask(pts, max(1.0, st['width_px'] * max(scale, 0.25)), self.W, self.H)
            if m is None:
                continue
            cov, x0, y0 = m
            col = C.hex_linear(st['color'])
            _over(canvas, cov[..., None] * col, cov, x0, y0, alpha)

    def _pool_mask(self, L):
        key = (tuple(L['center']), tuple(L['radius']), L['strength'])
        if key not in self._pool:
            yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
            r = np.sqrt(((xx / self.W - L['center'][0]) / L['radius'][0]) ** 2 + ((yy / self.H - L['center'][1]) / L['radius'][1]) ** 2)
            fall = np.clip((r - 0.35) / 0.65, 0, 1)
            fall = fall * fall * (3 - 2 * fall)
            self._pool[key] = (1 - L['strength'] * fall).astype(np.float32)
        return self._pool[key]

    def shot_linear(self, s, f) -> np.ndarray:
        k = f - s['live'][0]
        canvas = np.zeros((self.H, self.W, 3), np.float32)
        for L in s['layers']:
            if L['kind'] in ('gradient', 'testcard', 'plate'):
                self._layer(canvas, L, s['camera'], k, s['id'], f)
        for L in s['layers']:
            if L['kind'] in ('haze', 'particles'):
                self._layer(canvas, L, s['camera'], k, s['id'], f)
        for e in s['elements']:
            self._draw_element(canvas, s, e, k)
        for L in s['lights']:
            canvas *= self._pool_mask(L)[..., None]
        fl = s['camera']['flash'][k]
        if fl > 0:
            canvas += fl * (0.9 * canvas + 0.35)
        b = s['camera']['blur'][k]
        if b >= 2:
            kk = int(round(b)) | 1
            horiz = s['camera']['whipdir'] in ('left', 'right')
            canvas = cv2.blur(canvas, (kk, 1) if horiz else (1, kk), borderType=cv2.BORDER_REFLECT)
        return canvas

    def grade(self, lin: np.ndarray) -> np.ndarray:
        fz = self.tl['finish']
        out = lin * (2.0 ** fz['exposure'])
        if fz['contrast'] != 1.0:
            out = 0.18 * np.power(np.clip(out, 1e-6, None) / 0.18, fz['contrast'])
        if fz['saturation'] != 1.0:
            lum = (out @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
            out = lum + (out - lum) * fz['saturation']
        if fz['vignette'] > 0:
            v = self._pool_mask({'center': (0.5, 0.45), 'radius': (0.8, 0.7), 'strength': fz['vignette']})
            out = out * v[..., None]
        return out.astype(np.float32)

    def world_linear(self, f: int) -> np.ndarray:
        live = self.shots_at(f)
        prim = [s for s in live if s['start'] <= f < s['end']][0]
        img = self.shot_linear(prim, f)
        w, other = self._dissolve(prim, f, live)
        if other is not None:
            img = img * (1 - w) + self.shot_linear(other, f) * w
        return self.grade(img)

    def _dissolve(self, prim, f, live):
        for s in live:
            if s is prim:
                continue
            for tr in self.tl['transitions']:
                if tr['kind'] != 'dissolve':
                    continue
                c, F = tr['cut'], tr['frames']
                if c - tr['in'] <= f < c + tr['out']:
                    u = (f - (c - tr['in']) + 0.5) / F
                    later = s if s['start'] >= c else prim
                    wl = E.curve('move')(u)
                    return (wl, s) if later is s else (1 - wl, s)
        return 0.0, None

    # ------------------------------------------------------------------ type (after the grade)
    def _word_mask(self, w):
        key = (w['family']['file'], w['weight'], w['size'], w['text'])
        if key not in self._masks:
            inst = self.fonts.instance(w['family'], w['weight'], w['size'])
            self._masks[key] = inst.raster([tuple(g) for g in w['glyphs']], w['size'])
        return self._masks[key]

    def draw_text(self, canvas, s, f, weight=1.0):
        fps = self.fps
        for t in s['text']:
            if not (t['at'] <= f < t['until']):
                continue
            ex = E.progress(f, t['until'] - t['exit_s'] * fps, t['exit_s'] * fps)
            fade_out = 1.0 - E.curve('exit')(ex)
            curve = E.curve(tuple(t['curve']))
            box = t['box']
            for w in t['words']:
                start = t['at'] + w['i'] * t['stagger_s'] * fps
                if f < start - 1e-9:
                    continue
                if t['entrance'] == 'pop':
                    p = 1.0
                else:
                    p = curve(E.progress(f, start, max(t['enter_s'] * fps, 1)))
                mask, (ox, oy) = self._word_mask(w)
                if t['entrance'] == 'letters':
                    n_g = len(w['glyphs'])
                    shown = int((f - start) / max(t['letter_s'] * fps, 1)) + 1
                    if shown < n_g:
                        cut_x = int(round(w['glyphs'][shown][1])) + ox
                        mask = mask.copy()
                        mask[:, max(cut_x, 0):] = 0
                    p = 1.0
                a = mask
                blur = t['blur_px'] * (1 - p) if t['entrance'] == 'blur_rise' else 0.0
                if blur > 0.3:
                    a = cv2.GaussianBlur(a, (0, 0), blur)        # fractional sigma: no stepped blur (audit F7)
                rise = t['rise_px'] * (1 - p) if t['entrance'] == 'blur_rise' else 0.0
                opacity = p * fade_out * weight
                if opacity <= 0.001:
                    continue
                x0 = int(round(w['x'])) - ox
                y0 = int(round(w['y'] + rise)) - oy
                col = C.hex_linear(w['color'])
                aa = a * opacity
                _over(canvas, aa[..., None] * col, aa, x0, y0)
            if t['pointer']:
                self._pointer(canvas, s, t, f, box, fade_out * weight)

    def _pointer(self, canvas, s, t, f, box, op):
        pt = t['pointer']
        e = [x for x in s['elements'] if x['id'] == pt['element']]
        if not e:
            return
        e = e[0]
        k = f - s['live'][0]
        Me, mats, _ = self._part_matrices(s, e, k)
        sw, sh = self.tl['assets'][e['asset']]['size']
        tip = G.apply(Me, [[pt['at'][0] * sw, pt['at'][1] * sh]])[0]
        cx = min(max(tip[0], box[0]), box[2])
        start = np.array([cx, box[1] - 10 if tip[1] < box[1] else box[3] + 10])
        p = E.curve('enter')(E.progress(f, t['at'], 0.42 * self.fps))
        end = start + (tip - start) * p
        m = polyline_mask(np.array([start, end]), pt['width'], self.W, self.H)
        if m:
            cov, x0, y0 = m
            cov = cov * op
            _over(canvas, cov[..., None] * C.hex_linear(pt['color']), cov, x0, y0)

    # ------------------------------------------------------------------ finish
    def finish(self, lin: np.ndarray, f: int) -> np.ndarray:
        s = C.linear_to_srgb(lin)
        g = self.tl['grain']
        rng = np.random.default_rng([self.tl['seed'], f])
        if g > 0:
            n = rng.standard_normal((self.H, self.W), dtype=np.float32)
            n = cv2.GaussianBlur(n, (0, 0), 0.6) * 1.6        # fine 1.2-1.8 px grain, new every frame (audit R4)
            lum = s @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            wgt = 0.35 + 0.65 * (1 - np.abs(2 * lum - 1))       # luma-weighted: strongest in the mid-tones
            s = s + (n * g * wgt)[..., None]
        s = s * 255.0 + rng.random((self.H, self.W, 1), dtype=np.float32) - 0.5   # dither (audit R8)
        return np.clip(np.floor(s + 0.5), 0, 255).astype(np.uint8)

    def frame(self, f: int) -> np.ndarray:
        live = self.shots_at(f)
        prim = [s for s in live if s['start'] <= f < s['end']][0]
        w, other = self._dissolve(prim, f, live)
        lin = self.shot_linear(prim, f)
        if other is not None:
            lin = lin * (1 - w) + self.shot_linear(other, f) * w
        lin = self.grade(lin)
        self.draw_text(lin, prim, f, 1.0 - w if other is not None else 1.0)
        if other is not None:
            self.draw_text(lin, other, f, w)
        return self.finish(lin, f)
