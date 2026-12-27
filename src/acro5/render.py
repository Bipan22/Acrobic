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
from .prep import load_asset, load_depth, testcard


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
        self._grid = None
        self._dt: dict = {}

    def step_k(self, k: int, step_fps) -> int:
        """Stepped animation (12 fps = 'on twos'): hold each pose for fps/step frames."""
        if not step_fps or step_fps >= self.fps:
            return k
        return int(math.floor(math.floor(k * step_fps / self.fps) * self.fps / step_fps + 1e-6))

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
            if not L.get('parallax'):
                canvas[:] = self._warp_full(tex, Mc @ G.translate(x0, y0))
            else:
                canvas[:] = self._depth_warp(tex, a, L, cam, k, off, x0, y0)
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
            t = (f - k + self.step_k(k, L.get('step_fps'))) / self.fps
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

    def _depth_warp(self, tex, a, L, cam, k, off, x0, y0):
        """Per-pixel parallax: each plate pixel moves like a layer at depth + near * z (z: 0 far .. 1 near, from the
        Depth-Anything-V2-Small map). Inverse mapping by fixed-point iteration (2 passes), one remap of the plate."""
        W, H = self.W, self.H
        th, tw = tex.shape[:2]

        def build():
            d = load_depth(a, self.root)
            d = cv2.resize(d, (tw, th), interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(d, (0, 0), max(1.0, tw / 600.0))      # soft depth edges: no tearing
        dtex = self._texture(('depth', a['id'], tw, th), build)
        if self._grid is None:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            self._grid = (xx, yy)
        xx, yy = self._grid
        dep = L['depth']
        T = G.translate(x0, y0)
        maps = []
        for d_ in (dep, dep + L['parallax']['near']):
            inv = np.linalg.inv(G.camera_matrix(cam, k, d_, W, H, off) @ T)
            maps.append((inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2], inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]))
        (fx, fy), (nx, ny) = maps
        z = cv2.remap(dtex, fx.astype(np.float32), fy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for _ in range(2):
            sx = (fx + (nx - fx) * z).astype(np.float32)
            sy = (fy + (ny - fy) * z).astype(np.float32)
            z = cv2.remap(dtex, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        sx = (fx + (nx - fx) * z).astype(np.float32)
        sy = (fy + (ny - fy) * z).astype(np.float32)
        return cv2.remap(tex, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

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

    def element_layer(self, s, e, k, only=None):
        """The element alone (parts + ropes), premultiplied linear RGB + alpha, full frame, before its look.
        only=('part', id) or ('ropes', None) draws just that piece of a rig (each part is lit on its own)."""
        a = self.tl['assets'][e['asset']]
        A = load_asset(a, self.root)
        tr = e['track']
        n = len(tr['x'])
        step = e.get('step_fps')
        k = self.step_k(k, step)
        k0, k1 = max(k - 1, 0), min(k + 1, n - 1)
        speed = math.hypot(tr['x'][k1] - tr['x'][k0], tr['y'][k1] - tr['y'][k0]) / max(k1 - k0, 1)
        # motion blur only on fast moves (judder band starts ~5 px/frame); 180-degree shutter, ~1 sample / 2 px.
        # Stepped elements never blur (a held drawing is sharp, that is the look).
        samples = 1 if (speed < 4 or step) else int(min(16, math.ceil(speed * 0.5 / 2)) + 1)
        acc_rgb = np.zeros((self.H, self.W, 3), np.float32)
        acc_a = np.zeros((self.H, self.W), np.float32)
        offs = [0.0] if samples == 1 else np.linspace(-0.25, 0.25, samples)
        for o in offs:
            if samples == 1:
                self._draw_element_once(acc_rgb, acc_a, s, e, k, 0.0, a, A, only)
                break
            rgb = np.zeros_like(acc_rgb)
            al = np.zeros_like(acc_a)
            self._draw_element_once(rgb, al, s, e, k, float(o), a, A, only)
            acc_rgb += rgb
            acc_a += al
        if samples > 1:
            acc_rgb /= samples
            acc_a /= samples
        return acc_rgb, acc_a

    def _plate_up(self, s, k) -> float:
        """How much the shot's plate is enlarged on screen (texture px -> screen px); 1 = native sharpness."""
        up = 0.0
        for L in s['layers']:
            if L['kind'] == 'plate':
                pw, ph = self.tl['assets'][L['asset']]['size']
                dep = L.get('depth', 1.0)
                up = max(up, max(self.W / pw, self.H / ph) * L['overscan'] * (s['camera']['zoom'][k] ** (dep if isinstance(dep, (int, float)) else 1.0)))
        return up or 1.0

    def _draw_element(self, canvas, s, e, k):
        a = self.tl['assets'][e['asset']]
        parts = a.get('parts') or []
        f = s['live'][0] + k
        if a['kind'] == 'rig' and parts and e.get('look'):
            # every part of a rig is lit into the plate ON ITS OWN (its own shading ramp, rim, softness, grain), then
            # the ropes, then the hanging parts: a separately generated part can never look pasted on
            A = load_asset(a, self.root)
            sc_el = self._part_matrices(s, e, self.step_k(k, e.get('step_fps')))[2]
            roots = [p for p in parts if not p.get('parent')]
            kids = [p for p in parts if p.get('parent')]
            for g in [('part', p) for p in roots] + [('ropes', None)] + [('part', p) for p in kids]:
                rgb, al = self.element_layer(s, e, k, (g[0], g[1]['id'] if g[1] else None))
                ys, xs = np.nonzero(al > 0.002)
                if not len(xs):
                    continue
                if g[0] == 'part':
                    L = g[1].get('look') or e['look']
                    src_up = abs(sc_el) * (A.get('part_scale') or {}).get(g[1]['id'], 1.0)
                    self._apply_look(canvas, rgb, al, L, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                                     s, k, (self.tl['seed'], f, e['id'], g[1]['id']), src_up)
                canvas *= (1.0 - al)[..., None]
                canvas += rgb
            return
        rgb, al = self.element_layer(s, e, k)
        ys, xs = np.nonzero(al > 0.002)
        if not len(xs):
            return
        if e.get('look'):
            sc_el = self._part_matrices(s, e, self.step_k(k, e.get('step_fps')))[2]
            self._apply_look(canvas, rgb, al, e['look'], (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                             s, k, (self.tl['seed'], f, e['id'], ''), abs(sc_el))
        canvas *= (1.0 - al)[..., None]
        canvas += rgb

    @staticmethod
    def _noise_sigma(lum: np.ndarray, mask: np.ndarray, blk: int = 12):
        """Noise level (std of the fine high-pass, sRGB units) of the FLATTEST blocks in mask: the 20th percentile of
        per-block std, so texture (rocks, wicker) does not count as grain. None when there are too few blocks."""
        hp = lum - cv2.GaussianBlur(lum, (0, 0), 1.0)
        h, w = lum.shape
        hb, wb = h // blk, w // blk
        if hb < 1 or wb < 1:
            return None
        hp = hp[:hb * blk, :wb * blk].reshape(hb, blk, wb, blk)
        m = mask[:hb * blk, :wb * blk].reshape(hb, blk, wb, blk).all(axis=(1, 3))
        if m.sum() < 6:
            return None
        sd = hp.std(axis=(1, 3))[m]
        return float(np.percentile(sd, 20))

    def _apply_look(self, canvas, rgb, al, L, bb, s=None, k=0, seed=None, src_up=1.0):
        """Light the cut-out into its plate (in place on rgb and al): the plate's softness, colour/exposure match to
        the plate behind it, key light + directional shading ramp (warm lit side, cool darker far side and underside)
        + rim from the plate's light direction, a sky-coloured edge glow on the shade side (never a dark rim), light
        wrap at the edges, the plate's own grain; contact shadow onto the canvas."""
        W, H = self.W, self.H
        pad = int(max(L['wrap_px'] * 3, 30) + 8)
        x0, y0, x1, y1 = max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, W), min(bb[3] + pad, H)
        fg = rgb[y0:y1, x0:x1]
        a = al[y0:y1, x0:x1]
        bg = canvas[y0:y1, x0:x1]
        lumw = np.array([0.2126, 0.7152, 0.0722], np.float32)
        # optics: as soft as the plate. Blur only what the plate's enlargement adds beyond the cut-out's own
        soft = L.get('soften_px')
        if soft is None and s is not None:
            sp, se = max(self._plate_up(s, k) - 1.0, 0.0), max(float(src_up) - 1.0, 0.0)
            soft = float(np.clip(math.sqrt(max(sp * sp - se * se, 0.0)), 0.0, 1.0))
        if soft and soft > 0.05:
            fg = cv2.GaussianBlur(fg, (0, 0), soft)
            a = cv2.GaussianBlur(a, (0, 0), soft)
            al[y0:y1, x0:x1] = a
        aw = float(a.sum())
        if aw < 1:
            rgb[y0:y1, x0:x1] = fg
            return
        un = fg / np.maximum(a, 1e-4)[..., None]
        if L['match'] > 0:
            fgm = (un * a[..., None]).reshape(-1, 3).sum(0) / aw
            bgm = bg.reshape(-1, 3).mean(0) + 1e-5
            lf, lb = float(fgm @ lumw) + 1e-5, float(bgm @ lumw)
            chroma = np.clip((bgm / lb) / (fgm / lf + 1e-5), 0.8, 1.25) ** L['match']
            expo = float(np.clip(lb / lf, 0.5, 2.0) ** (0.35 * L['match']))
            un = un * (chroma * expo).astype(np.float32)
        k_ = L.get('key')
        th = math.radians(k_['dir_deg'] if k_ else -60.0)
        lx, ly = math.cos(th), math.sin(th)
        hh, ww = a.shape
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        cx = float((xx * a).sum() / aw)
        cy = float((yy * a).sum() / aw)
        half = 0.5 * math.hypot(bb[2] - bb[0], bb[3] - bb[1]) + 1
        proj = np.clip(((xx - cx) * lx + (yy - cy) * ly) / half, -1, 1)      # +1 = the side facing the light
        if k_:
            un = un * (1 + k_['strength'] * 0.5 * proj)[..., None]
        sh = L.get('shade')
        if sh:
            def tint(col):
                c = np.clip(col, 1e-4, None)
                return np.clip(c / max(float(c @ lumw), 1e-4), 0.5, 1.6).astype(np.float32)
            lit_c = C.hex_linear(k_['color'] if (sh['lit_color'] == 'key' and k_) else (sh['lit_color'] if sh['lit_color'] != 'key' else '#FFF4E6'))
            if sh['dark_color'] == 'auto':
                bm = a < 0.02
                bl = bg[bm] if bm.sum() > 50 else bg.reshape(-1, 3)
                ll = bl @ lumw
                dark_c = bl[ll <= np.percentile(ll, 25)].mean(0)
            else:
                dark_c = C.hex_linear(sh['dark_color'])
            T_lit, T_dark = tint(lit_c), tint(dark_c)
            sm = lambda v: v * v * (3 - 2 * v)
            litw = sm(np.clip(proj, 0, 1))
            shw = sm(np.clip(-proj, 0, 1))
            yo = np.nonzero(a.max(1) > 0.5)[0]
            ybot = float(yo.max()) if len(yo) else cy + 1
            uw = sm(np.clip((yy - cy) / max(ybot - cy, 1.0), 0, 1))
            dk = np.clip(sh['dark'] * shw + sh['under'] * uw, 0, 0.9)
            cool = (dk / max(sh['dark'] + sh['under'], 1e-6) * sh['cool'])[..., None]
            un = un * (1 + sh['lit'] * litw[..., None] * T_lit) * (1 - dk)[..., None] * (1 + (T_dark - 1) * cool)
        ab = None
        if k_ and k_['rim'] > 0:
            r = max(1, int(round(k_['rim_px'])))
            band = np.clip(a - cv2.erode(a, np.ones((2 * r + 1, 2 * r + 1), np.uint8)), 0, 1)
            ab = cv2.GaussianBlur(a, (0, 0), max(2.0, r * 2.0))
            gx = cv2.Sobel(ab, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ab, cv2.CV_32F, 0, 1, ksize=3)
            nrm = np.sqrt(gx * gx + gy * gy) + 1e-6
            facing = np.clip(-(gx * lx + gy * ly) / nrm, 0, 1)        # outward normal . light direction
            un = un + (k_['rim'] * band * facing)[..., None] * C.hex_linear(k_['color'])
        if L.get('edge_glow', 0) > 0:
            # the plate's own light (sky) wrapping the edge that faces AWAY from the sun: a faint glow, never dark
            r = L['edge_glow_px']
            band = np.clip(a - cv2.erode(a, np.ones((2 * int(math.ceil(r)) + 1,) * 2, np.uint8)), 0, 1)
            ab2 = cv2.GaussianBlur(a, (0, 0), max(2.0, r * 2.0))
            gx = cv2.Sobel(ab2, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ab2, cv2.CV_32F, 0, 1, ksize=3)
            nrm = np.sqrt(gx * gx + gy * gy) + 1e-6
            away = np.clip((gx * lx + gy * ly) / nrm, 0, 1)
            outside = np.clip(1 - a, 0, 1)
            sky = cv2.GaussianBlur(bg * outside[..., None], (0, 0), 2 * r + 2) / np.maximum(cv2.GaussianBlur(outside, (0, 0), 2 * r + 2), 1e-3)[..., None]
            un = un + (L['edge_glow'] * band * away)[..., None] * sky
        if L['wrap'] > 0:
            bgb = cv2.GaussianBlur(bg, (0, 0), L['wrap_px'])
            inner = np.clip(1.0 - cv2.GaussianBlur(a, (0, 0), L['wrap_px'] / 2), 0, 1) * 2.0
            wm = np.clip(inner, 0, 1) * L['wrap']
            un = un * (1 - wm[..., None]) + bgb * wm[..., None]
        if L.get('grain_match', True) and seed is not None:
            # the plate's own noise (measured on its flattest blocks around the object) added to the cleaner cut-out
            ls = C.linear_to_srgb(np.clip(bg, 0, 1)) @ lumw
            lf_ = C.linear_to_srgb(np.clip(un, 0, 1)) @ lumw
            sb = self._noise_sigma(ls, a < 0.01)
            sf = self._noise_sigma(lf_, cv2.erode((a > 0.99).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            if sb is not None and sf is not None and sb > sf:
                add = min(math.sqrt(sb * sb - sf * sf), 0.03)
                import zlib
                rng = np.random.default_rng([int(seed[0]), int(seed[1]), zlib.crc32(f'{seed[2]}/{seed[3]}'.encode())])
                n = cv2.GaussianBlur(rng.standard_normal(a.shape, dtype=np.float32), (0, 0), max(0.5, (soft or 0) + 0.3))
                n = n / (float(n.std()) + 1e-6)
                srgb = C.linear_to_srgb(np.clip(un, 0, None)) + (n * add)[..., None]
                un = C.srgb_to_linear(np.clip(srgb, 0, None)).astype(np.float32)
        rgb[y0:y1, x0:x1] = np.clip(un, 0, None) * a[..., None]
        sh = L.get('shadow')
        if sh:
            ys, xs = np.nonzero(al > 0.5)
            if len(xs):
                bot = ys.max()
                foot = xs[ys >= bot - max(3, (bot - ys.min()) * 0.06)]
                cx = float(foot.mean())
                wpx = (xs.max() - xs.min()) * sh['width'] / 2
                cyy = bot + sh['offset_px']
                pad2 = int(sh['blur_px'] * 3)
                ex0, ex1 = int(max(cx - wpx - pad2, 0)), int(min(cx + wpx + pad2, W))
                ey0, ey1 = int(max(cyy - sh['height_px'] - pad2, 0)), int(min(cyy + sh['height_px'] + pad2, H))
                if ex1 > ex0 and ey1 > ey0:
                    m = np.zeros((ey1 - ey0, ex1 - ex0), np.float32)
                    cv2.ellipse(m, (int(cx - ex0), int(cyy - ey0)), (max(1, int(wpx)), max(1, int(sh['height_px'] / 2))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
                    m = cv2.GaussianBlur(m, (0, 0), sh['blur_px']) * sh['opacity']
                    canvas[ey0:ey1, ex0:ex1] *= (1 - m)[..., None]

    def _draw_element_once(self, canvas, alpha, s, e, k, frac, a, A, only=None):
        Me, mats, sc = self._part_matrices(s, e, k, frac)
        parts = a.get('parts') or []
        if not parts:
            self._draw_image(canvas, A['full'], Me, (a['id'], 'full'), sc, alpha)
            return
        if only is not None:
            if only[0] == 'ropes':
                self._draw_ropes(canvas, s, e, mats, alpha)
            else:
                img, (px, py) = A['parts'][only[1]]
                self._draw_image(canvas, img, mats[only[1]] @ G.translate(px, py), (a['id'], only[1]), sc, alpha)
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

    @staticmethod
    def _rope_ends(c, mats, sw, sh):
        qa = c['a'].get('px') or [c['a']['at'][0] * sw, c['a']['at'][1] * sh]
        qb = c['b'].get('px') or [c['b']['at'][0] * sw, c['b']['at'][1] * sh]
        return G.apply(mats[c['a']['part']], [qa])[0], G.apply(mats[c['b']['part']], [qb])[0]

    def rope_gaps(self, s, f) -> list:
        """Still-lint L07: for every drawn rope, how far (screen px) each end is from the nearest opaque pixel
        (alpha >= 0.5) of the part it is tied to, at frame f. 0 = the rope starts on the object."""
        k = f - s['live'][0]
        out = []
        for e in s['elements']:
            a = self.tl['assets'][e['asset']]
            A = load_asset(a, self.root)
            sw, sh = a['size']
            Me, mats, sc = self._part_matrices(s, e, self.step_k(k, e.get('step_fps')))
            for c in s['ropes']:
                if c['asset'] != e['asset'] or c['a']['part'] not in mats or c['b']['part'] not in mats:
                    continue
                ends = self._rope_ends(c, mats, sw, sh)
                gaps = []
                for end, q in zip(('a', 'b'), ends):
                    pid = c[end]['part']
                    img, (px, py) = A['parts'][pid]
                    key = (a['id'], pid)
                    if key not in self._dt:
                        self._dt[key] = cv2.distanceTransform((img[..., 3] < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
                    dt = self._dt[key]
                    inv = np.linalg.inv(mats[pid] @ G.translate(px, py))
                    u, v = G.apply(inv, [q])[0]
                    hh, ww = dt.shape
                    ui, vi = int(np.clip(round(u), 0, ww - 1)), int(np.clip(round(v), 0, hh - 1))
                    outside = math.hypot(u - ui, v - vi)
                    gaps.append(round(float((dt[vi, ui] + outside) * abs(sc)), 2))
                out.append({'rope': c['id'], 'element': e['id'], 'gap_a_px': gaps[0], 'gap_b_px': gaps[1],
                            'a_px': [round(float(x), 1) for x in ends[0]], 'b_px': [round(float(x), 1) for x in ends[1]]})
        return out

    def _draw_ropes(self, canvas, s, e, mats, alpha=None):
        a = self.tl['assets'][e['asset']]
        sw, sh = a['size']
        for c in s['ropes']:
            if c['asset'] != e['asset'] or c['a']['part'] not in mats or c['b']['part'] not in mats:
                continue
            pa, pb = self._rope_ends(c, mats, sw, sh)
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
            if st.get('shade_color'):
                # a round cable: the half facing away from the key light is darker
                lk = (e.get('look') or {}).get('key') or {}
                th = math.radians(lk.get('dir_deg', -60.0))
                lv = np.array([math.cos(th), math.sin(th)])
                nv = np.array([-u[1], u[0]])
                if nv @ lv > 0:
                    nv = -nv                                   # nv now points away from the light
                w_ = max(1.0, st['width_px'] * max(scale, 0.25))
                m2 = polyline_mask(pts + nv * w_ * 0.25, w_ * 0.5, self.W, self.H)
                if m2 is not None:
                    cov2, xa, ya = m2
                    _over(canvas, cov2[..., None] * C.hex_linear(st['shade_color']), cov2, xa, ya, alpha)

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

    def draw_text(self, canvas, s, f, weight=1.0, alpha_out=None):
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
                _over(canvas, aa[..., None] * col, aa, x0, y0, alpha_out)
            if t['pointer']:
                self._pointer(canvas, s, t, f, box, fade_out * weight, alpha_out)

    def _pointer(self, canvas, s, t, f, box, op, alpha_out=None):
        pt = t['pointer']
        e = [x for x in s['elements'] if x['id'] == pt['element']]
        if not e:
            return
        e = e[0]
        k = self.step_k(f - s['live'][0], e.get('step_fps'))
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
            _over(canvas, cov[..., None] * C.hex_linear(pt['color']), cov, x0, y0, alpha_out)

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
