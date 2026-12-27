"""Asset preparation on the runner (deterministic, milliseconds per image, cached in-process).

- Flat-background key (Hark generates one object per image on a flat plain background, the Peak workflow):
  Lab distance from the border median -> largest components -> choke -> feather -> despill (edge
  desaturation) -> crop. Fixes audit A1 (halos) by choking and decontaminating before premultiplying.
- Everything becomes premultiplied LINEAR-light float32 RGBA (one working space, audit C4).
- Parts are cut from the asset by their rects; each part keeps its own alpha.
- Procedural assets (data/UI graphics and TEST cards only) are drawn as filled rects per part.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from . import colour as C

_CACHE: dict = {}


def key_flat(rgb8: np.ndarray, bg: str = 'auto', choke_px: int = 1, feather_px: float = 1.0, d0=10.0, d1=28.0):
    """rgb8: HxWx3 uint8 sRGB. Returns straight-alpha float RGBA (sRGB colour) at full size."""
    bgr = rgb8[..., ::-1].copy()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    if bg == 'auto':
        b = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3), lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
        bgl = np.median(b, 0)
    else:
        r, g, bb = C.hex_rgb(bg)
        bgl = cv2.cvtColor(np.uint8([[[bb, g, r]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    d = np.sqrt((((lab - bgl) * np.array([0.5, 1.0, 1.0], np.float32)) ** 2).sum(-1))
    a = np.clip((d - d0) / (d1 - d0), 0, 1).astype(np.float32)
    m = (a > 0.5).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k, 4] > 0.002 * h * w:
            keep[lbl == k] = 1
    a = a * cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32)
    if choke_px:
        a = cv2.erode(a, np.ones((2 * choke_px + 1, 2 * choke_px + 1), np.uint8))
    if feather_px > 0:
        a = cv2.GaussianBlur(a, (0, 0), feather_px)
    rgb = rgb8.astype(np.float32) / 255.0
    edge = (np.clip(1 - a, 0, 1) * (a > 0.01))[..., None]
    lum = (rgb * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
    rgb = rgb * (1 - 0.85 * edge) + lum * 0.85 * edge        # despill the fringe
    return np.dstack([rgb, a]).astype(np.float32)


def to_premul_linear(rgba_srgb: np.ndarray) -> np.ndarray:
    lin = C.srgb_to_linear(rgba_srgb[..., :3])
    a = rgba_srgb[..., 3:4]
    return np.dstack([lin * a, a]).astype(np.float32)


def load_asset(asset: dict, root: str) -> dict:
    """-> {'full': premul linear RGBA, 'parts': {id: (rgba, (x0, y0) px offset in full)}, 'size': (w, h)}"""
    key = (asset['id'], asset.get('sha256') or repr(asset.get('draw')))
    if key in _CACHE:
        return _CACHE[key]
    if asset['kind'] == 'procedural':
        d = asset['draw']
        w, h = d['w'], d['h']
        full = np.zeros((h, w, 4), np.float32)
        parts = asset.get('parts') or [{'id': '_all', 'rect': [0, 0, 1, 1]}]
        cols = d.get('colors') or []
        for i, p in enumerate(parts):
            col = C.hex_linear(cols[i] if i < len(cols) else d['color'])
            x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(p['rect'], (w, h, w, h)))
            full[y0:y1, x0:x1, :3] = col
            full[y0:y1, x0:x1, 3] = 1.0
            if d['kind'] == 'bars':          # vertical stripes in the part (TEST cards)
                k = max(1, len(cols))
                for j in range(k):
                    xa = x0 + (x1 - x0) * j // k
                    xb = x0 + (x1 - x0) * (j + 1) // k
                    full[y0:y1, xa:xb, :3] = C.hex_linear(cols[j])
        out_full = full
    else:
        from PIL import Image
        im = Image.open(os.path.join(root, asset['file']))
        if asset['kind'] == 'cutout' and asset.get('key'):
            k = asset['key']
            rgba = key_flat(np.asarray(im.convert('RGB')), k.get('bg', 'auto'), k.get('choke_px', 1), k.get('feather_px', 1.0))
        else:
            rgba = np.asarray(im.convert('RGBA'), np.float32) / 255.0
        out_full = to_premul_linear(rgba)
    h, w = out_full.shape[:2]
    parts = {}
    for p in asset.get('parts') or []:
        x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(p['rect'], (w, h, w, h)))
        parts[p['id']] = (out_full[y0:y1, x0:x1].copy(), (x0, y0))
    res = {'full': out_full, 'parts': parts, 'size': (w, h)}
    _CACHE[key] = res
    return res


def testcard(W: int, H: int) -> np.ndarray:
    """A TEST card plate in linear light (no orange/yellow; grid + bars + corner marks)."""
    cols = ['#E8E8E8', '#3FE0FF', '#2EE59D', '#FF4FC3', '#FF2D55', '#3A6BFF', '#202020']
    img = np.zeros((H, W, 3), np.float32) + C.hex_linear('#11161C')
    bw = W // len(cols)
    for i, c in enumerate(cols):
        img[int(H * 0.08):int(H * 0.30), i * bw:(i + 1) * bw] = C.hex_linear(c)
    ramp = np.linspace(0, 1, W, dtype=np.float32)
    img[int(H * 0.31):int(H * 0.35)] = C.srgb_to_linear(ramp)[None, :, None]
    g = C.hex_linear('#3A4654')
    for x in range(0, W, W // 12):
        img[:, x:x + 2] = g
    for y in range(0, H, W // 12):
        img[y:y + 2, :] = g
    c = C.hex_linear('#F4EEE3')
    img[H // 2 - 1:H // 2 + 2, W // 2 - 60:W // 2 + 60] = c
    img[H // 2 - 60:H // 2 + 60, W // 2 - 1:W // 2 + 2] = c
    for (x, y) in ((0, 0), (W - 80, 0), (0, H - 80), (W - 80, H - 80)):
        img[y:y + 80, x:x + 6] = c
        img[y:y + 6, x:x + 80] = c
    return img
