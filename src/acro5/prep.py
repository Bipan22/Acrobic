"""Asset preparation on the runner (deterministic, milliseconds per image, cached in-process).

- Flat-background key (Hark generates one object per image on a flat plain background, the Peak workflow):
  Lab distance from the border median -> largest components -> choke -> feather -> despill (edge
  desaturation) -> crop. Fixes audit A1 (halos) by choking and decontaminating before premultiplying.
- Everything becomes premultiplied LINEAR-light float32 RGBA (one working space, audit C4).
- Parts are cut from the asset by their rects; each part keeps its own alpha.
- Procedural assets (data/UI graphics and TEST cards only) are drawn as filled rects per part.
- Real images (key mode flat+model / model) are NOT keyed here: the GitHub `assets` job (tools/assetprep, rembg +
  un-mixing) writes `<prepared>/<sha256>-<keyhash>.png` (straight RGBA) and the engine only reads it. A missing
  prepared file is an error, never a silent fallback to the colour key.
- Rigs: an object made of separate images (envelope + basket). Each part's pixels are its own prepared cut-out,
  trimmed to its silhouette and placed in the rig's canvas; ropes between parts are drawn per frame by render.
"""
from __future__ import annotations

import hashlib
import json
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


def key_hash(key: dict) -> str:
    """Short hash of the key settings: part of a prepared file's name (a changed setting = a new file)."""
    k = {'mode': str(key.get('mode') or 'flat+model'), 'model': str(key.get('model') or 'birefnet-general-lite'),
         'bg': str(key.get('bg') or 'auto').upper(), 'choke_px': int(key.get('choke_px', 1)), 'feather_px': float(key.get('feather_px', 1.0))}
    if int(key.get('edge_px', 2)) != 0 or key.get('fill_holes') or float(key.get('tighten', 2.5)) != 1.0:   # step 2b edge clean-up
        k['edge_px'] = int(key.get('edge_px', 2))
        k['fill_holes'] = int(key.get('fill_holes', 0) or 0)
        k['tighten'] = float(key.get('tighten', 2.5))
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:12]


def prepared_dir(root: str) -> str:
    return os.environ.get('ACRO5_PREPARED') or os.path.join(root, 'work', 'prepared')


def prepared_path(asset: dict, root: str) -> str:
    return os.path.join(prepared_dir(root), f"{asset['sha256']}-{key_hash(asset['key'])}.png")


def depth_path(asset: dict, root: str) -> str:
    return os.path.join(prepared_dir(root), f"{asset['sha256']}-depth-da2s.png")


class PreparedMissing(FileNotFoundError):
    pass


def load_depth(asset: dict, root: str) -> np.ndarray:
    """Depth-Anything-V2-Small map made in the GitHub assets job: float32 0 (far) .. 1 (near), image size."""
    p = depth_path(asset, root)
    if not os.path.exists(p):
        raise PreparedMissing(f'asset {asset["id"]}: no depth map {os.path.basename(p)} (the GitHub assets job makes it; a plate with parallax needs it)')
    d = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
    return d


def _trim(rgba: np.ndarray, thr=0.02):
    ys, xs = np.nonzero(rgba[..., 3] > thr)
    if not len(xs):
        return rgba
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _compose_rig(asset: dict, root: str) -> dict:
    cw, ch = asset['canvas']
    full = np.zeros((ch, cw, 4), np.float32)
    parts, placed, part_scale = {}, {}, {}
    for p in asset['parts']:
        src = asset['src_assets'][p['id']]
        img = _trim(load_asset(src, root)['full']).copy()
        ex, sat = p.get('exposure', 0.0) or 0.0, p.get('saturation', 1.0)
        if ex or (sat is not None and sat != 1.0):          # match separately generated parts to each other
            rgb = img[..., :3] * (2.0 ** ex)
            lum = (rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
            img[..., :3] = np.clip(lum + (rgb - lum) * (1.0 if sat is None else sat), 0, None)
        x0, y0, x1, y1 = p['rect'][0] * cw, p['rect'][1] * ch, p['rect'][2] * cw, p['rect'][3] * ch
        th, tw = img.shape[:2]
        sc = min((x1 - x0) / tw, (y1 - y0) / th)
        nw, nh = max(1, int(round(tw * sc))), max(1, int(round(th * sc)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        img[..., :3] = np.minimum(img[..., :3], img[..., 3:4])            # premultiplied stays valid after resampling
        img = np.clip(img, 0, None)
        px = int(round((x0 + x1) / 2 - nw / 2))
        py = int(round({'top': y0, 'bottom': y1 - nh, 'center': (y0 + y1) / 2 - nh / 2}[p.get('align') or 'center']))
        parts[p['id']] = (img, (px, py))
        placed[p['id']] = [px, py, px + nw, py + nh]
        part_scale[p['id']] = float(sc)                   # source image px -> rig canvas px (the look's softness uses it)
        xa, ya, xb, yb = max(px, 0), max(py, 0), min(px + nw, cw), min(py + nh, ch)
        if xb > xa and yb > ya:
            s_ = img[ya - py:yb - py, xa - px:xb - px]
            d = full[ya:yb, xa:xb]
            d *= (1 - s_[..., 3:4])
            d += s_
    return {'full': full, 'parts': parts, 'size': (cw, ch), 'placed': placed, 'part_scale': part_scale}


def resolve_anchor(A: dict, asset: dict, at: dict) -> list:
    """An anchor -> asset pixels. Rig anchors are fractions of the part's placed box; plain-asset anchors are
    fractions of the asset image. snap slides the point along one axis to the part's real silhouette edge
    (alpha >= 0.5), so a rope always starts ON the object, never in the air beside it."""
    pid = at['part']
    img, (ox, oy) = A['parts'][pid]
    h, w = img.shape[:2]
    if asset['kind'] == 'rig':
        bx0, by0, bx1, by1 = A['placed'][pid]
        x, y = bx0 + at['at'][0] * (bx1 - bx0), by0 + at['at'][1] * (by1 - by0)
    else:
        sw, sh = A['size']
        x, y = at['at'][0] * sw, at['at'][1] * sh
    snap = at.get('snap')
    if snap:
        al = img[..., 3] >= 0.5
        lx, ly = int(np.clip(round(x - ox), 0, w - 1)), int(np.clip(round(y - oy), 0, h - 1))
        if snap == 'nearest':
            pass                                # only the step onto the nearest solid pixel below
        elif snap in ('top', 'bottom'):
            col = np.nonzero(al[:, max(lx - 1, 0):lx + 2].any(1))[0]
            if len(col):
                ly = int(col.min()) + 1 if snap == 'top' else int(col.max()) - 1
        else:
            row = np.nonzero(al[max(ly - 1, 0):ly + 2].any(0))[0]
            if len(row):
                lx = int(row.min()) + 1 if snap == 'left' else int(row.max()) - 1
        if not al[ly, lx]:                      # a corner can sit on a feathered pixel: step onto the nearest solid one
            r = 24
            ya, xa = max(ly - r, 0), max(lx - r, 0)
            win = al[ya:ly + r + 1, xa:lx + r + 1]
            yy, xx = np.nonzero(win)
            if len(xx):
                i = int(np.argmin((yy + ya - ly) ** 2 + (xx + xa - lx) ** 2))
                ly, lx = int(yy[i] + ya), int(xx[i] + xa)
        x, y = lx + ox + 0.5, ly + oy + 0.5
    return [float(x), float(y)]


def load_asset(asset: dict, root: str) -> dict:
    """-> {'full': premul linear RGBA, 'parts': {id: (rgba, (x0, y0) px offset in full)}, 'size': (w, h)}"""
    key = (asset['id'], asset.get('sha256') or '', repr(asset.get('draw')), repr(asset.get('parts')), repr(asset.get('canvas')),
           key_hash(asset['key']) if asset.get('key') else '', prepared_dir(root) if asset.get('key') else '',
           repr(sorted((k, v.get('sha256')) for k, v in (asset.get('src_assets') or {}).items())))
    if key in _CACHE:
        return _CACHE[key]
    if asset['kind'] == 'rig':
        res = _compose_rig(asset, root)
        _CACHE[key] = res
        return res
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
            if k.get('mode', 'flat') == 'flat':
                rgba = key_flat(np.asarray(im.convert('RGB')), k.get('bg', 'auto'), k.get('choke_px', 1), k.get('feather_px', 1.0))
            else:
                pp = prepared_path(asset, root)
                if not os.path.exists(pp):
                    raise PreparedMissing(f'asset {asset["id"]}: prepared cut-out {os.path.basename(pp)} is missing: the GitHub '
                                          f'assets job (rembg {k.get("model")} + un-mixing) makes it; never keyed silently here')
                rgba = np.asarray(Image.open(pp).convert('RGBA'), np.float32) / 255.0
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
