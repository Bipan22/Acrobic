"""GitHub `assets` job: turn Hark's RAW generated images into engine-ready files. Hark commits raw images only.

For every cut-out whose key mode is `flat+model` or `model`:
  1. matte: rembg (BiRefNet-general-lite by default, MIT; u2net / isnet Apache-2.0) finds the object body;
     the flat-background colour key gives the exact edge and the real see-through gaps;
     alpha = key alpha inside the (dilated) model body, raised to the model alpha where the model is sure the
     object is there but its colour is close to the background (a white highlight on a pale background).
  2. stray specks (components < 0.2 % of the object) removed.
  3. UN-MIX the known flat background out of every edge pixel: F = (I - (1 - a) * B) / a. This is despill and
     de-halo in one step (the green/teal/white fringe comes from exactly that mix), then a 1 px choke + feather.
  -> work/prepared/<sha256>-<keyhash>.png (straight RGBA) + previews/<id>_{check,black,white}.png.
For every plate a shot uses with `parallax`:
  Depth-Anything-V2-Small (Apache-2.0, ONNX via onnxruntime, sha256-pinned in models.lock) -> 16-bit depth
  PNG, 0 = far .. 65535 = near (2nd-98th percentile normalised) -> work/prepared/<sha256>-depth-da2s.png.
Files that already exist (restored from the Actions cache, keyed by image sha256 + code + lock) are skipped.
Writes prep_report.json (timings, models, edge-halo measurements before/after).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from acro5.prep import depth_path, key_flat, key_hash, prepared_dir, prepared_path  # noqa: E402

MODELS = os.environ.get('ACRO5_MODELS') or os.path.expanduser('~/.cache/acro5-models')


def lock():
    out = {}
    for ln in open(os.path.join(HERE, 'models.lock')):
        if '=' in ln and not ln.startswith('#'):
            k, v = ln.strip().split('=', 1)
            out[k] = v
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def fetch_da2s() -> str:
    L = lock()
    os.makedirs(MODELS, exist_ok=True)
    p = os.path.join(MODELS, 'depth-anything-v2-small.onnx')
    if not os.path.exists(p) or sha256(p) != L['DA2S_SHA256']:
        print('downloading Depth-Anything-V2-Small (pinned)', flush=True)
        tmp = p + '.part'
        urllib.request.urlretrieve(L['DA2S_URL'], tmp)
        got = sha256(tmp)
        if got != L['DA2S_SHA256']:
            raise SystemExit(f'Depth-Anything-V2-Small sha256 mismatch: {got} (pinned {L["DA2S_SHA256"]})')
        os.replace(tmp, p)
    return p


# ------------------------------------------------------------------ cut-outs
def bg_colour(rgb8: np.ndarray, bg: str) -> np.ndarray:
    if bg and bg.lower() != 'auto':
        h = bg.lstrip('#')
        return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0
    b = np.concatenate([rgb8[:6].reshape(-1, 3), rgb8[-6:].reshape(-1, 3), rgb8[:, :6].reshape(-1, 3), rgb8[:, -6:].reshape(-1, 3)])
    return np.median(b, 0).astype(np.float32) / 255.0


_SESS = {}


def model_alpha(rgb8: np.ndarray, model: str) -> np.ndarray:
    os.environ.setdefault('U2NET_HOME', os.path.join(MODELS, 'rembg'))
    from rembg import new_session, remove
    if model not in _SESS:
        _SESS[model] = new_session(model)
    m = remove(Image.fromarray(rgb8), session=_SESS[model], only_mask=True, post_process_mask=False)
    return np.asarray(m, np.float32) / 255.0


def edge_halo(rgb: np.ndarray, a: np.ndarray, bgc: np.ndarray) -> float:
    """Mean closeness of the outer edge ring's colour to the background colour (0 = no fringe, 1 = pure bg)."""
    ring = (a > 0.3) & (cv2.erode((a > 0.3).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    if not ring.any():
        return 0.0
    d = np.linalg.norm(rgb[ring] - bgc, axis=1)
    return float(np.clip(1 - d / 0.35, 0, 1).mean())


def tighten(a: np.ndarray, gain: float) -> np.ndarray:
    """Smooth the matte contour (1 px Gaussian: no stair-steps) and make its ramp `gain` times steeper around 0.5, so
    a soft generated edge (often 5-8 px wide) cannot blur into the plate as a halo. Real see-through detail far from
    0.5 (hair, smoke) is pushed toward 0 or 1, so leave tighten at 1 for those objects."""
    ab = cv2.GaussianBlur(a, (0, 0), 1.0)
    return np.clip((ab - 0.5) * gain + 0.5, 0, 1).astype(np.float32)


def edge_ramp(a: np.ndarray) -> float:
    """Mean width (px) of the matte's soft edge: pixels with 0.05 < alpha < 0.95 per pixel of contour length."""
    soft = ((a > 0.05) & (a < 0.95)).sum()
    solid = (a >= 0.5).astype(np.uint8)
    contour = (solid - cv2.erode(solid, np.ones((3, 3), np.uint8))).sum()
    return float(soft) / max(float(contour), 1.0)


def key_spill(F: np.ndarray, bgc: np.ndarray) -> np.ndarray:
    """How much of the key colour's dominant channel a pixel carries beyond the other two (green screen: G - max(R, B)).
    Zero for a background that is not a saturated chroma colour (then nothing is despilled)."""
    hi = int(np.argmax(bgc))
    others = [i for i in range(3) if i != hi]
    if bgc[hi] - max(bgc[others[0]], bgc[others[1]]) < 0.4:
        return np.zeros(F.shape[:2], np.float32)
    return np.clip(F[..., hi] - np.maximum(F[..., others[0]], F[..., others[1]]), 0, 1).astype(np.float32)


def despill(F: np.ndarray, a: np.ndarray, bgc: np.ndarray, spill: np.ndarray):
    """Classic chroma despill on every object pixel: the key's dominant channel is limited to the larger of the
    other two (green screen: G <= max(R, B)), so key light bounced into shadows or seen through slits turns neutral
    dark instead of green. Safe because the key colour is chosen far from the object's own colours."""
    m = (spill > 0.0) & (a > 0.0)
    if not m.any():
        return F, 0
    hi = int(np.argmax(bgc))
    F = F.copy()
    F[..., hi] = np.where(m, F[..., hi] - spill, F[..., hi])
    return F, int(m.sum())


def fill_holes(a: np.ndarray, F: np.ndarray, close_px: int, max_frac: float = 0.02):
    """Fill small see-through holes: ENCLOSED holes (alpha < 0.5 regions that do not reach the image border and are
    smaller than max_frac of the object) and slits narrower than close_px (a morphological closing of the solid
    matte): alpha -> 1, colour inpainted from the object around them. For objects that have no real gaps (a
    balloon mouth showing the key colour through a slit, a hole a model punched), never for rigging or fences."""
    solid = (a >= 0.5).astype(np.uint8)
    r = max(1, int(close_px))
    closed = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    holes = (closed == 0).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(holes, 4)
    h, w = a.shape
    obj = float((a >= 0.5).sum()) or 1.0
    fill = np.zeros_like(holes)
    for k in range(1, n):
        x, y, ww, hh, area = st[k]
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h or area > max_frac * obj:
            continue
        fill[lbl == k] = 1
    fill |= ((closed > 0) & (solid == 0)).astype(np.uint8)
    if not fill.any():
        return a, F, 0
    fill_d = cv2.dilate(fill, np.ones((3, 3), np.uint8))          # include the soft rim of each hole
    near = cv2.dilate(fill, np.ones((9, 9), np.uint8)).astype(bool)
    src = (fill_d.astype(bool) | (near & (a < 0.6))).astype(np.uint8)   # never inpaint FROM key-coloured edge pixels
    rgb8 = (np.clip(F, 0, 1) * 255 + 0.5).astype(np.uint8)
    inp = cv2.inpaint(rgb8, src, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    m = fill_d.astype(bool) | (near & (a < 0.6) & closed.astype(bool))
    F = F.copy()
    F[m] = inp[m]
    a = a.copy()
    a[m] = 1.0
    return a, F, int(fill.sum())


def edge_from_interior(F: np.ndarray, a: np.ndarray, edge_px: int) -> np.ndarray:
    """The outer edge_px of the object take the colour of the object just inside them (normalised blur of the
    solid interior), blended by distance: a dark/coloured fringe left in the source image or by the key can no
    longer show as a rim. Texture deeper than edge_px is untouched."""
    solid = (a >= 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    core = (dist > edge_px + 0.5).astype(np.float32)
    Fi = np.zeros_like(F)
    got = np.zeros(a.shape, bool)
    for sig in (edge_px + 1.0, 3.0 * edge_px + 2.0, 12.0):
        num = cv2.GaussianBlur(F * core[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(core, (0, 0), sig)
        ok = (den > 0.02) & ~got
        Fi[ok] = num[ok] / den[ok][:, None]
        got |= ok
    wgt = np.clip(1.0 - (dist - 0.5) / (edge_px + 0.5), 0, 1)
    wgt[a < 0.5] = 1.0                       # the feathered outside of the edge: interior colour only
    wgt = (wgt * got * (a > 0.0))[..., None]
    return (F * (1 - wgt) + Fi * wgt).astype(np.float32)


def edge_darkness(F: np.ndarray, a: np.ndarray) -> float:
    """How much darker the outer 2 px ring of the object is than the band 4-8 px inside it (0 = not darker,
    0.3 = the edge is 30 % darker: a dark rim a viewer sees as a bad cut-out). Measured on the prepared file."""
    solid = (a >= 0.5).astype(np.uint8)
    if not solid.any():
        return 0.0
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    lum = F @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ring = (dist > 0) & (dist <= 2.0)
    inner = (dist >= 4.0) & (dist <= 8.0)
    if not ring.any() or not inner.any():
        return 0.0
    return float(max(0.0, 1.0 - lum[ring].mean() / max(lum[inner].mean(), 1e-4)))


def matte(rgb8: np.ndarray, key: dict) -> tuple[np.ndarray, dict]:
    mode = key.get('mode') or 'flat+model'
    bgc = bg_colour(rgb8, key.get('bg') or 'auto')
    a_key = key_flat(rgb8, key.get('bg') or 'auto', choke_px=0, feather_px=0.6)[..., 3]
    info = {'bg': '#%02X%02X%02X' % tuple(int(round(c * 255)) for c in bgc)}
    if mode == 'flat':
        a = a_key
    else:
        t0 = time.time()
        a_m = model_alpha(rgb8, key.get('model') or 'birefnet-general-lite')
        info['model_s'] = round(time.time() - t0, 2)
        if mode == 'model':
            a = a_m
        else:
            gate = cv2.dilate((a_m > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
            gate = cv2.GaussianBlur(gate, (0, 0), 2.0)
            sure = np.where(a_m > 0.9, a_m, 0.0).astype(np.float32)
            sure = cv2.erode(sure, np.ones((5, 5), np.uint8))       # never let the coarse model edge widen the object
            a = np.maximum(a_key * gate, sure)
            info['model_rescued_px'] = int(((sure > 0.5) & (a_key < 0.5)).sum())
    # stray specks
    m = (a > 0.5).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = st[1:, 4].max()
        keep = np.zeros_like(m)
        for k in range(1, n):
            if st[k, 4] >= max(0.002 * big, 40):
                keep[lbl == k] = 1
        a = a * cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32)
    rgb = rgb8.astype(np.float32) / 255.0
    info['halo_before'] = round(edge_halo(rgb, a, bgc), 4)
    # un-mix the known flat background out of the edge (despill + de-halo in one step). For a two-colour mix
    # I = a*F + (1-a)*B with B known and F taken from the nearby interior, alpha is the projection of (I-B) on
    # (F-B) and the true colour follows from it. Far from usable interior colour, fall back to the key alpha.
    solid = cv2.erode((a >= 0.98).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    Fi = np.zeros_like(rgb)
    got = np.zeros(a.shape, np.float32)
    for sig in (3.0, 8.0, 20.0):
        num = cv2.GaussianBlur(rgb * solid[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(solid, (0, 0), sig)
        ok = (den > 0.02) & (got == 0)
        Fi[ok] = num[ok] / den[ok][:, None]
        got[ok] = 1
    band = cv2.dilate(((a > 0.02) & (a < 0.98)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (a > 0.0)
    band &= got > 0
    D = Fi - bgc
    nd = (D * D).sum(-1)
    usable = band & (nd > 0.01)
    a_est = np.clip(((rgb - bgc) * D).sum(-1) / np.maximum(nd, 1e-6), 0, 1)
    a = np.where(usable, a_est, a).astype(np.float32)
    F = rgb.copy()
    part = (a > 0.02) & (a < 0.995)
    F[part] = np.clip((rgb[part] - (1 - a[part])[:, None] * bgc) / a[part][:, None], 0, 1)
    F[usable & (a <= 0.02)] = Fi[usable & (a <= 0.02)]
    spill = key_spill(F, bgc)
    if int(key.get('fill_holes', 0) or 0) > 0:
        a, F, info['holes_filled_px'] = fill_holes(np.where(spill > 0.25, 0.0, a).astype(np.float32), F, int(key['fill_holes']))
        spill = key_spill(F, bgc)
    F, info['despilled_px'] = despill(F, a, bgc, spill)
    info['edge_ramp_before_px'] = round(edge_ramp(a), 2)
    tg = float(key.get('tighten', 2.5))
    if tg > 1.0:
        a = tighten(a, tg)
    cp = int(key.get('choke_px', 1))
    if cp:
        a = cv2.erode(a, np.ones((2 * cp + 1, 2 * cp + 1), np.uint8))
    fp = float(key.get('feather_px', 1.0))
    if fp > 0:
        a = cv2.GaussianBlur(a, (0, 0), fp)
    a = np.clip(a, 0, 1)
    info['edge_ramp_after_px'] = round(edge_ramp(a), 2)
    info['edge_dark_before'] = round(edge_darkness(F, a), 4)
    ep = int(key.get('edge_px', 2))
    if ep > 0:
        F = edge_from_interior(F, a, ep)
    info['edge_dark_after'] = round(edge_darkness(F, a), 4)
    info['halo_after'] = round(edge_halo(F, a, bgc), 4)
    info['coverage'] = round(float((a > 0.5).mean()), 4)
    return np.dstack([F, a]), info


def previews(rgba: np.ndarray, out_dir: str, aid: str):
    os.makedirs(out_dir, exist_ok=True)
    h, w = rgba.shape[:2]
    s = min(1.0, 900 / max(h, w))
    small = cv2.resize(rgba, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    a = small[..., 3:4]
    yy, xx = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    chk = np.where(((yy // 24 + xx // 24) % 2)[..., None] == 0, 0.78, 0.55).astype(np.float32) * np.ones(3, np.float32)
    for name, bgc in (('check', chk), ('black', np.zeros(3, np.float32)), ('white', np.ones(3, np.float32))):
        img = small[..., :3] * a + bgc * (1 - a)
        Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(out_dir, f'{aid}_{name}.png'))


# ------------------------------------------------------------------ depth
_DS = None


def depth_map(rgb8: np.ndarray) -> np.ndarray:
    global _DS
    import onnxruntime as ort
    if _DS is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        _DS = ort.InferenceSession(fetch_da2s(), so, providers=['CPUExecutionProvider'])
    h, w = rgb8.shape[:2]
    sc = 518 / min(h, w)
    nh, nw = max(14, int(round(h * sc / 14)) * 14), max(14, int(round(w * sc / 14)) * 14)
    x = cv2.resize(rgb8, (nw, nh), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = x.transpose(2, 0, 1)[None]
    name = _DS.get_inputs()[0].name
    d = _DS.run(None, {name: x})[0].reshape(nh, nw).astype(np.float32)     # relative inverse depth: larger = nearer
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('--out', default='')
    ap.add_argument('--previews', default='work/previews')
    ap.add_argument('--report', default='work/prep_report.json')
    a = ap.parse_args(argv)
    if a.out:
        os.environ['ACRO5_PREPARED'] = os.path.abspath(a.out)
    plan = json.load(open(a.plan))
    out = prepared_dir(ROOT)
    os.makedirs(out, exist_ok=True)
    rep = {'plan': a.plan, 'items': [], 'cache_hits': 0, 'made': 0}
    parallax = {L['asset'] for s in plan['shots'] for L in s['layers'] if L.get('kind') == 'plate' and L.get('parallax')}
    t_all = time.time()
    for asset in plan.get('assets', []):
        if asset.get('kind') == 'cutout' and asset.get('key') and (asset['key'].get('mode') or 'flat+model') != 'flat':
            p = prepared_path(asset, ROOT)
            item = {'asset': asset['id'], 'kind': 'cutout', 'file': os.path.basename(p), 'keyhash': key_hash(asset['key'])}
            if os.path.exists(p):
                rep['cache_hits'] += 1
                item['cache'] = 'hit'
                if os.path.exists(p + '.json'):
                    item.update({k: v for k, v in json.load(open(p + '.json')).items() if k not in ('cache',)})
                rgba = np.asarray(Image.open(p).convert('RGBA'), np.float32) / 255.0
            else:
                t0 = time.time()
                src = os.path.join(ROOT, asset['file'])
                if sha256(src) != asset['sha256']:
                    raise SystemExit(f'{asset["id"]}: {asset["file"]} does not match its sha256 in the plan')
                rgb8 = np.asarray(Image.open(src).convert('RGB'))
                rgba, info = matte(rgb8, asset['key'])
                Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGBA').save(p, optimize=False)
                item.update(info)
                item['seconds'] = round(time.time() - t0, 2)
                json.dump(info | {'seconds': item['seconds']}, open(p + '.json', 'w'))   # cached beside the PNG
                item['cache'] = 'miss'
                rep['made'] += 1
            item['sha256'] = sha256(p)
            previews(rgba, a.previews, asset['id'])
            rep['items'].append(item)
            print(json.dumps(item), flush=True)
        if asset.get('kind') == 'plate' and asset['id'] in parallax:
            p = depth_path(asset, ROOT)
            item = {'asset': asset['id'], 'kind': 'depth', 'file': os.path.basename(p), 'model': 'depth-anything-v2-small'}
            if os.path.exists(p):
                rep['cache_hits'] += 1
                item['cache'] = 'hit'
            else:
                t0 = time.time()
                rgb8 = np.asarray(Image.open(os.path.join(ROOT, asset['file'])).convert('RGB'))
                d = depth_map(rgb8)
                cv2.imwrite(p, (d * 65535 + 0.5).astype(np.uint16))
                os.makedirs(a.previews, exist_ok=True)
                cv2.imwrite(os.path.join(a.previews, f'{asset["id"]}_depth.png'), cv2.resize((d * 255).astype(np.uint8), None, fx=0.4, fy=0.4))
                item['seconds'] = round(time.time() - t0, 2)
                item['cache'] = 'miss'
                rep['made'] += 1
            item['sha256'] = sha256(p)
            rep['items'].append(item)
            print(json.dumps(item), flush=True)
    rep['total_s'] = round(time.time() - t_all, 2)
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    json.dump(rep, open(a.report, 'w'), indent=1)
    gh = os.environ.get('GITHUB_STEP_SUMMARY')
    if gh:
        with open(gh, 'a') as f:
            f.write(f"### Asset prep: {rep['made']} made, {rep['cache_hits']} from cache, {rep['total_s']} s\n\n| asset | kind | cache | s | halo before -> after |\n|---|---|---|---|---|\n")
            for it in rep['items']:
                f.write(f"| {it['asset']} | {it['kind']} | {it.get('cache')} | {it.get('seconds', '')} | {it.get('halo_before', '')} -> {it.get('halo_after', '')} (dark edge {it.get('edge_dark_before', '')} -> {it.get('edge_dark_after', '')}, soft edge {it.get('edge_ramp_before_px', '')} -> {it.get('edge_ramp_after_px', '')} px) |\n")
    print(f"assets: {rep['made']} made, {rep['cache_hits']} cached, {rep['total_s']} s")


if __name__ == '__main__':
    main()
