"""Still-lint: GitHub measures every approval still against lolly's rules, so Hark reads a short report instead of
doing the checking itself. Every check is a pixel or geometry MEASUREMENT on the exact frame that was rendered.

  L01 body cropped by the frame (person/creature alpha touches the frame edge)
  L02 on-screen text punctuation (full stop at the end, curly apostrophe/quote, middle dot)
  L03 orange / yellow / gold / amber in text or graphics (measured on the drawn text + pointer pixels)
  L04 shadow or glow around text (pixels changed by the text layer OUTSIDE the glyph shapes)
  L05 text outside the title-safe box
  L06 more than 2 text items on screen
  L07 rope / chain end not on its object (screen px from the end to the nearest opaque pixel of its part)
  L08 empty opening (no subject on screen at frame 0)
  L09 the hero (keep_clear) covered by another element or by text, or cut by the frame edge
  L10 looks like another video (perceptual hash of the stills and raw images vs every other video in the repo)

Outputs: lint.json (all numbers), lint.md (short summary, also written to the job summary), contact.png.
Exit 1 when any check FAILs (the artifacts are uploaded either way).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

from . import colour as C

ROPE_TOL_PX = 2.0
HALO_TOL = 0.003            # mean linear-light change in the ring around glyphs (no shadow/glow = ~0)
COVER_TOL = 0.01            # fraction of the hero's alpha that may be covered
PHASH_TOL = 10              # Hamming distance (of 64 bits) at or below which two pictures count as the same picture


# ------------------------------------------------------------------ perceptual hash (similarity gate)
def phash(img: np.ndarray) -> int:
    g = img if img.ndim == 2 else cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g)[:8, :8].ravel()
    med = np.median(d[1:])
    bits = 0
    for v in d:
        bits = (bits << 1) | int(v > med)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


def similarity_index(root: str, exclude_dir: str) -> dict:
    """Perceptual hashes of every picture of every OTHER video in the repo (raw images, approved stills)."""
    from PIL import Image
    idx = {}
    ex = os.path.abspath(exclude_dir) if exclude_dir else None
    for p in sorted(glob.glob(os.path.join(root, 'videos', '*', '**', '*.png'), recursive=True) +
                    glob.glob(os.path.join(root, 'videos', '*', '**', '*.jpg'), recursive=True)):
        if ex and os.path.abspath(p).startswith(ex + os.sep):
            continue
        try:
            with Image.open(p) as im:
                idx[os.path.relpath(p, root)] = phash(np.asarray(im.convert('RGB')))
        except Exception:
            continue
    return idx


def similar(h: int, idx: dict, tol: int = PHASH_TOL) -> list:
    return sorted(((hamming(h, v), k) for k, v in idx.items() if hamming(h, v) <= tol))[:3]


# ------------------------------------------------------------------ pure measurement helpers (unit tested)
def halo_score(with_text: np.ndarray, without_text: np.ndarray, footprint: np.ndarray) -> float:
    """Mean change the text layer made in a ring 3-15 px OUTSIDE the glyph shapes (a shadow or glow shows here)."""
    fp = (footprint > 0.02).astype(np.uint8)
    if not fp.any():
        return 0.0
    near = cv2.dilate(fp, np.ones((7, 7), np.uint8))
    far = cv2.dilate(fp, np.ones((31, 31), np.uint8))
    ring = (far > 0) & (near == 0)
    if not ring.any():
        return 0.0
    d = np.abs(with_text - without_text).mean(-1)
    return float(d[ring].mean())


def warm_fraction(rgb_lin: np.ndarray, alpha: np.ndarray) -> tuple[float, list]:
    """Fraction of drawn text/graphic pixels whose colour is orange/yellow/gold/amber (+ the worst colours)."""
    m = alpha > 0.6
    if not m.any():
        return 0.0, []
    col = rgb_lin[m] / alpha[m][:, None]
    s8 = np.clip(C.linear_to_srgb(np.clip(col, 0, 1)) * 255 + 0.5, 0, 255).astype(np.uint8)
    q = (s8 // 8) * 8 + 4
    uniq, cnt = np.unique(q, axis=0, return_counts=True)
    bad, worst = 0, []
    for u, c in zip(uniq, cnt):
        h = '#%02X%02X%02X' % tuple(int(x) for x in u)
        if C.banned_warm(h):
            bad += c
            worst.append((int(c), h))
    return bad / m.sum(), [h for _, h in sorted(worst, reverse=True)[:3]]


def touches_edge(alpha: np.ndarray, px: int = 2) -> bool:
    a = alpha > 0.5
    return bool(a[:px].any() or a[-px:].any() or a[:, :px].any() or a[:, -px:].any())


PUNCT_RULES = [(lambda t: t.rstrip().endswith('.'), 'ends with a full stop'),
               (lambda t: any(c in t for c in '\u2018\u2019\u201c\u201d\u02bc'), 'curly apostrophe/quote'),
               (lambda t: '\u00b7' in t or '\u2022' in t, 'middle dot (use a colon)')]


# ------------------------------------------------------------------ the lint
class Lint:
    def __init__(self, tl: dict, root: str):
        from .render import Renderer
        self.tl, self.root = tl, root
        self.R = Renderer(tl, root)
        self.W, self.H = tl['width'], tl['height']
        self.rows = []

    def add(self, frame, code, ok, msg, value=None):
        self.rows.append({'frame': frame, 'code': code, 'status': 'PASS' if ok else 'FAIL', 'msg': msg, 'value': value})

    def prim(self, f):
        return [s for s in self.R.shots_at(f) if s['start'] <= f < s['end']][0]

    def visible_text(self, s, f):
        return [t for t in s['text'] if t['at'] <= f < t['until']]

    def footprint(self, s, f, items):
        fp = np.zeros((self.H, self.W), np.float32)
        for t in items:
            for w in t['words']:
                mask, (ox, oy) = self.R._word_mask(w)
                x0, y0 = int(round(w['x'])) - ox, int(round(w['y'])) - oy
                h, ww = mask.shape
                xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + ww, self.W), min(y0 + h, self.H)
                if xb > xa and yb > ya:
                    fp[ya:yb, xa:xb] = np.maximum(fp[ya:yb, xa:xb], mask[ya - y0:yb - y0, xa - x0:xb - x0])
            if t['pointer']:
                tmp = np.zeros((self.H, self.W, 3), np.float32)
                pa = np.zeros((self.H, self.W), np.float32)
                self.R._pointer(tmp, s, t, f, t['box'], 1.0, pa)
                fp = np.maximum(fp, pa)
        return fp

    def frame(self, f: int):
        R, tl, fps = self.R, self.tl, self.tl['fps']
        s = self.prim(f)
        k = f - s['live'][0]
        # elements one by one (the same layers the renderer composites), in draw order
        layers = [(e, R.element_layer(s, e, k)[1]) for e in s['elements']]
        for e, al in layers:
            if e['body']:
                self.add(f, 'L01', not touches_edge(al), f'{e["id"]}: whole body inside the frame', bool(touches_edge(al)))
        vis = self.visible_text(s, f)
        for t in vis:
            bad = [why for rule, why in PUNCT_RULES if rule(t['text'])]
            self.add(f, 'L02', not bad, f'{t["text"]!r}: ' + (', '.join(bad) if bad else 'punctuation ok'))
        if vis:
            base = R.world_linear(f)
            txt = base.copy()
            ta = np.zeros((self.H, self.W), np.float32)
            R.draw_text(txt, s, f, 1.0, ta)
            only = np.zeros_like(base)
            oa = np.zeros((self.H, self.W), np.float32)
            R.draw_text(only, s, f, 1.0, oa)
            frac, worst = warm_fraction(only, oa)
            self.add(f, 'L03', frac < 0.01, f'text/graphic pixels in orange/yellow/gold/amber: {frac:.1%}' + (f' {worst}' if worst else ''), round(frac, 4))
            done = [t for t in vis if f >= t['at'] + (len(t['words']) - 1) * t['stagger_s'] * fps + t['enter_s'] * fps
                    and f < t['until'] - t['exit_s'] * fps]
            if done:
                hs = halo_score(txt, base, self.footprint(s, f, done))
                self.add(f, 'L04', hs <= HALO_TOL, f'change outside the glyphs (shadow/glow) {hs:.4f} (limit {HALO_TOL})', round(hs, 5))
            sx0, sy0, sx1, sy1 = (tl['safe'][0] * self.W, tl['safe'][1] * self.H, tl['safe'][2] * self.W, tl['safe'][3] * self.H)
            for t in vis:
                bx0, by0, bx1, by1 = t['box']
                ok = bx0 >= sx0 - 1 and by0 >= sy0 - 1 and bx1 <= sx1 + 1 and by1 <= sy1 + 1
                self.add(f, 'L05', ok, f'{t["text"]!r} box {[int(v) for v in t["box"]]} inside safe {[int(sx0), int(sy0), int(sx1), int(sy1)]}')
        self.add(f, 'L06', len(vis) <= 2, f'{len(vis)} text item(s) on screen', len(vis))
        for g in R.rope_gaps(s, f):
            worst = max(g['gap_a_px'], g['gap_b_px'])
            self.add(f, 'L07', worst <= ROPE_TOL_PX, f'{g["rope"]}: ends {g["gap_a_px"]} px / {g["gap_b_px"]} px from their objects (limit {ROPE_TOL_PX})', worst)
        if f == 0:
            cov = max((float((al > 0.5).mean()) for _, al in layers), default=0.0)
            self.add(f, 'L08', (not s['elements']) or cov > 0.002, f'subject coverage at frame 0: {cov:.1%}', round(cov, 4))
        for i, (e, al) in enumerate(layers):
            if not e.get('keep_clear'):
                continue
            occ = np.zeros_like(al)
            for e2, al2 in layers[i + 1:]:
                occ = np.maximum(occ, al2)
            if vis:
                occ = np.maximum(occ, cv2.dilate((self.footprint(s, f, vis) > 0.02).astype(np.float32), np.ones((9, 9), np.uint8)))
            tot = float(al.sum()) or 1.0
            covered = float((al * occ).sum()) / tot
            self.add(f, 'L09', covered <= COVER_TOL and not touches_edge(al), f'{e["id"]} (hero): {covered:.1%} covered, cut by frame edge: {touches_edge(al)}', round(covered, 4))


def contact_sheet(paths: list, previews: list, out: str, root: str):
    from PIL import Image, ImageDraw, ImageFont
    tiles = []
    for p in paths:
        im = Image.open(p).convert('RGB')
        w = 360
        im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        tiles.append((os.path.basename(p), im))
    for p in previews:
        im = Image.open(p).convert('RGB')
        im.thumbnail((360, 640))
        tiles.append((os.path.basename(p), im))
    if not tiles:
        return
    cols = min(4, len(tiles))
    th = max(t[1].height for t in tiles) + 34
    sheet = Image.new('RGB', (cols * 370 + 10, ((len(tiles) + cols - 1) // cols) * th + 10), (18, 20, 24))
    try:
        font = ImageFont.truetype(os.path.join(root, 'fonts', 'intertight', 'InterTight[wght].ttf'), 20)
    except Exception:
        font = ImageFont.load_default()
    d = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(tiles):
        x, y = 10 + (i % cols) * 370, 10 + (i // cols) * th
        sheet.paste(im, (x, y))
        d.text((x, y + im.height + 6), name, fill=(232, 232, 232), font=font)
    sheet.save(out)


def run(tl_path: str, stills_dir: str, out_dir: str, root: str, plan_path: str = '', previews_dir: str = '',
        prep_report: str = '') -> dict:
    tl = json.load(open(tl_path))
    os.makedirs(out_dir, exist_ok=True)
    L = Lint(tl, root)
    paths = sorted(glob.glob(os.path.join(stills_dir, 'still_*.png')))
    frames = [int(re.findall(r'(\d+)', os.path.basename(p))[-1]) for p in paths]
    for f in sorted(set(frames) | {0}):
        L.frame(f)
    # L10 similarity vs every other video in the repo
    from PIL import Image
    vdir = os.path.dirname(os.path.abspath(plan_path)) if plan_path else os.path.join(root, 'videos', tl['plan_id'])
    idx = similarity_index(root, vdir)
    sim_rows = []
    for p in paths:
        hits = similar(phash(np.asarray(Image.open(p).convert('RGB'))), idx)
        sim_rows.append({'still': os.path.basename(p), 'nearest': hits})
        L.add(int(re.findall(r'(\d+)', os.path.basename(p))[-1]), 'L10', not hits,
              f'{os.path.basename(p)} vs {len(idx)} pictures of other videos: ' + ('; '.join(f'{k} (distance {d})' for d, k in hits) if hits else 'nothing alike'))
    for aid, a in tl['assets'].items():
        if a.get('file') and os.path.exists(os.path.join(root, a['file'])):
            hits = similar(phash(np.asarray(Image.open(os.path.join(root, a['file'])).convert('RGB'))), idx)
            L.add(-1, 'L10', not hits, f'raw image {aid} vs other videos: ' + ('; '.join(f'{k} (distance {d})' for d, k in hits) if hits else 'nothing alike'))
    prev = sorted(glob.glob(os.path.join(previews_dir, '*_check.png'))) if previews_dir else []
    contact_sheet(paths, prev, os.path.join(out_dir, 'contact.png'), root)
    fails = [r for r in L.rows if r['status'] == 'FAIL']
    prep = json.load(open(prep_report)) if prep_report and os.path.exists(prep_report) else None
    rep = {'timeline': tl['hash'], 'plan_id': tl['plan_id'], 'stills': [os.path.basename(p) for p in paths], 'checks': L.rows,
           'fails': len(fails), 'similar_index_size': len(idx), 'prep': prep}
    json.dump(rep, open(os.path.join(out_dir, 'lint.json'), 'w'), indent=1)
    md = [f"## Still-lint {tl['plan_id']}: {'PASS' if not fails else 'FAIL'} ({len(L.rows)} checks, {len(fails)} failed, {len(paths)} stills)", '']
    for r in fails:
        md.append(f"- FAIL {r['code']} frame {r['frame']}: {r['msg']}")
    md += ['', '| frame | code | result | measured |', '|---|---|---|---|']
    for r in L.rows:
        md.append(f"| {r['frame']} | {r['code']} | {r['status']} | {r['msg']} |")
    if prep:
        md += ['', f"Asset prep: {prep.get('made')} made, {prep.get('cache_hits')} from cache, {prep.get('total_s')} s"]
        for it in prep.get('items', []):
            md.append(f"- {it['asset']} ({it['kind']}, cache {it.get('cache')}): halo {it.get('halo_before', '-')} -> {it.get('halo_after', '-')}, {it.get('seconds', 0)} s")
    open(os.path.join(out_dir, 'lint.md'), 'w').write('\n'.join(md) + '\n')
    gh = os.environ.get('GITHUB_STEP_SUMMARY')
    if gh:
        with open(gh, 'a') as fh:
            fh.write('\n'.join(md[:2 + len(fails)]) + '\n\nFull table: artifact lint.md\n')
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--timeline', required=True)
    ap.add_argument('--stills', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--plan', default='')
    ap.add_argument('--previews', default='')
    ap.add_argument('--prep-report', default='')
    a = ap.parse_args(argv)
    root = os.environ.get('ACRO5_ROOT', os.getcwd())
    rep = run(a.timeline, a.stills, a.out, root, a.plan, a.previews, a.prep_report)
    print(open(os.path.join(a.out, 'lint.md')).read().split('\n| frame')[0])
    if rep['fails']:
        if os.environ.get('GITHUB_ACTIONS'):
            for r in rep['checks']:
                if r['status'] == 'FAIL':
                    print(f"::error title=still-lint {r['code']}::frame {r['frame']}: {r['msg']}")
        sys.exit(1)


if __name__ == '__main__':
    main()
