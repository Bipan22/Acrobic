"""Font service: font FILES in the repo (never system names), pinned by sha256, instanced to a static font at
the exact weight with fontTools, shaped with HarfBuzz (real GPOS kerning, ligatures), rasterised by FreeType
from the SAME static instance (so shaped advances == drawn outlines).

Fixes from the audit / style-system study:
  F1 glyph clipping   -> each glyph bitmap is placed at its real bearing into a canvas sized from the real
                         bitmaps (no fixed per-glyph box).
  F2 bright seams     -> glyph coverage is united with 'over' (a + b - a*b), never added then clipped.
  F3 no shaping       -> HarfBuzz.
  F4 silent axes      -> weight outside the axis range raises; axes set by tag, not index.
  style-system #2     -> shape and draw from one static instance (no 54 px collisions).
  style-system #6     -> .notdef (glyph 0) raises; missing characters are listed.
  style-system #7     -> no hinting, subpixel positioning (no 'breathing' on slow scales).
"""
from __future__ import annotations

import hashlib
import io
import os

import numpy as np

REPO = os.environ.get('ACRO5_ROOT', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
CACHE = os.environ.get('ACRO5_FONT_CACHE', os.path.join(REPO, '.cache', 'fonts'))


class FontError(ValueError):
    pass


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _layout_features(tt) -> set:
    tags = set()
    for t in ('GSUB', 'GPOS'):
        if t in tt:
            tags |= {r.FeatureTag for r in tt[t].table.FeatureList.FeatureRecord}
    return tags


class Instance:
    """One static font at one weight (and optical size)."""

    def __init__(self, path: str, src_sha: str, label: str):
        from fontTools.ttLib import TTFont
        import uharfbuzz as hb
        self.path, self.sha, self.label = path, src_sha, label
        data = open(path, 'rb').read()
        self.tt = TTFont(io.BytesIO(data))
        self.cmap = self.tt.getBestCmap()
        self.features = _layout_features(self.tt)
        self.upem = self.tt['head'].unitsPerEm
        self.hb_face = hb.Face(hb.Blob(data))
        self._ft = None

    def missing(self, text: str) -> list:
        return sorted({ch for ch in text if not ch.isspace() and ord(ch) not in self.cmap})

    def shape(self, text: str, size_px: float, features: dict | None = None, tracking_em: float = 0.0):
        """-> ([(glyph_id, x, y)], advance_px). Raises on .notdef."""
        import uharfbuzz as hb
        font = hb.Font(self.hb_face)
        font.scale = (self.upem, self.upem)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(font, buf, features or {'kern': True, 'liga': True})
        k = size_px / self.upem
        x, out = 0.0, []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            if info.codepoint == 0:
                raise FontError(f'{self.label}: .notdef (missing glyph) while shaping {text!r}')
            out.append((info.codepoint, x + pos.x_offset * k, -pos.y_offset * k))
            x += pos.x_advance * k + tracking_em * size_px
        if out:
            x -= tracking_em * size_px
        return out, x

    def metrics(self, size_px: float):
        hhea = self.tt['hhea']
        k = size_px / self.upem
        return hhea.ascent * k, -hhea.descent * k

    def _face(self):
        if self._ft is None:
            import freetype
            self._ft = freetype.Face(self.path)
        return self._ft

    def raster(self, glyphs, size_px: float, pad: int = 4):
        """Coverage mask (float32 0..1) of a shaped run + the pen origin inside it.
        Returns (mask, (ox, oy)) where (ox, oy) is where x=0 on the baseline sits in the mask."""
        import freetype
        face = self._face()
        face.set_char_size(int(round(size_px * 64)))
        flags = freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
        bits = []
        for gid, x, y in glyphs:
            fx = x - np.floor(x)
            face.set_transform(freetype.Matrix(0x10000, 0, 0, 0x10000),
                               freetype.Vector(int(round(fx * 64)), int(round(y * 64))))
            face.load_glyph(gid, flags)
            face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)
            bm = face.glyph.bitmap
            if bm.width and bm.rows:
                a = np.array(bm.buffer, np.uint8).reshape(bm.rows, bm.pitch)[:, :bm.width].astype(np.float32) / 255.0
                bits.append((int(np.floor(x)) + face.glyph.bitmap_left, -face.glyph.bitmap_top, a))
        face.set_transform(freetype.Matrix(0x10000, 0, 0, 0x10000), freetype.Vector(0, 0))
        if not bits:
            return np.zeros((1, 1), np.float32), (0, 0)
        x0 = min(b[0] for b in bits) - pad
        y0 = min(b[1] for b in bits) - pad
        x1 = max(b[0] + b[2].shape[1] for b in bits) + pad
        y1 = max(b[1] + b[2].shape[0] for b in bits) + pad
        mask = np.zeros((y1 - y0, x1 - x0), np.float32)
        for bx, by, a in bits:
            sl = mask[by - y0:by - y0 + a.shape[0], bx - x0:bx - x0 + a.shape[1]]
            sl += a * (1.0 - sl)          # union ('over'), never add-and-clip (audit F2)
        return mask, (-x0, -y0)


class Registry:
    def __init__(self, root: str = REPO):
        self.root = root
        self._inst: dict = {}
        self.used: dict = {}   # repo-relative file -> sha256 (goes into the plan hash)

    def instance(self, family: dict, weight: float, size_px: float) -> Instance:
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer
        rel = family['file']
        path = os.path.join(self.root, rel)
        if not os.path.exists(path):
            raise FontError(f'font file not found: {rel} (fonts are repo files, never system names)')
        sha = sha256_file(path)
        if family.get('sha256') and sha != family['sha256']:
            raise FontError(f'{rel}: sha256 mismatch (font changed under a pinned theme)')
        self.used[rel] = sha
        tt = TTFont(path)
        axes = {a.axisTag: a for a in tt['fvar'].axes} if 'fvar' in tt else {}
        loc = {}
        if 'wght' in axes:
            a = axes['wght']
            if not (a.minValue <= weight <= a.maxValue):
                raise FontError(f'{rel}: weight {weight} outside the font range {a.minValue:g}-{a.maxValue:g}')
            loc['wght'] = float(weight)
        elif family.get('weight') is not None and abs(float(family['weight']) - float(weight)) > 1:
            raise FontError(f'{rel}: static font is weight {family["weight"]}, role asks for {weight}')
        if 'opsz' in axes:
            a = axes['opsz']
            loc['opsz'] = max(a.minValue, min(a.maxValue, float(size_px)))
        for tag, a in axes.items():
            loc.setdefault(tag, a.defaultValue)
        key = (sha, tuple(sorted(loc.items())))
        if key in self._inst:
            return self._inst[key]
        os.makedirs(CACHE, exist_ok=True)
        cpath = os.path.join(CACHE, hashlib.sha256(repr(key).encode()).hexdigest()[:20] + '.ttf')
        if not os.path.exists(cpath):
            tmp = cpath + f'.{os.getpid()}.tmp'
            if axes:
                inst = instancer.instantiateVariableFont(tt, loc)
                inst.save(tmp)
            else:
                with open(path, 'rb') as s, open(tmp, 'wb') as d:
                    d.write(s.read())
            os.replace(tmp, cpath)   # atomic
        ins = Instance(cpath, sha, f'{rel}@{loc}')
        self._inst[key] = ins
        return ins
