"""Tiny loader for the free font library. Usage:
    from fontlib import load_font
    f = load_font("fraunces", "display", 120)   # PIL ImageFont, variation axes applied
"""
import json, os
from PIL import ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
_DB = None
def db():
    global _DB
    if _DB is None:
        _DB = {f["id"]: f for f in json.load(open(os.path.join(HERE, "fonts.json")))["families"]}
    return _DB
def load_font(fid, role="display", size=96, italic=False, axes=None):
    fam = db()[fid]
    r = fam["roles"][role]
    path = r.get("italic_file") if italic and r.get("italic_file") else r["file"]
    font = ImageFont.truetype(os.path.join(HERE, path), size)
    want = dict(r.get("axes", {})); want.update(axes or {})
    if fam["axes"]:
        vals = [want.get(a["tag"], a["default"]) for a in fam["axes"]]
        vals = [max(a["min"], min(a["max"], v)) for a, v in zip(fam["axes"], vals)]
        font.set_variation_by_axes(vals)
    return font
