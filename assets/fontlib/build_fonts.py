import json, os, glob, sys
sys.path.insert(0, '.')
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from spec import FAM
from pairs_spec import DISPLAY, TEXT, STATIC, PAIRS
NEED = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:;!?'\"-()%&/+="
NICE = "’“”—–°×"
fams = []
for k, (name, cat, tags) in FAM.items():
    files = sorted(os.path.relpath(p) for p in glob.glob(f"{k}/*.ttf"))
    lic = [os.path.relpath(p) for p in glob.glob(f"{k}/*.txt")][0]
    upright = [f for f in files if "Italic" not in f]
    italic = [f for f in files if "Italic" in f]
    tt = TTFont(upright[0]); cmap = tt.getBestCmap()
    missing = [c for c in NEED if ord(c) not in cmap]
    nice_missing = [c for c in NICE if ord(c) not in cmap]
    axes = []
    if "fvar" in tt:
        axes = [dict(tag=a.axisTag, min=a.minValue, max=a.maxValue, default=a.defaultValue) for a in tt["fvar"].axes]
    roles = {}
    for role, table in (("display", DISPLAY), ("text", TEXT)):
        if axes:
            ax = dict(table.get(k, {"wght": 700 if role == "display" else 450}))
            ax = {t: v for t, v in ax.items() if t in [a["tag"] for a in axes]}
            roles[role] = {"file": upright[0], "axes": ax}
            if italic: roles[role]["italic_file"] = italic[0]
        else:
            st = STATIC[role].get(k)
            f = [x for x in upright if st and x.endswith(f"-{st}.ttf")] or [x for x in upright if x.endswith("-Regular.ttf")] or upright
            roles[role] = {"file": f[0]}
            it = [x for x in italic if st and x.endswith(f"-{st}Italic.ttf")] or [x for x in italic if x.endswith("-Italic.ttf")]
            if it: roles[role]["italic_file"] = it[0]
    weights = []
    for f in files:
        n = TTFont(f)["name"].getDebugName(2) or ""
        sub = TTFont(f)["name"].getDebugName(17) or n
        weights.append(sub)
    licence = "Apache-2.0" if lic.endswith("LICENSE.txt") else "OFL-1.1"
    fams.append(dict(id=k, family=name, category=cat, tags=tags, license=licence, license_file=lic, files=files,
        styles=weights, axes=axes, roles=roles, missing_basic_glyphs="".join(missing), missing_typographic_glyphs="".join(nice_missing),
        caps_only=bool(missing and all(c.islower() for c in missing)), pairings=[]))
json.dump({"version": 1, "families": fams}, open("fonts.json", "w"), indent=1)
# test pairings
from fontlib import load_font
import fontlib; fontlib._DB = None
by = {f["id"]: f for f in fams}
os.makedirs("specimens", exist_ok=True)
W, H = 1080, 300
cards = []; fails = []
for i, (d, t, mood) in enumerate(PAIRS):
    img = Image.new("RGB", (W, H), (245, 243, 238)); dr = ImageDraw.Draw(img)
    try:
        fd = load_font(d, "display", 92); ft = load_font(t, "text", 36)
        head = "HUMAN PYRAMID" if by[d]["caps_only"] else "Human Pyramid"
        dr.text((40, 30), head, font=fd, fill=(20, 20, 24))
        dr.text((40, 170), "Who carries 3.2× their weight? 64 kg, 9 m.", font=ft, fill=(60, 60, 70))
        dr.text((40, 250), f"{by[d]['family']} + {by[t]['family']}  ·  {mood}", font=ImageFont.load_default(), fill=(150, 60, 40))
        wd = dr.textbbox((40, 30), head, font=fd); wt = dr.textbbox((40, 170), "Who carries", font=ft)
        assert wd[2] - wd[0] > 200 and wt[2] - wt[0] > 60
        ok = True
    except Exception as e:
        ok = False; fails.append((d, t, repr(e)))
    if ok:
        entry = {"display": d, "text": t, "mood": mood, "tested": True}
        for x in (d, t):
            if len(by[x]["pairings"]) < 3 or x == d and not any(p["display"] == d for p in by[x]["pairings"]):
                by[x]["pairings"].append(entry)
    cards.append(img)
for s in range(0, len(cards), 12):
    sheet = Image.new("RGB", (W, H * len(cards[s:s+12])))
    for j, c in enumerate(cards[s:s+12]): sheet.paste(c, (0, j * H))
    sheet.save(f"specimens/pairings_{s//12+1:02d}.png")
json.dump({"version": 1, "license_note": "All families from github.com/google/fonts (ofl/ = SIL OFL 1.1, apache/ = Apache 2.0). Free for commercial video use; keep licence files with fonts.",
           "roles_note": "roles.display/roles.text give the file + variable-axis settings tested in the pairings; load with fontlib.load_font(id, role, size).",
           "banned_as_default": ["Anton", "Playfair Display", "Inter"],
           "pairings_all": [dict(display=d, text=t, mood=m) for d, t, m in PAIRS],
           "families": fams}, open("fonts.json", "w"), indent=1)
print("families", len(fams), "files", sum(len(f["files"]) for f in fams), "pairs", len(PAIRS), "fails", fails)
print("caps_only", [f["id"] for f in fams if f["caps_only"]])
print("missing basic", {f["id"]: f["missing_basic_glyphs"] for f in fams if f["missing_basic_glyphs"]})
print("lt2 pairings", [f["id"] for f in fams if len(f["pairings"]) < 2])
