import json, sys, os
sys.path.insert(0, ".."); from fontlib import load_font
from PIL import Image, ImageDraw
looks = json.load(open(sys.argv[1])); W, H = 540, 960
sheet = Image.new("RGB", (W * len(looks) + 20 * (len(looks) - 1), H), (128, 128, 128))
def fit(fid, role, text, maxw, start):
    s = start
    while s > 20:
        f = load_font(fid, role, s)
        if f.getbbox(text)[2] <= maxw: return f
        s -= 4
    return load_font(fid, role, 20)
for i, L in enumerate(looks):
    c = L["palette"]["colors"]; img = Image.new("RGB", (W, H), c["field"]); d = ImageDraw.Draw(img)
    disp, txt = L["fonts"]["display"], L["fonts"]["text"]
    d.rectangle([40, 120, 500, 128], fill=c["accent"])
    for j, line in enumerate(["HOW 9 LEVELS", "OF PEOPLE", "DON'T FALL"] if "upper" == L["caption"]["case"] else ["How 9 levels", "of people", "don't fall"]):
        f = fit(disp, "display", line, 460, 110); d.text((40, 160 + j * 118), line, font=f, fill=c["accent"] if j == 1 else c["ink"])
    ft = load_font(txt, "text", 30)
    d.rounded_rectangle([40, 540, 500, 690], 18, fill=c["shade"])
    d.text((64, 562), "Base: 1 person carries", font=ft, fill=c["ink"]); d.text((64, 606), "≈ 3.2× body weight", font=ft, fill=c["accent2"])
    d.text((64, 650), L["fonts"]["display_family"] + " / " + L["fonts"]["text_family"], font=load_font(txt, "text", 18), fill=c["ink"])
    for k, key in enumerate(["field", "ink", "accent", "accent2", "shade"]):
        d.rectangle([40 + k * 92, 720, 120 + k * 92, 780], fill=c[key], outline=c["ink"])
    small = load_font(txt, "text", 19)
    d.text((40, 800), "World: " + L["primary_world"], font=small, fill=c["ink"])
    d.text((40, 828), "+ " + ", ".join(L["worlds"][1:])[:52], font=small, fill=c["ink"])
    d.text((40, 856), "Sig: " + L["signature_transition"], font=small, fill=c["ink"])
    d.text((40, 884), L["palette"]["id"], font=small, fill=c["accent"])
    sheet.paste(img, (i * (W + 20), 0))
sheet.save(sys.argv[2]); print(sheet.size)
