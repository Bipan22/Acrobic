import json, sys
sys.path.insert(0, ".")
from design_data import WORLDS, DEVICES, PALETTES, BANNED
F = json.load(open("../fonts.json")); fams = F["families"]
from collections import Counter
cats = Counter(f["category"] for f in fams)
ex = json.load(open("human_pyramid_examples.json"))
ds = json.load(open("design_system.json"))
pc = {p["id"]: p for p in ds["palettes"]}
o = []
w = o.append
w("# Acrobic look system: every video gets its own look\n")
w("Free-only. Fonts: Google Fonts (OFL 1.1 / Apache 2.0). Plates: real licensed assets (logged in `assets.json`) or procedural numpy/OpenCV/PIL. "
  "Machine-readable data: `/workspace/work/fontlib/fonts.json`, `/workspace/work/fontlib/design/design_system.json`. "
  "Reference selector: `/workspace/work/fontlib/design/select_look.py` (writes `variety_log.json`).\n")
w("## 0. Why, and what this does NOT fix\n")
w("YouTube's monetization policy (section *Generic or Repetitive Content*, https://support.google.com/youtube/answer/1311392) rejects channels whose videos "
  "\"look like [they're] made with a template\" or \"feel interchangeable\", but explicitly allows the *same intro and outro* when \"the bulk of your content is different\". "
  "So a changing look is necessary but not sufficient: each video's script, structure, hook, and on-screen explanation must also differ in substance. "
  "Use this system together with varied story structures (what-if, how-it-works build, numbers-made-visible, map story, freeze-frame breakdown), not instead of them.\n")
w("Banned as defaults: fonts " + ", ".join(BANNED["fonts"]) + "; red #ff2a1f + white; dark spotlight arena; flat pictograms. " + BANNED["rule"] + "\n")
w("Pacing reference for explainer Shorts (ReelPantry frame-by-frame measurement of Zack D. Films, Low Poly Shorts, Infographics Show, Kurzgesagt; "
  "https://www.reelpantry.com/guides/how-to-make-animated-explainer-videos-like-zack-d-films): new shot every 2.5-3.5 s, first cut within ~2 s, 160-215 wpm narration. "
  "All device timings below are sized to fit inside a 2.5-3.5 s shot. Top faceless formats by single-video views (Hype Studio, https://hypestudio.ai/en/blog/most-watched-short-video-formats): "
  "what-if scenarios, how-it-works drawings, topics told in numbers, history on a moving map, sounds-fake-but-true; these map onto the worlds below.\n")
w("## 1. Font library\n")
w(f"{len(fams)} families, {sum(len(f['files']) for f in fams)} TTF files, each folder with its licence file, all opened and rendered with PIL. "
  f"{len(F['pairings_all'])} tested pairings (specimens in `/workspace/work/fontlib/specimens/pairings_01..08.png`). Load with `fontlib.load_font(id, 'display'|'text', size)`; "
  "variable axes (wght/wdth/opsz/SOFT/WONK) are applied from the role settings. Fit-to-width at render time: wide extended faces (Unbounded, Krona One, Syne, Michroma, Syncopate) run ~30-40% wider than condensed ones.\n")
w("| Category | n | Families |\n|---|---|---|")
for c in cats:
    w(f"| {c} | {cats[c]} | " + ", ".join(f["family"] for f in fams if f["category"] == c) + " |")
w("\nNo blackletter. Anton, Playfair Display and Inter are deliberately not in the library.\n")
w("## 2. Worlds (set families)\n")
w("A video uses 3-6 worlds: one primary (≥40% of screen time, sets the visual identity) plus supporting worlds for specific beats. Build kinds: proc = procedural; asset = licensed photo/footage (+ birefnet cutout / ESRGAN); depth = asset + depth-map parallax (Depth Anything V2 Small, Apache-2.0).\n")
for i, x in enumerate(WORLDS, 1):
    w(f"### 2.{i} {x['name']} (`{x['id']}`, {x['build']})")
    w(f"- **Looks like:** {x['look']}")
    w(f"- **Fits:** {', '.join(x['topics'])}. Moods: {', '.join(x['moods'])}. Font categories: {', '.join(x['fonts'])}.")
    w(f"- **How we build it free:** {x['how']}\n")
w("## 3. Animation and transition devices\n")
w("Timing at 30 fps. Transitions marked ★ can be a video's *signature transition* (the one used at the 2-3 biggest beat changes). Easing names map to standard Penner curves; add any missing ones to `engine/acro/anim.py`.\n")
w("| id | Device | Kind | Duration | Easing | Suits worlds |\n|---|---|---|---|---|---|")
for d in DEVICES:
    star = " ★" if d.get("signature") else ""
    note = f" ({d['note']})" if d.get("note") else ""
    w(f"| `{d['id']}` | {d['name']}{star}{note} | {d['kind']} | {d['dur']} | {d['ease']} | {', '.join(d['worlds'])} |")
w("\nGeneral timing rules: entrances 0.25-0.45 s easeOut, exits 0.15-0.25 s easeIn (exits faster than entrances); stagger 40-80 ms per line or 15-25 ms per tile; one moving hero element per beat, at most 2-3 layers moving at once; hold a finished state ≥0.6 s before the next change so it can be read.\n")
w("## 4. Palette recipes\n")
w("Palette = graphics and typography only. Plates keep natural light: no grade, no tint, no LUT. Roles: **field** (flat colour for type-only frames and panel fills, never a paper texture), **ink** (main type), **accent** (key word, key shape), **accent2** (secondary data/labels), **shade** (panels, strokes, shadows). Text over a plate always sits on a shade panel or gets a 2-4 px shade stroke. Contrast ratios are WCAG; where accent-on-field < 4.5, use accent for shapes/large display only.\n")
w("| id | field | ink | accent | accent2 | shade | mood | ink/field | accent/field |\n|---|---|---|---|---|---|---|---|---|")
for p in ds["palettes"]:
    c = p["colors"]
    w(f"| `{p['id']}` | {c['field']} | {c['ink']} | {c['accent']} | {c['accent2']} | {c['shade']} | {', '.join(p['mood'])} | {p['contrast']['ink_on_field']} | {p['contrast']['accent_on_field']} |")
w("\n## 5. Selection algorithm\n")
w("""Input: topic text, 1-3 mood words, the variety log (one entry per published video, newest last).

1. **Tag the topic** with keyword lists (physics, body, sport, engineering, history, geography, space, scale, money, animals, food, nature, tech, culture; else `any`). Expand moods with synonyms (nostalgic → archival/vintage, precise → technical/scientific, ...).
2. **Worlds.** Score every world: 2 × topic overlap (max 3) + 3 × mood overlap + 1.5 × synonym overlap, −3 for each of the last 5 videos that used it as primary, −1.5 for each of the last 3 that used it at all, + random jitter (0-2.5). Primary = best world that is **not the previous video's primary (hard)**. Add supporting worlds by score until a random target of 3-6 is reached, never more than 2 worlds of the same build kind (spread of procedural / real asset / depth).
3. **Fonts.** Candidates = tested pairings where **neither family appears in the last 5 videos (hard)** and the display face **differs from the previous video's (hard)**, banned families excluded. Score: +3 if the display category is one the primary world lists, +1 if the text category is in any chosen world, +1.2 per mood word matching font tags/pairing mood, −1.5 if the display category equals the previous video's, + jitter. Take the best.
4. **Palette.** Candidates ≠ previous palette (hard). Score: 2 × mood overlap, −2.5 per use in the last 6 videos, + up to 3 for accent hue distance from the previous video's accent (90° = full bonus), + jitter.
5. **Devices.** Transitions whose worlds intersect the chosen worlds. Signature transition ≠ previous (hard), −3 per use in the last 5, +2 if it belongs to the primary world. Add 1-2 supporting transitions. Then 4-6 in-shot devices from the chosen worlds, preferring ones the previous video did not use (at most 2 shared).
6. **Captions vary too:** position (lower-third / upper-third / centre-word / beside-subject), case, box style and reveal are each drawn ≠ the previous video's value. A fixed caption style is one of the strongest template tells.
7. **Fingerprint check.** Fingerprint = set of primary world, worlds, display, text, palette, signature, devices. Resample (up to 60 tries) until Jaccard similarity with each of the last 5 entries < 0.34; keep the least similar if none passes.
8. **Write the log entry** and emit an engine style (`engine_style` block: palette ink/accent/hot/field/shade, fonts hook/title/label as fontlib ids, finish all 0: no grain/vignette/glow defaults).

Usage: `python3 select_look.py --topic "..." --mood curious,playful --slug my-video --out jobs/my-video/look.json` (add `--dry-run` to preview without logging). The real log is `design/variety_log.json` (not created yet); `human_pyramid_examples.json` is a scratch log used for the examples below.

**Engine integration still to do** (not done here, nothing committed): copy `fontlib/` into `assets/fonts/lib/` (or fetch it in CI), teach `engine/acro/text.py` to resolve font ids through `fontlib.load_font`, add the palette roles field/shade, and implement the worlds/devices that `features` reports as not built yet.
""")
w("## 6. Example: five looks for a curiosity Short on the physics of a human pyramid\n")
w("Generated in sequence by `select_look.py` (seed 11, one mood pair each), so each obeys the variety rules against the ones before it. Preview: `/workspace/work/fontlib/design/human_pyramid_looks.png` (the '3.2×' number on the cards is placeholder text, not a checked fact).\n")
for i, e in enumerate(ex, 1):
    c = e["palette"]["colors"]
    w(f"**{i}. {' + '.join(e['moods'])}**: {e['fonts']['display_family']} / {e['fonts']['text_family']}; palette `{e['palette']['id']}` ({c['field']}, {c['ink']}, {c['accent']}, {c['accent2']}, {c['shade']}); "
      f"primary world {e['primary_world']} + {', '.join(e['worlds'][1:])}; signature {e['signature_transition']} (+ {', '.join(e['support_transitions'])}); devices {', '.join(e['devices'])}; captions {e['caption']['position']}, {e['caption']['case']}, {e['caption']['box']}, {e['caption']['reveal']}.\n")
open("../DESIGN_SYSTEM.md", "w").write("\n".join(o)); print(len("\n".join(o)))
