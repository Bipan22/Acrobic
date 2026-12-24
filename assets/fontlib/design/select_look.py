#!/usr/bin/env python3
"""Pick a fresh look for one video and record it in the variety log.

  python3 select_look.py --topic "the physics of a human pyramid" --mood curious,playful \
      --slug human-pyramid --log variety_log.json [--seed 7] [--dry-run] [--out look.json]

Hard rules (vs the variety log): display font != previous video's; palette != previous;
primary world != previous; signature transition != previous; no font family (display or text)
used in the last 5 videos; banned fonts/colours never chosen. Soft rules: avoid things used in the
last 3 videos, keep the overall look fingerprint < 0.34 Jaccard-similar to each of the last 5."""
import argparse, colorsys, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from design_data import WORLDS, DEVICES, PALETTES, BANNED

FONTS = json.load(open(os.path.join(HERE, "..", "fonts.json")))
FAM = {f["id"]: f for f in FONTS["families"]}
PAIRS = FONTS["pairings_all"]
TOPIC_WORDS = {
 "physics": "physics force gravity weight load balance mass friction pressure energy torque centre center equilibrium",
 "body": "body human muscle bone spine skeleton blood brain heart skin",
 "sport": "sport acrobat acrobatic pyramid gymnast athlete cheer football race game",
 "engineering": "bridge machine engine build structure tower engineering how works",
 "how it works": "how works inside why",
 "history": "history ancient war empire century medieval old castell tradition",
 "culture": "festival tradition castell culture people ritual dance",
 "geography": "map country border river mountain city island",
 "space": "space planet star galaxy moon sun orbit universe",
 "scale": "biggest smallest scale size million billion tall",
 "money": "money price cost dollar economy rich",
 "animals": "animal ant bird fish insect shark",
 "food": "food eat cook taste",
 "nature": "nature tree ocean weather volcano forest",
 "tech": "tech computer ai robot phone chip",
}
CAPTION = dict(position=["lower-third", "upper-third", "centre-word", "beside-subject"],
               case=["sentence", "upper", "lower"], box=["none", "solid-shade", "accent-underline", "outline"],
               reveal=["word-pop", "line-slide", "type-on", "highlight-sweep"])

MOOD_SYN = {"nostalgic": "archival vintage historical retro", "documentary": "calm journalistic news archival",
 "epic": "cinematic dramatic awe", "playful": "quirky fun friendly", "precise": "technical scientific engineering tech",
 "analytical": "data news", "punchy": "loud poster sport", "curious": "science scientific storybook",
 "energetic": "sport loud dynamic", "calm": "quiet gentle", "luxury": "elegant refined fashion"}
def expand(moods):
    out = set(moods)
    for m in moods: out |= set(MOOD_SYN.get(m, "").split())
    return out

def tags_for(topic):
    t = topic.lower(); out = {k for k, ws in TOPIC_WORDS.items() if any(w in t for w in ws.split())}
    return out or {"any"}

def hue(hexc):
    h = hexc.lstrip("#"); r, g, b = (int(h[i:i+2], 16) / 255 for i in (0, 2, 4)); return colorsys.rgb_to_hsv(r, g, b)[0] * 360

def hue_dist(a, b):
    d = abs(hue(a) - hue(b)) % 360; return min(d, 360 - d)

def fingerprint(look):
    return {"w:" + w for w in look["worlds"]} | {"P:" + look["primary_world"], "D:" + look["fonts"]["display"],
            "T:" + look["fonts"]["text"], "C:" + look["palette"]["id"], "S:" + look["signature_transition"]} | {"d:" + d for d in look["devices"]}

def jacc(a, b): return len(a & b) / max(1, len(a | b))

def pick(topic, moods, log, rng):
    topics = tags_for(topic); mx = expand(moods); last = log[-1] if log else None; recent3 = log[-3:]; recent5 = log[-5:]
    # 1. worlds
    def wscore(w):
        s = 2 * min(3, len(topics & set(w["topics"]))) + 3 * len(set(moods) & set(w["moods"])) + 1.5 * len((mx - set(moods)) & set(w["moods"]))
        s += (1 if "any" in w["topics"] else 0)
        s -= 3 * sum(1 for e in recent5 if e["primary_world"] == w["id"]); s -= 1.5 * sum(1 for e in recent3 if w["id"] in e["worlds"])
        return s + rng.uniform(0, 2.5)
    scored = sorted(WORLDS, key=wscore, reverse=True)
    prim = next(w for w in scored if not last or w["id"] != last["primary_world"])
    n = rng.randint(3, 6); chosen = [prim]
    for w in scored:
        if len(chosen) >= n: break
        if w in chosen: continue
        builds = [c["build"] for c in chosen]
        if builds.count(w["build"]) >= 2: continue          # spread build methods
        if wscore(w) < 1.5 and len(chosen) >= 3: continue
        chosen.append(w)
    wids = [w["id"] for w in chosen]
    # 2. fonts
    used5 = {f for e in recent5 for f in (e["fonts"]["display"], e["fonts"]["text"])}
    wcats = set(c for w in chosen for c in w["fonts"])
    def pscore(p):
        d, t = FAM[p["display"]], FAM[p["text"]]
        s = (3 if d["category"] in prim["fonts"] else 0) + (1 if t["category"] in wcats else 0)
        s += 1.2 * len(mx & set(" ".join(d["tags"] + t["tags"] + [p["mood"]]).split()))
        if last and FAM[last["fonts"]["display"]]["category"] == d["category"]: s -= 1.5
        return s + rng.uniform(0, 2)
    cands = [p for p in PAIRS if p["display"] not in used5 and p["text"] not in used5
             and (not last or p["display"] != last["fonts"]["display"])
             and FAM[p["display"]]["family"] not in BANNED["fonts"] and FAM[p["text"]]["family"] not in BANNED["fonts"]]
    pair = max(cands, key=pscore)
    # 3. palette
    def cscore(p):
        s = 2 * len(mx & set(p["mood"])) - 2.5 * sum(1 for e in log[-6:] if e["palette"]["id"] == p["id"])
        if last: s += min(hue_dist(p["colors"]["accent"], last["palette"]["colors"]["accent"]), 90) / 30
        return s + rng.uniform(0, 1.5)
    pals = [p for p in PALETTES if not last or p["id"] != last["palette"]["id"]]
    pal = max(pals, key=cscore)
    # 4. devices
    fits = lambda d: "any" in d["worlds"] or set(d["worlds"]) & set(wids)
    trans = [d for d in DEVICES if d["kind"] == "transition" and fits(d)]
    def tscore(d):
        return (2 if prim["id"] in d["worlds"] else 0) - 3 * sum(1 for e in recent5 if e["signature_transition"] == d["id"]) + rng.uniform(0, 2)
    sig = max([d for d in trans if not last or d["id"] != last["signature_transition"]], key=tscore)
    support_t = [d["id"] for d in sorted(trans, key=tscore, reverse=True) if d["id"] != sig["id"]][:rng.randint(1, 2)]
    prev_dev = set(last["devices"]) if last else set()
    inshot = [d for d in DEVICES if d["kind"] != "transition" and fits(d)]
    rng.shuffle(inshot)
    inshot.sort(key=lambda d: (d["id"] in prev_dev, "any" in d["worlds"]))
    devs = []; overlap = 0
    for d in inshot:
        if len(devs) >= rng.randint(4, 6): break
        if d["id"] in prev_dev:
            if overlap >= 2: continue
            overlap += 1
        devs.append(d["id"])
    cap = {k: rng.choice([v for v in vs if not last or last.get("caption", {}).get(k) != v]) for k, vs in CAPTION.items()}
    return dict(topic=topic, topic_tags=sorted(topics), moods=moods, primary_world=prim["id"], worlds=wids,
                fonts=dict(display=pair["display"], text=pair["text"], display_family=FAM[pair["display"]]["family"],
                           text_family=FAM[pair["text"]]["family"], pairing_mood=pair["mood"]),
                palette=dict(id=pal["id"], colors=pal["colors"]), signature_transition=sig["id"], support_transitions=support_t,
                devices=devs, caption=cap)

def select(topic, moods, log, seed=None, tries=60):
    rng = random.Random(seed)
    best = None
    for _ in range(tries):
        look = pick(topic, moods, log, rng)
        sim = max([jacc(fingerprint(look), fingerprint(e)) for e in log[-5:]] or [0])
        if best is None or sim < best[0]: best = (sim, look)
        if sim < 0.34: break
    best[1]["max_similarity_last5"] = round(best[0], 3)
    return best[1]

def engine_style(look):
    """Shape compatible with engine/styles/*.json (font ids refer to fontlib ids; engine must load via fontlib.load_font)."""
    c = look["palette"]["colors"]
    return {"name": f"auto-{look['primary_world']}-{look['palette']['id']}",
            "palette": {"ink": c["ink"], "accent": c["accent"], "hot": c["accent2"], "field": c["field"], "shade": c["shade"]},
            "fonts": {"hook": look["fonts"]["display"], "title": look["fonts"]["display"], "label": look["fonts"]["text"]},
            "finish": {"grain": 0.0, "vignette": 0.0, "halftone": 0.0}, "features": {"lighting": False, "glow": False}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True); ap.add_argument("--mood", default="curious")
    ap.add_argument("--slug", default="video"); ap.add_argument("--log", default=os.path.join(HERE, "variety_log.json"))
    ap.add_argument("--seed", type=int); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    log = json.load(open(a.log)) if os.path.exists(a.log) else []
    look = select(a.topic, [m.strip() for m in a.mood.split(",") if m.strip()], log, a.seed)
    look["slug"] = a.slug; look["engine_style"] = engine_style(look)
    if not a.dry_run:
        log.append(look); json.dump(log, open(a.log, "w"), indent=1)
    s = json.dumps(look, indent=1)
    if a.out: open(a.out, "w").write(s)
    print(s)
