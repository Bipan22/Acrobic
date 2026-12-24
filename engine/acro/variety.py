"""Variety guard: no video may look like a template of the ones before it (YouTube flags repetitive content).
Each job.json declares its "look": fonts, palette, worlds (first = primary), transitions (first = signature).
The plan step refuses a job that repeats, versus the log (assets/fontlib/design/variety_log.json):
  - the previous video's primary world, signature transition, palette or display font (fonts[0])
  - any font used in the last 5 videos
  - more than half of the previous video's worlds
The assemble step records the look once the video is made."""
import json, os

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
LOG = os.path.join(ROOT, 'assets', 'fontlib', 'design', 'variety_log.json')


def _log():
    if not os.path.exists(LOG): return []
    d = json.load(open(LOG))
    return d.get('videos', d) if isinstance(d, dict) else d


def check(slug, look):
    if not look: return ['job.json has no "look" (fonts, palette, worlds, transitions): every video must declare its look']
    errs = []
    prev = [v for v in _log() if v.get('slug') != slug]
    for k in ('fonts', 'worlds', 'transitions'):
        if not look.get(k): errs.append(f'look.{k} is empty')
    if not look.get('palette'): errs.append('look.palette is empty')
    if errs or not prev: return errs
    p = prev[-1]
    if look['worlds'][0] == (p.get('worlds') or [None])[0]: errs.append(f"primary world {look['worlds'][0]!r} = previous video's")
    if look['transitions'][0] == (p.get('transitions') or [None])[0]: errs.append(f"signature transition {look['transitions'][0]!r} = previous video's")
    if look['palette'] == p.get('palette'): errs.append(f"palette {look['palette']!r} = previous video's")
    if look['fonts'][0] == (p.get('fonts') or [None])[0]: errs.append(f"display font {look['fonts'][0]!r} = previous video's")
    recent = {f for v in prev[-5:] for f in v.get('fonts', [])}
    rep = sorted(set(look['fonts']) & recent)
    if rep: errs.append(f'fonts used in the last 5 videos: {rep}')
    pw = set(p.get('worlds', []))
    if pw and len(set(look['worlds']) & pw) > len(look['worlds']) / 2: errs.append('more than half the worlds repeat the previous video')
    return errs


def record(slug, look, when):
    vids = [v for v in _log() if v.get('slug') != slug]
    vids.append(dict(slug=slug, when=when, **look))
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    json.dump({'videos': vids}, open(LOG, 'w'), indent=1)
