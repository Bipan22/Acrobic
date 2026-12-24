"""Switchboard: every capability is a named feature that a job turns on or off in jobs/<slug>/job.json,
without touching engine code. A style pack (engine/styles/<name>.json) supplies defaults (fonts, palette,
finish, sound); the job's own settings win. Unknown keys fail loudly; a feature that is not built yet
fails loudly when switched on, so nothing silently does less than asked."""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# status: ready = implemented and tested; planned = designed, not built yet (enabling it stops the run)
FEATURES = {
    # picture
    'motion_blur': ('ready', True, 'adaptive sub-frame motion blur on moving layers and camera moves'),
    'depth_of_field': ('ready', True, 'per-layer focus blur from camera focus/aperture'),
    'lighting': ('ready', True, 'motivated lamps light objects and lettering'),
    'shadows': ('ready', True, 'soft shadows cast away from the lamp'),
    'glow': ('ready', True, 'lamp flares and light-flash transitions'),
    'grain': ('ready', True, 'film grain'),
    'vignette': ('ready', True, 'edge falloff'),
    'halftone': ('ready', False, 'print dot screen texture'),
    'letter_reveals': ('ready', True, 'per-letter fade/rise/blur reveals (off = whole words appear)'),
    'embossed_lettering': ('ready', True, 'lettering lit and pressed into surfaces'),
    'paper_labels': ('ready', True, 'torn paper name labels'),
    'safe_zone_check': ('ready', True, 'text must stay clear of the Shorts/Reels UI (fails the run if not)'),
    'pacing_check': ('ready', True, 'flags stretches longer than 3 s with no visible change'),
    # sound
    'sfx': ('ready', True, 'real recorded sound effects from the cached library (never the same file twice)'),
    'procedural_sfx': ('planned', False, 'synthesised effects (retired: owner wants real recordings)'),
    'loudness_target': ('ready', True, 'two-pass loudness to -14 LUFS, true peak -1 dB (matches the refs)'),
    'auto_whoosh': ('ready', True, 'whooshes placed on measured motion peaks'),
    'ticks': ('ready', True, 'a key sound per revealed letter (typewriter/click recordings)'),
    'room_tone': ('ready', True, 'quiet room ambience recording under everything'),
    'music': ('planned', False, 'music bed (off by default per owner rule)'),
    'voiceover': ('ready', True, 'Kokoro narration from script.txt with word timings and a pronunciation check'),
    'captions': ('planned', False, 'word-timed captions burned or as SRT'),
    # sources / lanes
    'ai_plates': ('ready', True, 'generated photoreal plates and props supplied as job assets'),
    'public_domain_art': ('ready', True, 'museum/public-domain images as assets'),
    'stock_footage': ('ready', False, 'real clips (free licence, credited in assets.json) placed full-frame for the exact seconds the cut needs'),
    'flow_clips': ('planned', False, 'owner-generated Flow clips trimmed to exact seconds'),
    'cutouts': ('ready', True, 'background removal for people/objects (BiRefNet), set per asset in assets.json'),
    'upscale': ('ready', True, 'per-asset upscaling (Real-ESRGAN for objects, Lanczos for textures)'),
    'licence_gate': ('ready', True, 'every asset must say where it came from and its licence'),
    'change_only_render': ('ready', True, 'reuse already-rendered blocks whose content did not change'),
    'depth_parallax': ('planned', False, 'depth-map 2.5D parallax from one still'),
    'colour_isolation': ('planned', False, 'black-and-white world with one subject in colour'),
    'threejs_lane': ('planned', False, 'real 3D only for shots that need it'),
}

SAFE_ZONE = {'x0': 60, 'x1': 950, 'y0': 150, 'y1': 1540}  # 1080x1920: right buttons, bottom caption/title area
DEFAULT_RENDER = {'width': 1080, 'height': 1920, 'fps': 30, 'crf': 19, 'chunk_frames': 6, 'max_workers': 20}


def load_json(p):
    with open(p) as f:
        return json.load(f)


def load(job_dir):
    """Returns cfg with keys: features (name->bool), style (dict), render (dict), meta."""
    path = os.path.join(job_dir, 'job.json')
    job = load_json(path) if os.path.exists(path) else {}
    bad = set(job) - {'style', 'features', 'render', 'title', 'notes', 'overrides', 'voice', 'look'}
    if bad: raise SystemExit(f'job.json: unknown keys {sorted(bad)}')
    style = {}
    if job.get('style'):
        sp = os.path.join(ROOT, 'engine', 'styles', job['style'] + '.json')
        if not os.path.exists(sp): raise SystemExit(f'style pack not found: {job["style"]}')
        style = load_json(sp)
    style.update(job.get('overrides', {}))
    feats = {k: v[1] for k, v in FEATURES.items()}
    feats.update(style.get('features', {}))
    for k, v in job.get('features', {}).items():
        if k not in FEATURES: raise SystemExit(f'job.json: unknown feature {k!r}; known: {sorted(FEATURES)}')
        feats[k] = bool(v)
    off = [k for k, v in feats.items() if v and FEATURES[k][0] != 'ready']
    if off: raise SystemExit(f'features switched on but not built yet: {off}')
    render = dict(DEFAULT_RENDER); render.update(job.get('render', {}))
    return {'features': feats, 'style': style, 'render': render, 'title': job.get('title', ''), 'path': job_dir,
            'voice': job.get('voice', {})}


def table():
    return '\n'.join(f'{k:20s} {s:8s} default={"on " if d else "off"}  {txt}' for k, (s, d, txt) in FEATURES.items())
