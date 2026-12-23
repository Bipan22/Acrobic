"""Sound design from real recordings.

The library (built by tools/sfxlib on GitHub from the free Sonniss #GameAudioGDC bundles, never committed
to the repo because their licence forbids sharing the raw files) holds thousands of one-shot slices in
categories. Each cue in the film asks for a category; the picker takes a different recording every time:
never the same file twice in one video, never one used by the last 3 videos, chosen to fit the cue's length
and strength, then varied slightly (pitch, level) so repeats of a category never sound cloned.

Mix: narration on top, effects ducked under the voice, a quiet ambience bed so the track never drops
to digital silence, two-pass loudness to -14 LUFS, true peak -1 dB."""
import hashlib, json, os, subprocess
import numpy as np

SR = 48000
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HISTORY = os.path.join(ROOT, 'engine', 'sfx_history.json')
# cue kind -> library categories to try, in order
KIND = {'whoosh': ['whoosh'], 'whoosh_soft': ['whoosh_soft', 'whoosh'], 'impact': ['impact_heavy', 'impact_light'],
        'impact_light': ['impact_light', 'wood_knock'], 'tick': ['typewriter', 'click'], 'type': ['typewriter', 'click'],
        'click': ['click', 'ui'], 'riser': ['riser'], 'paper': ['paper', 'page'], 'page': ['page', 'paper'],
        'sub': ['sub_hit', 'impact_heavy'], 'shutter': ['camera', 'click'], 'glass': ['glass'], 'cloth': ['cloth'],
        'wood': ['wood_knock', 'impact_light'], 'metal': ['metal_hit'], 'fire': ['fire'], 'pen': ['pen'],
        'stamp': ['impact_light', 'wood_knock'], 'flash': ['whoosh_soft', 'riser']}


def _load(path, stereo=True):
    import soundfile as sf
    a, sr = sf.read(path, dtype='float32', always_2d=True)
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(SR, sr); a = resample_poly(a, SR // g, sr // g, axis=0).astype(np.float32)
    if a.shape[1] == 1 and stereo: a = np.repeat(a, 2, 1)
    return a[:, :2]


class Library:
    def __init__(self, path):
        self.path = path
        idx = os.path.join(path, 'index.json')
        if not os.path.exists(idx):
            raise SystemExit(f'sound library missing at {path}: run the sfx-library workflow (sfx is switched on)')
        self.items = json.load(open(idx))['items']
        self.by = {}
        for it in self.items: self.by.setdefault(it['cat'], []).append(it)


def _seed(*p):
    return int(hashlib.blake2b(json.dumps(p).encode(), digest_size=6).hexdigest(), 16)


def pick(lib, kind, dur, strength, used, banned, seed):
    rng = np.random.default_rng(seed)
    for cat in KIND.get(kind, [kind]):
        pool = [x for x in lib.by.get(cat, []) if x['id'] not in used and x['id'] not in banned]
        if not pool:
            pool = [x for x in lib.by.get(cat, []) if x['id'] not in used]  # history ban relaxed before reuse
        if not pool: continue
        # fit: length close to what the motion needs; louder slices for stronger cues
        d = np.array([abs(np.log((x['dur'] + .05) / (dur + .05))) for x in pool])
        s = np.array([abs((x['rms_db'] + 30) / 20 - strength) for x in pool])
        score = d + 0.5 * s + rng.random(len(pool)) * 0.6  # random term = variety among good fits
        return pool[int(np.argmin(score))], cat
    raise SystemExit(f'no sound left for cue kind {kind!r}: library too small for this video')


def _pitch(a, semis):
    if abs(semis) < 0.05: return a
    r = 2 ** (semis / 12); n = int(len(a) / r)
    x = np.linspace(0, len(a) - 1, n)
    return np.stack([np.interp(x, np.arange(len(a)), a[:, c]) for c in range(a.shape[1])], 1).astype(np.float32)


def render(film, lib_dir, vo_path, out_wav, job_slug, use_history=True):
    import soundfile as sf
    lib = Library(lib_dir)
    hist = json.load(open(HISTORY)) if (use_history and os.path.exists(HISTORY)) else {'jobs': []}
    banned = {i for j in hist['jobs'][-3:] if j['job'] != job_slug for i in j['ids']}
    dur = film.duration + 0.5
    n = int(dur * SR)
    fx = np.zeros((n, 2), np.float32); bed = np.zeros((n, 2), np.float32)
    used, log = set(), []
    cues = sorted(film.cues, key=lambda c: c[0])
    for ci, (t, kind, p) in enumerate(cues):
        strength = float(p.get('strength', 0.7)); want = float(p.get('dur', 0.5))
        it, cat = pick(lib, kind, want, strength, used, banned, _seed(job_slug, ci, kind, round(t, 2)))
        used.add(it['id'])
        a = _load(os.path.join(lib_dir, it['file']))
        rng = np.random.default_rng(_seed(it['id'], ci))
        n0 = len(a); a = _pitch(a, float(rng.uniform(-1.2, 1.2))); stretch = len(a) / max(n0, 1)
        whooshy = kind.startswith('whoosh') or kind == 'flash'
        if not whooshy and kind != 'riser' and len(a) > int((want * 1.6 + 0.15) * SR):
            m = int((want * 1.6 + 0.15) * SR); f = int(0.06 * SR)
            a = a[:m].copy(); a[-f:] *= np.linspace(1, 0, f)[:, None]
        # whooshes: their loudest moment lands on the motion peak (cue time + lead); hits: onset on the cue
        lead = float(p.get('lead', 0.33 if whooshy else 0.0))
        start = t + lead - it.get('peak_t', 0.0) * stretch if whooshy else t
        if kind == 'riser':  # a riser ends exactly where the reveal lands; keep only its last stretch
            m = int((want + 0.4) * SR)
            if len(a) > m:
                a = a[-m:].copy(); f = int(0.25 * SR); a[:f] *= np.linspace(0, 1, f)[:, None]
            start = t + want - len(a) / SR
        gain = 10 ** (((-30 + 12 * strength) - it.get('rms_db', -20)) / 20)
        pan = float(np.clip(p.get('pan', 0.0), -1, 1)) * 0.5
        a = a * gain * np.array([1 - max(pan, 0), 1 + min(pan, 0)], np.float32)
        i0 = int(start * SR)
        if i0 < 0: a = a[-i0:]; i0 = 0
        e = min(n, i0 + len(a)); fx[i0:e] += a[:e - i0]
        log.append({'t': round(t, 2), 'kind': kind, 'cat': cat, 'id': it['id']})
    # ambience bed: a different room/air recording each video, looped with crossfades, very quiet
    if film.features.get('room_tone', True) and lib.by.get('room_amb'):
        it, _ = pick(lib, 'room_amb', dur, 0.3, used, banned, _seed(job_slug, 'bed'))
        used.add(it['id'])
        a = _load(os.path.join(lib_dir, it['file']))
        fade = int(0.5 * SR); out = np.zeros((n, 2), np.float32); pos = 0
        while pos < n:
            seg = a[:min(len(a), n - pos)].copy()
            if pos: seg[:fade] *= np.linspace(0, 1, min(fade, len(seg)))[:, None]
            out[pos:pos + len(seg)] += seg; pos += max(len(seg) - fade, 1)
        rms = float(np.sqrt(np.mean(out ** 2)) + 1e-9)
        bed = out * (10 ** (-44 / 20) / rms)
        log.append({'t': 0, 'kind': 'bed', 'cat': 'room_amb', 'id': it['id']})
    vo = np.zeros((n, 2), np.float32)
    if vo_path and os.path.exists(vo_path):
        v = _load(vo_path); m = min(n, len(v)); vo[:m] = v[:m]
    # duck effects (-7 dB) and bed (-4 dB) under the voice, with 60 ms attack / 300 ms release
    env = np.sqrt(np.convolve(vo[:, 0] ** 2, np.ones(int(0.02 * SR)) / int(0.02 * SR), 'same'))
    act = (env > 0.01).astype(np.float32)
    a_, r_ = np.exp(-1 / (0.06 * SR)), np.exp(-1 / (0.3 * SR))
    from scipy.signal import lfilter
    sm = np.maximum(lfilter([1 - a_], [1, -a_], act), lfilter([1 - r_], [1, -r_], act))
    duck_fx = 10 ** (-7 * sm / 20); duck_bed = 10 ** (-4 * sm / 20)
    mix = vo + fx * duck_fx[:, None] + bed * duck_bed[:, None]
    sf.write(out_wav, mix[:int(film.duration * SR)], SR, subtype='FLOAT')
    if use_history:
        hist['jobs'] = [j for j in hist['jobs'] if j['job'] != job_slug] + [{'job': job_slug, 'ids': sorted(used)}]
        hist['jobs'] = hist['jobs'][-12:]
        json.dump(hist, open(HISTORY, 'w'), indent=0)
    return log


def render_voice_only(film, vo_path, out_wav):
    import soundfile as sf
    n = int(film.duration * SR); out = np.zeros((n, 2), np.float32)
    v = _load(vo_path); m = min(n, len(v)); out[:m] = v[:m]
    sf.write(out_wav, out, SR, subtype='FLOAT')
    return []


def loudness(ff, wav, out_m4a, target=-14.0):
    m = subprocess.run([ff, '-hide_banner', '-i', wav, '-af', f'loudnorm=I={target}:TP=-1:LRA=11:print_format=json',
                        '-f', 'null', '-'], capture_output=True, text=True).stderr
    js = json.loads(m[m.rindex('{'):m.rindex('}') + 1])
    af = (f'loudnorm=I={target}:TP=-1:LRA=11:measured_I={js["input_i"]}:measured_TP={js["input_tp"]}:'
          f'measured_LRA={js["input_lra"]}:measured_thresh={js["input_thresh"]}:offset={js["target_offset"]}:linear=true')
    subprocess.run([ff, '-v', 'error', '-y', '-i', wav, '-af', af, '-ar', '48000', '-c:a', 'aac', '-b:a', '192k', out_m4a],
                   check=True)
    return js
