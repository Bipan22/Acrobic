"""Sound: voice on top, sound effects only on on-screen actions, quiet world ambience, NO music.

lolly's rules: every SFX belongs to an action (the plan names the element and the action); never the same
recording twice in one video; few, soft, low, natural sounds 15-18 dB under the voice (no high-pitched
ticks for older viewers); master -14 LUFS integrated, -1 dBTP true peak, MEASURED on the final AAC file
(audit A4: +0.8 dBFS peaks used to pass silently). The audio is cut to exactly frames/fps seconds (audit T4).

The recordings come from the Sonniss #GameAudioGDC one-shot library that tools/sfxlib builds into the Actions
cache (never committed: its licence forbids re-sharing the files). A plan that needs sound and finds no
library fails loudly.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from .encode import FF, loudness

SR = 48000


def _load(path):
    import soundfile as sf
    a, sr = sf.read(path, dtype='float32', always_2d=True)
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(SR, sr)
        a = resample_poly(a, SR // g, sr // g, axis=0).astype(np.float32)
    if a.shape[1] == 1:
        a = np.repeat(a, 2, 1)
    return a[:, :2]


def _rms_db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9))


class Library:
    def __init__(self, path):
        idx = os.path.join(path, 'index.json')
        if not os.path.exists(idx):
            raise SystemExit(f'sound library missing at {path} (restore the sfxlib-v1 cache or run the Sound library workflow). '
                             'This plan has sound effects/ambience, so it cannot be mixed without it.')
        self.path = path
        self.items = json.load(open(idx))['items']
        self.by: dict = {}
        for it in self.items:
            self.by.setdefault(it['cat'], []).append(it)

    def pick(self, cat, used, seed, want_dur=0.5, low=True):
        pool = [x for x in self.by.get(cat, []) if x['id'] not in used]
        if not pool:
            raise SystemExit(f'no unused recording left in category {cat!r} (never the same sound twice in one video)')
        rng = np.random.default_rng(seed)
        d = np.array([abs(np.log((x['dur'] + 0.05) / (want_dur + 0.05))) for x in pool])
        hi = np.array([max(0.0, (x.get('centroid', 2000) - 2500) / 2500) for x in pool]) if low else 0
        score = d + 1.5 * hi + rng.random(len(pool)) * 0.4      # prefer low, soft recordings; seeded variety
        return pool[int(np.argmin(score))]


def mix(tl: dict, vo_path: str, lib_dir: str | None, out_wav: str) -> dict:
    import soundfile as sf
    fps = tl['fps']
    n = tl['frames'] * SR // fps                                # exactly frames/fps seconds
    vo = np.zeros((n, 2), np.float32)
    v = _load(vo_path)
    m = min(n, len(v))
    vo[:m] = v[:m]
    speech = vo[:, 0]
    act = np.abs(speech) > 0.01
    v_db = _rms_db(speech[act]) if act.any() else -20.0
    cues = [(c, s['id']) for s in tl['shots'] for c in s['sfx']]
    amb = tl.get('ambience')
    log = {'voice_rms_db': round(v_db, 1), 'cues': [], 'ambience': None}
    fx = np.zeros((n, 2), np.float32)
    bed = np.zeros((n, 2), np.float32)
    if cues or amb:
        lib = Library(lib_dir or '')
        used = set()
        for i, (c, sid) in enumerate(sorted(cues, key=lambda x: x[0]['frame'])):
            it = lib.pick(c['cat'], used, [tl['seed'], i], 0.6)
            used.add(it['id'])
            a = _load(os.path.join(lib.path, it['file']))
            rng = np.random.default_rng([tl['seed'], i, 99])
            semis = float(rng.uniform(-1.0, 0.3))                  # tiny variation, never pitched up much
            if abs(semis) > 0.05:
                r = 2 ** (semis / 12)
                idx = np.linspace(0, len(a) - 1, int(len(a) / r))
                a = np.stack([np.interp(idx, np.arange(len(a)), a[:, ch]) for ch in range(2)], 1).astype(np.float32)
            target = v_db - 16.0 + 4.0 * (c['strength'] - 0.5)    # 15-18 dB under the voice
            a = a * 10 ** ((target - _rms_db(a)) / 20)
            i0 = int(c['frame'] * SR / fps)
            e = min(n, i0 + len(a))
            if e > i0:
                fx[i0:e] += a[:e - i0]
            log['cues'].append({'frame': c['frame'], 'shot': sid, 'action': c['action'], 'element': c['element'],
                                'cat': c['cat'], 'id': it['id'], 'level_db_under_voice': round(v_db - target, 1)})
        if amb:
            it = lib.pick(amb['cat'], used, [tl['seed'], 7777], 4.0)
            used.add(it['id'])
            a = _load(os.path.join(lib.path, it['file']))
            fade = int(0.5 * SR)
            pos = 0
            while pos < n:
                seg = a[:min(len(a), n - pos)].copy()
                if pos and len(seg) > fade:
                    seg[:fade] *= np.linspace(0, 1, fade)[:, None]
                bed[pos:pos + len(seg)] += seg
                pos += max(len(seg) - fade, 1)
            bed *= 10 ** (((v_db - amb['under_voice_db']) - _rms_db(bed)) / 20)
            log['ambience'] = {'cat': amb['cat'], 'id': it['id'], 'level_db_under_voice': amb['under_voice_db']}
    # duck effects (-7 dB) and the bed (-4 dB) under the voice: 60 ms attack, 300 ms release
    from scipy.signal import lfilter
    win = int(0.02 * SR)
    env = np.sqrt(np.convolve(speech ** 2, np.ones(win) / win, 'same'))
    on = (env > 0.01).astype(np.float32)
    aa, rr = np.exp(-1 / (0.06 * SR)), np.exp(-1 / (0.3 * SR))
    sm = np.maximum(lfilter([1 - aa], [1, -aa], on), lfilter([1 - rr], [1, -rr], on))
    out = vo + fx * (10 ** (-7 * sm / 20))[:, None] + bed * (10 ** (-4 * sm / 20))[:, None]
    sf.write(out_wav, out.astype(np.float32), SR, subtype='FLOAT')
    log['samples'] = int(n)
    return log


def master(mix_wav: str, out_m4a: str, target_i=-14.0, ceiling_tp=-1.0, tries=4) -> dict:
    """Two-pass loudnorm (linear) to -14 LUFS with a -1.5 dBTP aim, AAC encode, then MEASURE the AAC file.
    If its true peak is above -1 dBTP, lower the gain by the excess and encode again (max `tries`)."""
    m = loudness(mix_wav, '0:a:0')
    gain_db = target_i - m['I']
    hist = []
    for k in range(tries):
        af = f'volume={gain_db:.3f}dB,alimiter=limit={10 ** ((ceiling_tp - 0.8) / 20):.4f}:level=disabled:attack=1:release=50'
        subprocess.run([FF, '-v', 'error', '-y', '-i', mix_wav, '-af', af, '-ar', str(SR), '-c:a', 'aac', '-b:a', '256k', out_m4a],
                       check=True, timeout=600)
        r = loudness(out_m4a, '0:a:0')
        hist.append({'gain_db': round(gain_db, 2), **{k2: round(v2, 2) for k2, v2 in r.items()}})
        if r['TP'] <= ceiling_tp and abs(r['I'] - target_i) <= 1.0:
            break
        if r['TP'] > ceiling_tp:
            gain_db -= (r['TP'] - ceiling_tp) + 0.2
        else:
            gain_db += (target_i - r['I'])
    final = hist[-1]
    return {'input': m, 'passes': hist, 'final': final,
            'ok': final['TP'] <= ceiling_tp and abs(final['I'] - target_i) <= 1.0}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--timeline', required=True)
    ap.add_argument('--vo', required=True)
    ap.add_argument('--lib', default='sfxlib')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    tl = json.load(open(a.timeline))
    wav = a.out.rsplit('.', 1)[0] + '_mix.wav'
    log = mix(tl, a.vo, a.lib, wav)
    mst = master(wav, a.out)
    log['master'] = mst
    json.dump(log, open(a.out.rsplit('.', 1)[0] + '_sound.json', 'w'), indent=1)
    print(json.dumps(mst['final']))
    if not mst['ok']:
        print(('::error title=loudness::' if os.environ.get('GITHUB_ACTIONS') else '') + f'loudness gate failed: {mst["final"]}')
        sys.exit(1)


if __name__ == '__main__':
    main()
