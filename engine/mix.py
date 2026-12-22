# Sound: VO (-15 LUFS) + music (-27 LUFS, ducked ~8 dB under the voice) + one SFX per graphic event (Lemo foley synth,
# MIT, vendored) kept >= 8 dB under the VO in every 0.5 s VO window. No beat-sync, no librosa.
# Writes AUDIO/{stem_vo,stem_music,stem_sfx}.wav (48 kHz stereo 24-bit), mix_raw.wav (float), mix_report.json, sfx_plan.json.
# master.sh then limits + two-pass loudnorms to -14 LUFS / -1 dBTP; audio_gate.py checks the result.
# usage: mix.py AUDIO_DIR
import json, os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gfx/vendor/lemo/core/audio'))
import cfg
import sfx as FX                                    # Lemo-Opuscar procedural foley (MIT)

SR = 48000


def lufs(x):
    x = np.asarray(x, np.float32)
    if x.ndim == 1: x = np.stack([x, x], 1)
    r = subprocess.run(['ffmpeg', '-hide_banner', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-af', 'ebur128', '-f', 'null', '-'],
                       input=x.tobytes(), capture_output=True)
    m = re.findall(r'I:\s+(-?[\d.]+|-inf) LUFS', r.stderr.decode())
    return float(m[-1]) if m and m[-1] != '-inf' else -70.0


def load(path, dur=None, start=0.0):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-i', path] + (['-t', str(dur)] if dur else []) + ['-ac', '2', '-ar', str(SR), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).copy()


def db(x): return 20 * np.log10(np.sqrt(np.mean(np.square(x)) + 1e-12))


def env_db(x, hop):
    m = x.mean(1) if x.ndim == 2 else x
    return np.array([db(m[i:i + hop]) for i in range(0, len(m) - hop + 1, hop)])


def smooth_gain(target_db, att, rel, hop_s):
    g = np.zeros_like(target_db); cur = 0.0
    for i, t in enumerate(target_db):
        k = att if t < cur else rel; a = np.exp(-hop_s / k); cur = a * cur + (1 - a) * t; g[i] = cur
    return g


# one sound per graphic event, designed per device (synthesised: free, no licence, deterministic)
def sounds(h):
    T = h['type']; out = []
    if T == 'slam': out = [('whoosh', max(0, h['hit'] - 0.3), FX.whoosh(0.32), 0.7), ('thump', h['hit'], FX.thump(1, 62), 1.0)]
    elif T in ('label', 'lowerthird'): out = [('whoosh', h['t0'], FX.whoosh(0.24), 0.5), ('click', h['hit'] + 0.08, FX.click(1.1), 0.45)]
    elif T == 'map': out = [('whoosh', h['t0'], FX.whoosh(0.3), 0.5)] + [('pop', t, FX.pop(), 0.55) for t in h['ticks']]
    elif T == 'trajectory': out = [('whoosh', h['hit'], FX.whoosh(max(0.3, h['ticks'][-1] - h['hit'])), 0.55), ('click', h['ticks'][-1], FX.click(0.9), 0.5)]
    elif T == 'timeline': out = [('whoosh', h['t0'], FX.whoosh(0.28), 0.45)] + [('click', t, FX.click(1.0 + 0.12 * i), 0.5) for i, t in enumerate(h['ticks'])]
    elif T == 'counter': out = [('tick', t, FX.click(1.4), 0.3) for t in h['ticks']] + [('ding', h['hit'], FX.ding(), 0.55)]
    elif T == 'stamp': out = [('thump', h['hit'], FX.thump(1, 75), 0.9), ('clack', h['hit'], FX.clack(0.8), 0.6)]
    elif T == 'headline': out = [('whoosh', h['t0'] + 0.02, FX.whoosh(0.3), 0.55), ('pop', h['hit'], FX.pop(), 0.45)]
    else: out = [('whoosh', h['t0'], FX.whoosh(0.25), 0.5)]
    return out


def main():
    J = cfg.load(); W_ = cfg.work_dir(); A = sys.argv[1].rstrip('/') + '/'; os.makedirs(A, exist_ok=True)
    N = int(round(cfg.total_frames(J) / J['fps'] * SR)); dur = N / SR; hop = SR // 20; hop_s = hop / SR
    # VO -> -15 LUFS
    vo = load(W_ + 'vo.wav')[:N]; vo = np.pad(vo, ((0, N - len(vo)), (0, 0)))
    vo *= 10 ** ((-15 - lufs(vo)) / 20)
    # music -> -27 LUFS (measured before ducking), ducked ~8 dB wherever the voice is
    M = J.get('music', {}); mpath = __import__('footage').source_path(J, M['src'])
    mu = load(mpath, dur + 0.5, float(M.get('in', 0)))[:N]; mu = np.pad(mu, ((0, N - len(mu)), (0, 0)))
    mu *= 10 ** ((-27 - lufs(mu)) / 20)
    ve = env_db(vo, hop); act = ve > -45
    from scipy.ndimage import binary_dilation
    act = binary_dilation(act, iterations=3)                         # hold 150 ms around words
    duck = float(M.get('duck_db', 8.0))
    g = smooth_gain(np.where(act, -duck, 0.0), 0.06, 0.30, hop_s)
    gs = np.interp(np.arange(N) / SR, np.arange(len(g)) * hop_s + hop_s / 2, g)
    mu_pre = mu.copy(); mu *= (10 ** (gs / 20))[:, None]
    fo = int(0.6 * SR); mu[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 2
    # SFX: one designed sound per graphic event, then pulled down wherever it would sit < 8 dB under the voice
    L = json.load(open(W_ + 'layout.json')); plan = []
    for h in L['hits']:
        for name, t, x, v in sounds(h):
            if t < 0 or t >= dur: continue
            plan.append(dict(event=h['id'], device=h['type'], sound=name, t=round(t, 3), x=x.astype(np.float32), gain=v * 0.25))
    for s in J.get('shots', []):                                     # optional natural sound (keep_audio)
        p = W_ + 'shots/%s.wav' % s['id']
        if s.get('keep_audio') and os.path.exists(p):
            f0 = next(a for x_, a, b in cfg.shot_frames(J) if x_ is s) / J['fps']
            plan.append(dict(event=s['id'], device='shot', sound='natural', t=f0, x=load(p).mean(1), gain=10 ** (s.get('audio_gain_db', -18) / 20)))
    vw = SR // 2
    vwin = [db(vo[i:i + vw]) for i in range(0, N - vw + 1, vw)]
    for it in range(8):
        sf = np.zeros((N, 2), np.float32)
        for p in plan: FX.add(sf, p['x'], p['t'], p['gain'])
        worst = []
        for k, i in enumerate(range(0, N - vw + 1, vw)):
            if vwin[k] < -45: continue
            m = vwin[k] - db(sf[i:i + vw])
            if m < 8.5: worst.append((k, m))
        if not worst: break
        for k, m in worst:
            a, b = k * 0.5, k * 0.5 + 0.5
            for p in plan:
                if p['t'] < b and p['t'] + len(p['x']) / SR > a: p['gain'] *= 10 ** ((m - 9.0) / 20)
    mix = vo + mu + sf
    # gate inputs
    margins = [vwin[k] - db(sf[i:i + vw]) for k, i in enumerate(range(0, N - vw + 1, vw)) if vwin[k] >= -45 and db(sf[i:i + vw]) > -90]
    ep, eq = env_db(mu_pre, hop), env_db(mu, hop); n_ = min(len(ep), len(eq), len(act))
    duck_meas = float(np.median((ep[:n_] - eq[:n_])[act[:n_]])) if act[:n_].sum() > 4 else 0.0   # measured on the stems while the voice speaks
    from scipy import signal
    bb, ab = signal.butter(2, [250 / 24000, 5000 / 24000], 'band')
    vb, mb = signal.lfilter(bb, ab, vo.mean(1)), signal.lfilter(bb, ab, mu.mean(1))
    seg = [(db(vb[i:i + SR // 2]) - db(mb[i:i + SR // 2])) for i in range(0, N - SR // 2, SR // 2) if db(vo[i:i + SR // 2]) > -45]
    for nm, x in (('stem_vo', vo), ('stem_music', mu), ('stem_sfx', sf)):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-c:a', 'pcm_s24le', A + nm + '.wav'],
                       input=np.ascontiguousarray(x, np.float32).tobytes(), check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-c:a', 'pcm_f32le', A + 'mix_raw.wav'],
                   input=np.ascontiguousarray(mix, np.float32).tobytes(), check=True)
    R = dict(samples=N, vo_lufs=round(lufs(vo), 2), music_lufs_preduck=-27.0, music_lufs=round(lufs(mu), 2), sfx_lufs=round(lufs(sf), 2),
             music_duck_db=duck, music_duck_measured_db=round(duck_meas, 2), gate_fail_windows=sum(1 for m in margins if m < 8),
             gate_min_margin_db=round(min(margins), 2) if margins else 99.0, music_first_100ms_stem_dbfs=round(db(mu[:SR // 10]), 1),
             speech_band_vo_minus_music_median_db=round(float(np.median(seg)), 1) if seg else 99.0,
             sfx_events=len({p['event'] for p in plan if p['device'] != 'shot'}), graphic_events=len(L['hits']))
    json.dump(R, open(A + 'mix_report.json', 'w'), indent=1, default=float)
    json.dump([dict({k: v for k, v in p.items() if k != 'x'}, gain_db=round(20 * np.log10(p['gain'] + 1e-9), 1)) for p in plan],
              open(A + 'sfx_plan.json', 'w'), indent=0, default=float)
    cfg.log('mix: VO %.1f, music %.1f (duck %.1f dB measured), SFX %d sounds for %d graphic events, min VO/SFX margin %.1f dB'
            % (R['vo_lufs'], R['music_lufs'], R['music_duck_measured_db'], len(plan), R['graphic_events'], R['gate_min_margin_db']))


if __name__ == '__main__':
    main()
