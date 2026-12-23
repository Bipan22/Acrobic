"""Procedural sound design (numpy only, no licences): whooshes timed to measured on-screen motion,
impacts on landings, typewriter-style ticks on letter reveals, risers into light flashes, paper
slaps. Refs measured: audio never drops to silence, frequent sub-bass hits on big transitions."""
import math
import numpy as np

SR = 48000


def _shaped_noise(n, centers, width, rng):
    """Noise whose spectral centre follows `centers` (Hz per block) - a whoosh is a moving band."""
    blk = 1024; hop = 512
    out = np.zeros(n + blk, np.float32); win = np.hanning(blk).astype(np.float32)
    freqs = np.fft.rfftfreq(blk, 1 / SR)
    nb = n // hop + 1
    cs = np.interp(np.arange(nb), np.linspace(0, nb - 1, len(centers)), centers)
    for b in range(nb):
        X = np.fft.rfft(rng.normal(0, 1, blk).astype(np.float32) * win)
        c = cs[b]
        g = np.exp(-0.5 * (np.log2((freqs + 1) / c) / width) ** 2)
        out[b * hop:b * hop + blk] += np.fft.irfft(X * g).astype(np.float32) * win
    return out[:n]


def whoosh(dur=0.6, strength=1.0, lo=300, hi=3200, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    cen = np.concatenate([np.geomspace(lo, hi, 8), np.geomspace(hi, lo * 1.5, 6)])
    x = _shaped_noise(n, cen, 0.9, rng)
    t = np.linspace(0, 1, n)
    env = np.where(t < 0.55, (t / 0.55) ** 2.2, np.exp(-(t - 0.55) * 9))
    x = x * env
    return (x / (np.abs(x).max() + 1e-6) * 0.5 * strength).astype(np.float32)


def impact(strength=1.0, f0=70, seed=1):
    rng = np.random.default_rng(seed)
    n = int(0.9 * SR); t = np.arange(n) / SR
    f = f0 * (1 + 0.8 * np.exp(-t * 30))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 6.5)
    click = rng.normal(0, 1, n) * np.exp(-t * 180) * 0.35
    x = body + click
    return (x / np.abs(x).max() * 0.7 * strength).astype(np.float32)


def tick(strength=1.0, seed=2):
    rng = np.random.default_rng(seed)
    n = int(0.06 * SR); t = np.arange(n) / SR
    x = rng.normal(0, 1, n) * np.exp(-t * 400) * 0.6
    x += np.sin(2 * np.pi * (2400 + rng.uniform(-300, 300)) * t) * np.exp(-t * 90) * 0.5
    x += np.sin(2 * np.pi * 180 * t) * np.exp(-t * 60) * 0.25
    return (x / np.abs(x).max() * 0.22 * strength).astype(np.float32)


def riser(dur=1.2, strength=1.0, seed=3):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = _shaped_noise(n, np.geomspace(400, 6000, 12), 0.7, rng)
    t = np.linspace(0, 1, n)
    x *= t ** 2.5
    return (x / (np.abs(x).max() + 1e-6) * 0.45 * strength).astype(np.float32)


def paper(strength=1.0, seed=4):
    rng = np.random.default_rng(seed)
    n = int(0.25 * SR); t = np.arange(n) / SR
    x = _shaped_noise(n, [2500, 4000, 1800], 1.2, rng) * np.exp(-t * 25)
    return (x / (np.abs(x).max() + 1e-6) * 0.35 * strength).astype(np.float32)


def room_tone(dur, level=0.012, seed=5):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = _shaped_noise(n, [180, 260, 200], 1.5, rng)
    return (x / (np.abs(x).max() + 1e-6) * level).astype(np.float32)


KINDS = {'whoosh': whoosh, 'impact': impact, 'tick': tick, 'riser': riser, 'paper': paper}


def mix(duration, cues, tone=True):
    """cues: list of (time, kind, kwargs). Returns stereo float32 with light panning variation."""
    n = int(duration * SR) + SR
    out = np.zeros((n, 2), np.float32)
    if tone:
        r = room_tone(duration + 1); out[:len(r), 0] += r; out[:len(r), 1] += r
    for i, (t, kind, kw) in enumerate(cues):
        kw = dict(kw); pan = kw.pop('pan', 0.0); off = kw.pop('offset', 0.0)
        x = KINDS[kind](**kw, seed=i * 7 + 11) if 'seed' not in kw else KINDS[kind](**kw)
        s = int(max(0, t + off) * SR)
        e = min(n, s + len(x))
        l, r = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        out[s:e, 0] += x[:e - s] * l * 1.41; out[s:e, 1] += x[:e - s] * r * 1.41
    pk = np.abs(out).max()
    if pk > 0.95: out *= 0.95 / pk
    return out[:int(duration * SR)]


def write_wav(path, x):
    import wave
    y = (np.clip(x, -1, 1) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes())
