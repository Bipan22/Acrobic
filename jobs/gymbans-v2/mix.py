# Banned Gymnastics Moves - sound design + mix + automated VO/SFX gate (adapted from emuwar_new/audio/mix.py).
# Adapted from /workspace/work/emuwar_anim/audio/mix.py. All times are GLOBAL seconds (VO clock + 1.0 s cold open),
# taken from /workspace/work/emuwar_new/PLAN.md shot list.
# Loop: every stream is also rendered 0.40 s BEFORE frame 0 (pre-roll). The last 0.40 s of the mix is an equal-power
# crossfade from the tail into that pre-roll, so sample N-1 runs straight into sample 0 (= picture blend 39.667-40.067).
import numpy as np, json, subprocess, wave, os
from scipy import signal
from scipy.ndimage import maximum_filter1d
SR = 48000
D = os.environ['JOB_DIR'].rstrip('/') + '/'
A = os.environ.get('AUDIO_OUT', D + 'audio_out').rstrip('/') + '/'; os.makedirs(A, exist_ok=True)
X = D + 'audio/extra/'                                 # fetched for this video (Mixkit), 48 kHz mono f32
X2 = X
L = os.environ.get('SFXLIB', D + 'sfxlib').rstrip('/') + '/'                    # shared library, 44.1 kHz mono f32 (read only)
OFF = 1.0
WORDS = json.load(open(D + 'words.json'))
N = 1786 * SR // 30                              # 2,857,600 samples = 59.5333 s
P = int(0.40 * SR)                               # pre-roll / loop crossfade length
TOT = P + N
open(A + 'len.txt', 'w').write('%.6f\n' % (N / SR))
sfx = np.zeros((TOT, 2), np.float32)    # beds + spot effects (ducked, gated)
hbuf = np.zeros((TOT, 2), np.float32)   # hero hits (sentence gaps only)
cbuf = np.zeros((TOT, 2), np.float32)   # cold-open gun (hero; starts exactly at frame 0, not pre-rolled)
events = []

def dec(path, ch=1):
    return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', str(ch), '-ar', str(SR), '-f', 'f32le', '-'],
                                        capture_output=True).stdout, np.float32).copy()
_c = {}
def raw(k):
    if k not in _c:
        if os.path.exists(X + k + '.mp3'): _c[k] = dec(X + k + '.mp3', 1)
        else: _c[k] = signal.resample_poly(np.fromfile(L + 'wav/%s.f32' % k, np.float32), 160, 147).astype(np.float32)
    return _c[k]
def filt(x, lp=None, hp=None):
    if lp: b, a = signal.butter(2, lp / (SR / 2)); x = signal.lfilter(b, a, x)
    if hp: b, a = signal.butter(2, hp / (SR / 2), 'high'); x = signal.lfilter(b, a, x)
    return x.astype(np.float32)
def S(k, off=0.0, dur=None, fi=0.005, fo=0.08, lp=None, hp=None):
    x = raw(k)
    d = (len(x) / SR - off) if dur is None else dur
    seg = filt(x[int(off * SR): int((off + d) * SR)].copy(), lp, hp)
    n = len(seg); i1 = max(1, int(fi * SR)); o1 = max(1, min(n // 2, int(fo * SR)))
    seg[:i1] *= np.linspace(0, 1, i1); seg[-o1:] *= np.linspace(1, 0, o1)
    return seg / (np.abs(seg).max() + 1e-9)
def mom_max(x):
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]; a1 = [1.0, -1.69065929318241, 0.73248077421585]
    y = signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], signal.lfilter(b1, a1, x))
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)]); w = int(0.4 * SR)
    if len(y) <= w: return -0.691 + 10 * np.log10(2 * c[-1] / w + 1e-12)
    return float(-0.691 + 10 * np.log10(2 * (c[w:] - c[:-w]).max() / w + 1e-12))

def add(t, x, db=0.0, pan=0.0, align='start', name='', src='', hero=False, env=None, buf=None, tgt=None):
    if tgt is not None: x = x * 10 ** ((tgt - mom_max(x)) / 20); db = 0.0
    pk = np.argmax(np.abs(x)) / SR
    if align == 'peak': t = t - pk
    i = P + int(round(t * SR))
    if i < 0: x = x[-i:]; i = 0
    j = min(TOT, i + len(x))
    if j <= i: return
    y = x[:j - i] * 10 ** (db / 20)
    if env is not None: y = y * env[:j - i]
    B = buf if buf is not None else (hbuf if hero else sfx)
    if np.ndim(pan) == 0:
        lg, rg = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    else:
        pp = np.linspace(pan[0], pan[1], len(x))[:j - i]; lg, rg = np.cos((pp + 1) * np.pi / 4), np.sin((pp + 1) * np.pi / 4)
    B[i:j, 0] += y * lg * 1.414; B[i:j, 1] += y * rg * 1.414
    events.append(dict(name=name, src=src, start=round(t, 3), peak=round(t + pk, 3),
                       end=round((j - P) / SR, 3), gain_db=db, target_lufs_m=tgt, hero=hero))

def bed(k, t0, t1, db0, db1=None, off=0.0, fi=0.3, fo=0.3, lp=None, hp=None, pan=0.0, name=''):
    need = int((t1 - t0) * SR)
    x = raw(k)[int(off * SR):]
    if len(x) < need: x = np.tile(x, need // len(x) + 2)
    x = filt(x[:need].copy(), lp, hp)
    n = len(x); i1 = max(1, min(n // 2, int(fi * SR))); o1 = max(1, min(n // 2, int(fo * SR)))
    x[:i1] *= np.linspace(0, 1, i1); x[-o1:] *= np.linspace(1, 0, o1)
    x = x / (np.sqrt((x ** 2).mean()) + 1e-9) * 0.1
    db1 = db0 if db1 is None else db1
    env = (10 ** (np.linspace(db0, db1, n) / 20)).astype(np.float32)
    add(t0, x, 0.0, pan, name=name or k, src=k, env=env)

END = N / SR
def tw(w, after=0.):
    for x in WORDS:
        if x['word'].lower().strip(".,:'") == w.lower() and x['start'] + OFF >= after - 1e-6: return x['start'] + OFF
    raise KeyError(w)
# ============ PRE-ROLL + CO 0-1.00: arena murmur, a gasp as she stands on the bar, flashbulbs, cable creak ============
bed('mk364', -0.40, 5.70, -15, -17, off=6.0, fi=0.01, fo=0.4, hp=150, name='arena crowd murmur 1972 (CO-A2)')
add(0.12, S('fs635110', 0.0, 1.4, hp=200), tgt=-21, pan=-.2, name='CO: crowd gasp (hook, before VO)', src='sfxlib fs635110', hero=True)
for tt, pn in [(0.22, .4), (0.58, -.5), (6.4, .3), (7.6, -.4)]:
    add(tt, S('fs595044', 0.2 + tt % 1.3, 0.35, hp=600), db=-9, pan=pn, name='flashbulb pop', src='freesound 595044')
add(0.35, S('fs119468', 0.0, 1.2, hp=300), db=-6, pan=.1, name='CO: bar cable creak', src='sfxlib fs119468')
# ============ A1 strobe: soft vintage shutter on each freeze-frame ============
for tt in (1.06, 1.30, 1.54, 1.78):
    add(tt, S('mk1438', 0.0, 0.5, hp=400), db=-10, pan=(tt - 1.4) * 1.2, name='A1: strobe freeze shutter', src='mixkit 1438')
# ============ A2 rule book ============
add(2.98, S('mk1530', 0.0, 1.0, hp=200), db=-4, name='A2: FIG page slides up', src='mixkit 1530')
add(4.36, S('fs351145', 3.2, 0.6, hp=300), db=-3, pan=.2, name='A2: marker strike-through KORBUT', src='sfxlib fs351145')
add(4.66, S('fs321137', 0.0, 0.8, hp=300), db=0, pan=.1, name='A2: marker circle', src='sfxlib fs321137')
add(5.36, S('fs470710', 0.4, 1.0), tgt=-19, align='peak', name='A2: BANNED stamp (gap after "book")', src='sfxlib fs470710', hero=True)
add(5.36, S('mk549', 1.4, 2.2, lp=900), tgt=-22, align='peak', name='A2: low drum under the stamp', src='mixkit 549', hero=True)
# ============ B1-B5 Munich ============
bed('mk364', 5.65, 15.95, -16, -18, off=20.0, fi=0.4, fo=0.5, hp=150, name='arena murmur Munich')
for i, tt in enumerate((8.62, 9.12, 9.62)):
    add(tt, S('fs154399', 0.0 + .45 * i, 0.4, hp=250), db=-6, pan=-.2, name='B2: chalk clap', src='freesound 154399')
add(10.62, S('fs119468', 0.0, 1.5, hp=300), db=-4, pan=.15, name='B3: bar creak as she climbs on top', src='sfxlib fs119468')
add(11.13, S('fs351145', 0.5, 0.4, hp=300), db=-9, name='B3: marker arrow HIGH BAR', src='sfxlib fs351145')
add(12.14, S('fs119468', 1.0, 1.2, hp=300), db=-8, pan=.15, name='B4: bar creak as she stands', src='sfxlib fs119468')
add(13.21, S('mk1469', 0.2, 0.8, hp=500), db=-12, pan=(-.3, .3), name='B5: backflip air (soft)', src='mixkit 1469')
add(14.13, S('fs813395', 0.0, 1.6, hp=120), db=-1, align='peak', name='B5: catch - gymnastics bar impact', src='freesound 813395')
add(14.15, S('fs217459', 0.0, 0.4, hp=800), db=-6, pan=.3, name='B5: cable ping on the catch', src='sfxlib fs217459')
add(15.58, S('fs792298', 0.3, 2.6, fi=0.08, fo=0.8, hp=200), tgt=-22, name='B5: applause swell (gap after "again")', src='freesound 792298', hero=True)
# ============ C1-C2 1977 ============
bed('fs845594', 15.85, 21.80, -18, -21, off=2.0, fi=0.6, fo=0.6, hp=200, name='C1/C2: crowd cheering 1977 (low)')
add(17.50, S('fs792298', 3.0, 2.0, fi=0.05, fo=0.5, hp=200), db=-10, name='C1: applause on the salute', src='freesound 792298')
add(19.27, S('mk1469', 0.2, 0.8, hp=500), db=-13, pan=(.3, -.3), name='C2: twist air (soft)', src='mixkit 1469')
add(20.52, S('fs321137', 0.0, 0.8, hp=300), db=-4, name='C2: marker twist helix', src='sfxlib fs321137')
# ============ D1 judges / applause ============
for i, tt in enumerate((22.74, 22.84, 22.94)):
    add(tt, S('mk2380', 0.0, 0.6, hp=300), db=-6, pan=-.6 + .6 * i, name='D1: score card raised', src='mixkit 2380')
bed('fs845594', 23.0, 24.95, -13, -17, off=6.0, fi=0.15, fo=0.4, hp=200, name='D1: applause, champion')
# ============ D2-E3 1980: training hall room tone, clock, calendar ============
bed('fs837406', 24.90, 36.80, -17, -18, off=30.0, fi=0.4, fo=0.3, hp=100, name='1980 training hall room tone')
bed('mk1046', 26.50, 28.95, -18, -19, off=2.0, fi=0.2, fo=0.3, hp=300, name='E1: clock ticking')
for tt in (26.72, 26.84, 26.95, 27.03, 27.09):
    add(tt, S('fs710163', 0.0, 0.35, hp=400), db=-5, pan=.35, name='E1: calendar page tear', src='sfxlib fs710163')
add(30.85, S('mk1492', 0.3, 1.0, hp=200), db=-10, align='peak', name='E2>E3: zoom-through (the one transition whoosh)', src='mixkit 1492')
for tt in (33.09, 34.19):
    add(tt, S('mk1438', 0.0, 0.5, hp=400), db=-12, name='E3: strobe freeze shutter', src='mixkit 1438')
add(32.60, S('fs351145', 3.0, 0.9, hp=300), db=-8, name='E3: marker arc', src='sfxlib fs351145')
add(35.24, S('fs351145', 0.4, 0.7, hp=300), db=-8, name='E3: marker dive-roll path', src='sfxlib fs351145')
# ============ F: sombre - heartbeat under the freeze, then near silence; cold room tone ============
add(36.30, S('mk497', 0.2, 1.7, fi=0.1, fo=0.4, lp=400), tgt=-26, name='F1: heartbeat swell (gap before "She came up short")', src='mixkit 497', hero=True)
bed('fs837406', 38.25, 44.20, -24, -22, off=80.0, fi=0.5, fo=0.6, hp=100, name='F2/F3: empty hall room tone (very low)')
# ============ G: rules ============
add(45.90, S('mk549', 1.4, 2.6, lp=900), tgt=-23, align='peak', name='G1: low impact as the rules change (gap)', src='mixkit 549', hero=True)
for tt in (46.30, 46.40, 46.49, 46.57, 46.64):
    add(tt, S('fs710163', 0.0, 0.35, hp=400), db=-5, pan=.35, name='G2: calendar page tear', src='sfxlib fs710163')
bed('mk1046', 46.10, 48.70, -19, -20, off=10.0, fi=0.2, fo=0.3, hp=300, name='G2: clock ticking')
add(48.74, S('mk1530', 0.0, 1.0, hp=200), db=-4, name='G3: code page slides up', src='mixkit 1530')
add(50.07, S('fs351145', 3.2, 0.6, hp=300), db=-3, pan=.2, name='G3: strike KORBUT', src='sfxlib fs351145')
add(50.97, S('fs351145', 3.2, 0.6, hp=300), db=-3, pan=-.1, name='G3: strike MUKHINA', src='sfxlib fs351145')
add(51.85, S('fs470710', 0.4, 1.0), db=-2, align='peak', name='G3: DELETED stamp (ducked)', src='sfxlib fs470710')
add(53.20, S('fs470710', 0.4, 1.0), tgt=-20, align='peak', name='G3: date stamp 31.12.1984 (gap after "rules")', src='sfxlib fs470710', hero=True)
add(53.20, S('mk549', 1.4, 2.2, lp=900), tgt=-23, align='peak', name='G3: low drum under the date stamp', src='mixkit 549', hero=True)
# ============ H: 2017 ============
add(53.60, S('mk1530', 0.0, 1.0, hp=200), db=-5, name='H1: 2017 code card slides in', src='mixkit 1530')
add(54.30, S('fs321137', 0.0, 0.8, hp=300), db=-3, name='H1: marker circle', src='sfxlib fs321137')
add(55.67, S('fs351145', 3.0, 0.9, hp=300), db=-7, name='H1: marker dive-roll path', src='sfxlib fs351145')
add(56.62, S('fs351145', 3.2, 0.5, hp=300), db=-3, name='H1: red X', src='sfxlib fs351145')
add(57.76, S('mk386', 0.0, 0.6, hp=200), db=-4, pan=-.4, name='H2: WOMEN card thrown', src='mixkit 386')
add(58.55, S('mk386', 0.0, 0.6, hp=200), db=-4, pan=.4, name='H2: MEN card thrown', src='mixkit 386')
add(59.08, S('fs470710', 0.4, 1.0), tgt=-18, align='peak', name='H2: BANNED stamp (after the last word)', src='sfxlib fs470710', hero=True)
add(59.08, S('mk549', 1.4, 2.0, lp=900), tgt=-22, align='peak', name='H2: low drum under the stamp', src='mixkit 549', hero=True)
bed('mk364', 58.6, END, -24, -15, off=30.0, fi=0.4, fo=0.01, hp=150, name='tail: arena murmur rises into the loop')

# ======================= MUSIC =======================
tt = (np.arange(TOT) - P) / SR
def music_seg(path, file_t_at_zero, t0, t1):
    m = dec(path, 2).reshape(-1, 2)
    out = np.zeros((TOT, 2), np.float32)
    i0 = P + int(round(t0 * SR)); i1 = P + int(round(t1 * SR))
    s = int(round((file_t_at_zero + t0) * SR))
    seg = m[max(0, s):s + (i1 - i0)][:TOT - i0]
    out[i0:i0 + len(seg)] = seg
    return out
MU = D + 'audio/mk/'
# A "Sports Highlights" (Ahjay Stelino, Mixkit #51): uplifting/tense, playing at frame 0 (file 2.0 s at t=0, pre-roll incl.)
mA = music_seg(MU + 'm51.mp3', 2.0, -0.40, 27.6)
# B "Piano Reflections" (Ahjay Stelino, Mixkit #22): sombre piano from the 1980 date, near-silent through the injury lines
mB = music_seg(MU + 'm22.mp3', 4.0 - 26.2, 26.2, 45.2)
# C "The Long Road" (Ahjay Stelino, Mixkit #52): resolute for the rule changes, from "The sport started to change"
mC = music_seg(MU + 'm52.mp3', 18.0 - 44.1, 44.1, END + 0.01)
xA = np.interp(tt, [-1, 26.3, 27.5], [1, 1, 0]).astype(np.float32)[:, None]
xB = np.interp(tt, [26.2, 27.2, 36.4, 36.9, 43.9, 44.8], [0, 1, 1, 10 ** (-20 / 20), 10 ** (-20 / 20), 0]).astype(np.float32)[:, None]
xC = np.interp(tt, [44.0, 44.6, 58.8, END], [0, 1, 1, .55]).astype(np.float32)[:, None]
music = mA * xA * 10 ** (-2 / 20) + mB * xB * 10 ** (3 / 20) + mC * xC
_bh, _ah = signal.butter(2, 90 / (SR / 2), 'high'); music = signal.lfilter(_bh, _ah, music, axis=0).astype(np.float32)

# ---------------- VO + sidechain ----------------
vo = dec(D + 'vo_full.wav', 1)
vbuf = np.zeros(TOT, np.float32); _i = P + int(OFF * SR); vbuf[_i:_i + len(vo)] = vo[:TOT - _i]
def kweight(x):
    b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]; a1 = [1.0, -1.69065929318241, 0.73248077421585]
    b2 = [1.0, -2.0, 1.0]; a2 = [1.0, -1.99004745483398, 0.99007225036621]
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)
def lufs(x):
    x = x if x.ndim == 2 else x[:, None]
    y = kweight(x); blk = int(0.4 * SR); hop = int(0.1 * SR)
    p = np.array([(y[i:i + blk] ** 2).mean(0).sum() for i in range(0, len(y) - blk, hop)])
    l = -0.691 + 10 * np.log10(p + 1e-12)
    p = p[l > -70]; l = l[l > -70]
    if len(p) == 0: return -99.0
    rel = -0.691 + 10 * np.log10(p.mean()) - 10
    return float(-0.691 + 10 * np.log10(p[l > rel].mean()))
M = slice(P, P + N)                      # the 40.067 s timeline (pre-roll excluded)
vo2 = np.stack([vbuf, vbuf], 1)
vo2 *= 10 ** ((-15 - lufs(vo2[M])) / 20)
env = np.sqrt(np.convolve(vo2[:, 0] ** 2, np.ones(480) / 480, 'same'))
act = (env > 10 ** (-42 / 20)).astype(np.float32)
la = int(0.03 * SR); act = np.concatenate([act[la:], np.zeros(la, np.float32)])
k_att = 1 - np.exp(-1 / (0.04 * SR)); k_rel = 1 - np.exp(-1 / (0.25 * SR))
scv = np.zeros(TOT, np.float32); s_ = 0.0; H = 480
for i0 in range(0, TOT, H):
    x_ = act[i0:i0 + H].max()
    kk = 1 - (1 - (k_att if x_ > s_ else k_rel)) ** H
    s_ += (x_ - s_) * kk; scv[i0:i0 + H] = s_
# music: 8 dB broadband duck + an extra 6 dB dip of the 250-5000 Hz speech band while the voice speaks
music_pre = music.copy()
music *= (10 ** (-8 * scv / 20))[:, None]
bb, ab = signal.butter(2, [250 / (SR / 2), 5000 / (SR / 2)], 'band')
mband = signal.lfilter(bb, ab, music, axis=0).astype(np.float32)
music = music - mband * (1 - 10 ** (-6 * scv / 20))[:, None]
_ng = 10 ** ((-27 - lufs(music[M])) / 20); music *= _ng; music_pre *= _ng
duck = (10 ** (-10 * scv / 20))[:, None]
_gs = 10 ** ((-27 - lufs((sfx * duck)[M])) / 20)
BEDS = sfx * duck * _gs
HERO_ALL = (hbuf + cbuf) * duck * _gs

# ---------------- gate: SFX >= 8 dB under VO in every 0.5 s VO-active window ----------------
W5 = int(0.5 * SR); HOP = int(0.05 * SR)
vm = vo2.mean(1)
def wdb(x):
    c = np.concatenate([[0.0], np.cumsum(x[M].astype(np.float64) ** 2)])
    idx = np.arange(0, N - W5, HOP)
    return idx, 10 * np.log10((c[idx + W5] - c[idx]) / W5 + 1e-12)
_sp = (np.sqrt(np.convolve(vm ** 2, np.ones(480) / 480, 'same')) > 10 ** (-45 / 20)).astype(np.float64)
_spd = maximum_filter1d(_sp, int(0.08 * SR)).astype(np.float32)
def wdbm(x, msk):
    c = np.concatenate([[0.0], np.cumsum(x[M].astype(np.float64) ** 2 * msk[M])]); cm = np.concatenate([[0.0], np.cumsum(msk[M])])
    idx = np.arange(0, N - W5, HOP)
    return 10 * np.log10((c[idx + W5] - c[idx]) / np.maximum(cm[idx + W5] - cm[idx], 1) + 1e-12)
def scan(sx, hx, strict=False):
    """VO window = 0.5 s window with VO > -45 dBFS; SFX must sit >= 8 dB under VO in each. Main rule only: a window that
    straddles a sentence gap where a hero hit dominates is measured over the speech samples (+-40 ms)."""
    idx, v = wdb(vm); _, s = wdb(sx.mean(1)); _, h = wdb(hx.mean(1))
    m = v > -45
    if not strict:
        hd = (h > s - 3.0)
        vs = wdbm(vm, _spd); ss = wdbm(sx.mean(1), _spd)
        v = np.where(hd, vs, v); s = np.where(hd, ss, s)
    return [(i / SR, a_, b_) for i, a_, b_, k in zip(idx, v, s, m) if k]
gain = np.ones(TOT, np.float32); hgain = np.ones(TOT, np.float32)
for it in range(24):
    cur = BEDS * gain[:, None] + HERO_ALL * hgain[:, None]
    need = np.zeros(TOT, np.float32); bad = 0
    for t0, v, s in scan(cur, HERO_ALL * hgain[:, None]):
        if v - s < 9.0:
            bad += 1; i = P + int(t0 * SR); need[i:i + W5] = np.maximum(need[i:i + W5], 9.6 - (v - s))
    if bad == 0: break
    need = np.convolve(maximum_filter1d(need, 2400), np.ones(2400) / 2400, 'same')
    gain *= 10 ** (-need / 20)
    hgain *= 10 ** (-np.convolve(need * _spd, np.ones(480) / 480, 'same') / 20)
    print('gate pass', it, 'windows fixed', bad)
sfx_all = BEDS * gain[:, None] + HERO_ALL * hgain[:, None]

# ---------------- sum + loop crossfade (tail -> pre-roll that leads into frame 0) ----------------
def loop(x):
    y = x[M].copy(); pre = x[:P]
    ph = np.linspace(0, np.pi / 2, P)[:, None] if x.ndim == 2 else np.linspace(0, np.pi / 2, P)
    y[N - P:] = y[N - P:] * np.cos(ph) + pre * np.sin(ph)
    return y
musicL = loop(music); sfxL = loop(sfx_all); voL = vo2[M].copy()
mixL = voL + musicL + sfxL
mixL *= 10 ** ((-14 - lufs(mixL)) / 20)

def wr(fn, x):
    w = wave.open(fn, 'wb'); w.setnchannels(2); w.setsampwidth(3); w.setframerate(SR)
    y = (np.clip(x, -1, 1 - 2 ** -23) * (2 ** 23)).astype(np.int32)
    w.writeframes(y.astype('<i4').view(np.uint8).reshape(-1, 4)[:, :3].tobytes()); w.close()
wr(A + 'mix_raw.wav', mixL / max(1.0, np.abs(mixL).max() / 0.999))
for nm, s in (('vo', voL), ('music', musicL), ('sfx', sfxL)): wr(A + 'stem_%s.wav' % nm, s)

# ---------------- reports ----------------
rows = scan(sfx_all, HERO_ALL * hgain[:, None]); deltas = np.array([v - s for _, v, s in rows])
rows_s = scan(sfx_all, HERO_ALL * hgain[:, None], strict=True); deltas_s = np.array([v - s for _, v, s in rows_s])
strict_fails = [dict(t=round(t0, 2), margin_db=round(float(v - s), 1)) for t0, v, s in rows_s if v - s < 8]
SENT = [(min(w['start'] for w in WORDS if w['sent'] == s) + OFF, max(w['end'] for w in WORDS if w['sent'] == s) + OFF) for s in sorted({w['sent'] for w in WORDS})]
def in_gap(t): return t < SENT[0][0] or t > SENT[-1][1] or any(a[1] <= t <= b[0] for a, b in zip(SENT, SENT[1:]))
hero = []
for e in events:
    if e['hero']:
        i = P + int(e['peak'] * SR)
        hero.append(dict(name=e['name'], peak=e['peak'], in_gap=bool(in_gap(e['peak'])),
                         gate_trim_db=0.0 if e.get('stem') == 'music' else round(float(20 * np.log10(hgain[min(i, TOT - 1)])), 1), stem=e.get('stem', 'sfx')))
# music vs VO in the 250-5000 Hz speech band, 0.5 s windows where the voice is active
vb = signal.lfilter(bb, ab, voL.mean(1)); mb = signal.lfilter(bb, ab, musicL.mean(1))
bw = []
for i in range(0, N - W5, HOP):
    v_ = 20 * np.log10(np.sqrt((vb[i:i + W5] ** 2).mean()) + 1e-9)
    mk_ = _spd[P + i:P + i + W5] > 0
    if mk_.mean() > 0.3:   # window where the voice speaks for >30 % of the time; measured over the speech samples only
        v_ = 20 * np.log10(np.sqrt((vb[i:i + W5][mk_] ** 2).mean()) + 1e-9)
        bw.append(v_ - 20 * np.log10(np.sqrt((mb[i:i + W5][mk_] ** 2).mean()) + 1e-9))
bw = np.array(bw)
mfull = np.array([20 * np.log10(np.sqrt((musicL[i:i + SR].mean(1) ** 2).mean()) + 1e-9) for i in range(0, N - SR, SR // 2)])
m100 = 20 * np.log10(np.sqrt((musicL[:int(.1 * SR)] ** 2).mean()) + 1e-9)
drop = 20 * np.log10(np.sqrt((musicL[int(37.5 * SR):int(43.5 * SR)] ** 2).mean()) + 1e-9)
pre_drop = 20 * np.log10(np.sqrt((musicL[int(28.0 * SR):int(36.0 * SR)] ** 2).mean()) + 1e-9)
bedL = musicL + sfxL - loop(HERO_ALL * hgain[:, None])
_dk = []
for i in range(0, N - W5, HOP * 4):
    if (_spd[P + i:P + i + W5] > 0).mean() > .8:
        a_ = np.sqrt((music_pre[P + i:P + i + W5] ** 2).mean()) + 1e-9; b_ = np.sqrt((music[P + i:P + i + W5] ** 2).mean()) + 1e-9
        if 20 * np.log10(a_) > -60: _dk.append(20 * np.log10(a_ / b_))
rep = dict(length_s=round(N / SR, 6), samples=N, music_duck_measured_db=round(float(np.median(_dk)), 2),
           vo_lufs=round(lufs(voL), 2), music_lufs=round(lufs(musicL), 2), sfx_lufs=round(lufs(sfxL), 2),
           music_duck_db=8, sfx_duck_db=10, music_first_100ms_stem_dbfs=round(float(m100), 1),
           music_first_1s_stem_dbfs=round(float(20 * np.log10(np.sqrt((musicL[:SR] ** 2).mean()) + 1e-9)), 1),
           music_median_1s_stem_dbfs=round(float(np.median(mfull)), 1),
           music_sombre_37_5_43_5_db_vs_28_36=round(float(drop - pre_drop), 1),
           speech_band_vo_minus_music_median_db=round(float(np.median(bw)), 1),
           speech_band_vo_minus_music_p5_db=round(float(np.percentile(bw, 5)), 1),
           speech_band_vo_minus_music_min_db=round(float(bw.min()), 1),
           gate_trim_max_db=round(float(20 * np.log10(gain.min())), 1),
           gate_windows=len(rows), gate_min_margin_db=round(float(deltas.min()), 2),
           gate_worst_t=round(float(rows[int(np.argmin(deltas))][0]), 2), gate_fail_windows=int((deltas < 8).sum()),
           strict_any_vo_windows=len(rows_s), strict_min_margin_db=round(float(deltas_s.min()), 2), strict_fail_windows=strict_fails,
           loop_bed_last50ms_dbfs=round(float(20 * np.log10(np.sqrt((bedL[-2400:] ** 2).mean()) + 1e-9)), 1),
           loop_bed_first50ms_dbfs=round(float(20 * np.log10(np.sqrt((bedL[:2400] ** 2).mean()) + 1e-9)), 1),
           hero=hero,
           extra_checks={'music_near_silence_around_injury_ge_12db': bool(drop - pre_drop <= -12)},
           margins=[dict(t=round(t0, 2), vo_db=round(float(v), 1), sfx_db=round(float(s), 1), margin_db=round(float(v - s), 1)) for t0, v, s in rows])
json.dump(rep, open(A + 'mix_report.json', 'w'), indent=1)
json.dump(dict(time_base='global seconds (voice clock + 1.0 s cold open); negative = loop pre-roll', length_s=round(N / SR, 6),
               sentences=[dict(sent=i, start=round(a, 3), end=round(b, 3)) for i, (a, b) in enumerate(SENT)], events=events),
          open(A + 'event_times.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != 'margins'}, indent=1))

