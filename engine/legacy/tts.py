# VO on the runner: edge-tts per sentence with WordBoundary timings, then assemble with designed gaps.
# job.json "vo": {"mode": "tts"|"asset", "voice", "rate", "script": "script_tts.json", "gap_after": [...], "pause_cap": [...]}
# -> JOB/vo/sNN.mp3+json, JOB/vo_full.wav (44.1 kHz mono 16-bit), JOB/words.json, JOB/sents.json
# usage: tts.py [outdir]   (outdir defaults to the job dir; use another dir to compare against a shipped VO)
import asyncio, json, os, sys, time, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg
import edge_tts

J = jobcfg.load(); D = jobcfg.job_dir(); V = J['vo']
OUT = (sys.argv[1].rstrip('/') + '/') if len(sys.argv) > 1 else D
os.makedirs(OUT + 'vo', exist_ok=True)
VOICE = V.get('voice', 'en-US-AndrewMultilingualNeural'); RATE = V.get('rate', '-4%')
assert 'Female' not in VOICE and VOICE.split('-')[-1].replace('Neural', '').replace('Multilingual', '') not in (
    'Jenny', 'Aria', 'Ava', 'Emma', 'Michelle', 'Sonia', 'Libby', 'Natasha'), 'male voices only'
SCRIPT = json.load(open(D + V.get('script', 'script_tts.json')))


async def one(i, s):
    c = edge_tts.Communicate(s, VOICE, rate=RATE, boundary='WordBoundary')
    words = []; buf = b''
    async for ch in c.stream():
        if ch['type'] == 'audio': buf += ch['data']
        elif ch['type'] == 'WordBoundary':
            words.append({'word': ch['text'], 'start': round(ch['offset'] / 1e7, 3), 'end': round((ch['offset'] + ch['duration']) / 1e7, 3)})
    assert buf and words
    open(OUT + 'vo/s%02d.mp3' % i, 'wb').write(buf)
    json.dump(dict(text=s, words=words), open(OUT + 'vo/s%02d.json' % i, 'w'))


for i, s in enumerate(SCRIPT):
    if os.path.exists(OUT + 'vo/s%02d.json' % i): continue
    for k in range(12):
        try: asyncio.run(one(i, s)); print('tts ok', i, flush=True); break
        except Exception as e: print('tts retry', i, k, type(e).__name__, e, flush=True); time.sleep(3)
    else: sys.exit('edge-tts failed for sentence %d' % i)

# ---- assemble (port of gymbans/vo_build.py): trim, cap internal pauses, designed gaps, remap word times
SR = 44100
n = len(SCRIPT)
GAP = V.get('gap_after', [0.35] * (n - 1) + [0.0]); CAP = V.get('pause_cap', [0.17] * n)
out = []; words = []; t = 0.0; sents = []
for i in range(n):
    f = OUT + 'vo/s%02d.mp3' % i
    x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                                     capture_output=True).stdout, np.float32).copy()
    Jw = json.load(open(f[:-4] + '.json'))
    env = np.sqrt(np.convolve(x ** 2, np.ones(441) / 441, 'same')); th = env.max() * 0.02
    nz = np.where(env > th)[0]; a = max(0, nz[0] - int(0.03 * SR)); b = min(len(x), nz[-1] + int(0.06 * SR))
    seg = x[a:b]
    e2 = np.sqrt(np.convolve(seg ** 2, np.ones(441) / 441, 'same')); sil = e2 < 10 ** (-45 / 20)
    d = np.diff(np.r_[0, sil.astype(int), 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    cut = []; cap = int(CAP[i] * SR)
    for p, q in zip(st, en):
        if p < int(0.1 * SR) or q > len(seg) - int(0.1 * SR): continue
        if q - p > cap: m = (p + q) // 2; h = cap // 2; cut.append((m - ((q - p) // 2 - h), m + ((q - p) // 2 - h)))
    keep = np.ones(len(seg), bool)
    for p, q in cut: keep[p:q] = False
    mapidx = np.cumsum(keep) - 1
    def remap(tt):
        k = int(min(max(tt * SR - a, 0), len(seg) - 1)); return (mapidx[k] + a) / SR
    for w in Jw['words']: w['start'] = remap(w['start']); w['end'] = remap(min(w['end'], b / SR))
    seg = seg[keep]; b = a + len(seg); f_ = int(0.008 * SR); seg[:f_] *= np.linspace(0, 1, f_); seg[-f_:] *= np.linspace(1, 0, f_)
    for w in Jw['words']:
        words.append(dict(word=w['word'], start=round(t + w['start'] - a / SR, 3), end=round(t + min(w['end'], b / SR) - a / SR, 3), sent=i))
    sents.append(dict(i=i, start=round(t, 3), end=round(t + len(seg) / SR, 3), text=Jw['text']))
    out.append(seg); t += len(seg) / SR
    out.append(np.zeros(int(GAP[i] * SR), np.float32)); t += GAP[i]
y = np.concatenate(out)
with wave.open(OUT + 'vo_full.wav', 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
json.dump(words, open(OUT + 'words.json', 'w'), indent=0); json.dump(sents, open(OUT + 'sents.json', 'w'), indent=1)
print('VO total %.3f s, %d words, %d sentences -> %s' % (len(y) / SR, len(words), n, OUT))
