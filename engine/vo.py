# VO: edge-tts en-US-AndrewMultilingualNeural at -4 % (male, fixed), one request per line, cached by content hash.
#  - job.json "vo": {"lines": [{"text": caption text, "say": optional spoken text, "gap_after": s}], "pronounce": {"Kaylia": "Kay-lee-ah"},
#                    "start": 0.1, "gap": 0.18}
#  - pronunciation map is applied to the SPOKEN text only; captions keep the correct spelling (words.json carries `text` words)
#  - each line is trimmed (leading/trailing silence), internal pauses are capped at 0.45 s, sentence gaps clamped to 120-250 ms
#  -> work/vo.wav (48 kHz mono float), work/words.json, work/sents.json, work/vo_report.json
import asyncio, json, os, re, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

VOICE, RATE = 'en-US-AndrewMultilingualNeural', '-4%'     # permanent (user rule): male voice, -4 %
SR = 48000
GAP_MIN, GAP_MAX, PAUSE_CAP = 0.12, 0.25, 0.45


def proxy_patch():
    """sandbox only: aiohttp rejects proxy credentials in the URL form some gateways use; harmless elsewhere"""
    if '@' not in (os.environ.get('HTTPS_PROXY', '') + os.environ.get('https_proxy', '')): return
    import aiohttp, aiohttp.helpers as Hh
    orig = Hh.BasicAuth

    class BA(orig):
        def __new__(cls, login, password='', encoding='latin1'): return tuple.__new__(cls, (login, password, encoding))
    Hh.BasicAuth = BA; aiohttp.BasicAuth = BA


def spoken(line, P):
    s = line.get('say', line['text'])
    for a, b in sorted(P.items(), key=lambda kv: -len(kv[0])): s = re.sub(r'\b%s\b' % re.escape(a), b, s)
    return s


async def _tts(text, mp3):
    import edge_tts
    c = edge_tts.Communicate(text, VOICE, rate=RATE, boundary='WordBoundary')
    words, buf = [], b''
    async for ch in c.stream():
        if ch['type'] == 'audio': buf += ch['data']
        elif ch['type'] == 'WordBoundary':
            words.append(dict(word=ch['text'], start=ch['offset'] / 1e7, end=(ch['offset'] + ch['duration']) / 1e7))
    if not buf or not words: raise RuntimeError('empty tts result')
    open(mp3, 'wb').write(buf); return words


def tts_line(text, d):
    key = cfg.sha('tts', VOICE, RATE, text); mp3, js = d + key + '.mp3', d + key + '.json'
    if os.path.exists(js): return mp3, json.load(open(js))
    C = None
    if os.environ.get('SLUG') and os.environ.get('NO_CACHE') != '1':
        import cachestore as C
        C.ensure()
        if 'st-tts-%s.tar' % key in C.names() and C.get('st-tts-%s.tar' % key, d): return mp3, json.load(open(js))
    proxy_patch()
    for k in range(12):
        try: w = asyncio.run(_tts(text, mp3)); break
        except Exception as e: cfg.log('tts retry', k, type(e).__name__, str(e)[:100]); time.sleep(3 + 2 * k)
    else: raise SystemExit('edge-tts failed for: ' + text)
    json.dump(w, open(js, 'w'))
    if C:
        try: C.put('st-tts-%s.tar' % key, [key + '.mp3', key + '.json'], cwd=d)
        except Exception as e: cfg.log('cache put failed (not fatal):', e)
    return mp3, w


def decode(mp3):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', mp3, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def tighten(x, words):
    """trim edges, cap internal pauses; remap word times. returns (audio, words)"""
    hop = SR // 100; e = np.array([np.sqrt((x[i:i + hop] ** 2).mean() + 1e-12) for i in range(0, len(x) - hop, hop)])
    on = 20 * np.log10(e + 1e-9) > -48
    if not on.any(): return x, words
    a = max(0, np.argmax(on) - 3); b = min(len(on), len(on) - np.argmax(on[::-1]) + 4)
    keep = np.zeros(len(on), bool); keep[a:b] = True
    i = a                                                       # cap silent runs inside the line
    while i < b:
        if not on[i]:
            j = i
            while j < b and not on[j]: j += 1
            if (j - i) / 100 > PAUSE_CAP:
                cut = (j - i) - int(PAUSE_CAP * 100); s0 = i + (j - i - cut) // 2; keep[s0:s0 + cut] = False
            i = j
        else: i += 1
    # map old 10 ms index -> new time
    newpos = np.cumsum(keep) / 100.0
    T = lambda t: float(newpos[min(len(newpos) - 1, max(0, int(t * 100)))])
    seg = np.concatenate([x[k * hop:(k + 1) * hop] for k in np.where(keep)[0]])
    w2 = [dict(w, start=T(w['start']), end=T(w['end'])) for w in words]
    return seg, w2


def caption_words(text, spoken_words, t_off):
    """caption text words (correct spelling) timed from the spoken word boundaries"""
    cw = text.split()
    sw = spoken_words
    if len(cw) == len(sw):
        return [dict(word=c, start=round(s['start'] + t_off, 3), end=round(s['end'] + t_off, 3)) for c, s in zip(cw, sw)]
    # proportional by character position across the spoken span
    L = [len(c) + 1 for c in cw]; tot = sum(L); a, b = sw[0]['start'], sw[-1]['end']; acc = 0; out = []
    for c, l in zip(cw, L):
        s = a + (b - a) * acc / tot; acc += l; e = a + (b - a) * (acc - 1) / tot
        out.append(dict(word=c, start=round(s + t_off, 3), end=round(e + t_off, 3)))
    return out


def build(J):
    V = J['vo']; P = V.get('pronounce', {}); d = cfg.work_dir() + 'tts/'; os.makedirs(d, exist_ok=True)
    t = float(V.get('start', 0.1)); parts, words, sents = [], [], []
    for i, L in enumerate(V['lines']):
        say = spoken(L, P)
        mp3, w = tts_line(say, d)
        x, w = tighten(decode(mp3), w)
        if L.get('at') is not None: t = max(t, float(L['at']))
        parts.append((t, x))
        words += [dict(cw, line=i) for cw in caption_words(L['text'], w, t)]
        sents.append(dict(i=i, text=L['text'], say=say, start=round(t, 3), end=round(t + len(x) / SR, 3)))
        g = float(L.get('gap_after', V.get('gap', 0.18))); g = min(GAP_MAX, max(GAP_MIN, g))
        t += len(x) / SR + g
    total = cfg.total_frames(J) / J['fps']
    y = np.zeros(int(round(total * SR)) + SR, np.float32)
    for t0, x in parts:
        a = int(round(t0 * SR)); y[a:a + len(x)] += x[:max(0, len(y) - a)]
    y = y[:int(round(total * SR))]
    W_ = cfg.work_dir()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', '-c:a', 'pcm_f32le', W_ + 'vo.wav'],
                   input=y.tobytes(), check=True)
    json.dump(words, open(W_ + 'words.json', 'w'), indent=0); json.dump(sents, open(W_ + 'sents.json', 'w'), indent=1)
    rep = dict(voice=VOICE, rate=RATE, vo_end=sents[-1]['end'], picture_end=round(total, 3),
               gaps=[round(b['start'] - a['end'], 3) for a, b in zip(sents, sents[1:])])
    json.dump(rep, open(W_ + 'vo_report.json', 'w'), indent=1)
    cfg.log('vo: %d lines, ends %.2fs of %.2fs; sentence gaps %s' % (len(sents), sents[-1]['end'], total, rep['gaps']))
    return sents, words


if __name__ == '__main__':
    build(cfg.load())
