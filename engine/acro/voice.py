"""Voice-over first: script -> narration -> exact word times -> the picture is cut to the words.

script.txt in the job folder: one spoken line per line. A blank line is a paragraph break (longer pause).
'# ...' lines are notes. '[pause 0.8]' at the end of a line sets the pause after it.

Each line is synthesised on its own (Kokoro-82M ONNX, Apache-2.0, runs on CPU ~5x real time) and cached by
(text, voice, speed, model), so editing one line re-voices only that line. faster-whisper (MIT) then listens
to every line, which gives word start/end times and a pronunciation check: if what it hears does not match
the script, the run says which words differ."""
import hashlib, json, os, re, difflib, time
import numpy as np

MODEL_URLS = {
    'kokoro-v1.0.onnx': 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx',
    'voices-v1.0.bin': 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin',
}
SR = 24000
DEFAULT = {'voice': 'am_michael', 'speed': 1.0, 'lang': 'en-us', 'lead_in': 0.25, 'gap': 0.22, 'para_gap': 0.55,
           'tail': 0.6, 'whisper': 'small.en', 'min_match': 0.85}


def parse_script(path):
    lines, para = [], False
    for raw in open(path, encoding='utf-8').read().splitlines():
        s = raw.strip()
        if not s: para = True; continue
        if s.startswith('#'): continue
        m = re.search(r'\[pause\s+([\d.]+)\]\s*$', s)
        pause = float(m.group(1)) if m else None
        s = re.sub(r'\[pause\s+[\d.]+\]\s*$', '', s).strip()
        lines.append({'text': s, 'pause': pause, 'para_before': para and bool(lines)}); para = False
    return lines


def _norm(w):
    return re.sub(r'[^a-z0-9]', '', w.lower())


def _trim(a, thr=0.004, keep=0.04):
    idx = np.where(np.abs(a) > thr)[0]
    if not len(idx): return a
    k = int(keep * SR)
    return a[max(0, idx[0] - k): min(len(a), idx[-1] + k)]


def ensure_models(model_dir):
    import urllib.request
    os.makedirs(model_dir, exist_ok=True)
    for f, u in MODEL_URLS.items():
        p = os.path.join(model_dir, f)
        if not os.path.exists(p):
            urllib.request.urlretrieve(u, p + '.part'); os.replace(p + '.part', p)
    return os.path.join(model_dir, 'kokoro-v1.0.onnx'), os.path.join(model_dir, 'voices-v1.0.bin')


def line_key(text, v):
    return hashlib.blake2b(json.dumps([text, v['voice'], v['speed'], v['lang'], 'kokoro-v1.0', v['whisper']]).encode(),
                           digest_size=10).hexdigest()


def build(job_dir, vcfg, cache_dir, model_dir, out_dir):
    import soundfile as sf
    from scipy.signal import resample_poly
    v = dict(DEFAULT); v.update(vcfg or {})
    lines = parse_script(os.path.join(job_dir, 'script.txt'))
    os.makedirs(cache_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
    todo = [(i, l) for i, l in enumerate(lines) if not os.path.exists(os.path.join(cache_dir, line_key(l['text'], v) + '.json'))]
    t0 = time.time()
    if todo:
        from kokoro_onnx import Kokoro
        from faster_whisper import WhisperModel
        km = Kokoro(*ensure_models(model_dir))
        wm = WhisperModel(v['whisper'], device='cpu', compute_type='int8', download_root=os.path.join(model_dir, 'whisper'))
        for i, l in todo:
            a, sr = km.create(l['text'], voice=v['voice'], speed=v['speed'], lang=v['lang'])
            assert sr == SR
            a = _trim(np.asarray(a, np.float32))
            segs, _ = wm.transcribe(resample_poly(a, 2, 3).astype(np.float32), word_timestamps=True, language='en',
                                    beam_size=5, condition_on_previous_text=False)
            heard = [{'w': w.word.strip(), 's': float(w.start), 'e': float(w.end)} for s in segs for w in s.words]
            k = line_key(l['text'], v)
            sf.write(os.path.join(cache_dir, k + '.flac'), a, SR)
            json.dump({'heard': heard, 'dur': len(a) / SR}, open(os.path.join(cache_dir, k + '.json'), 'w'))
    # lay the lines on one timeline and map heard words back onto the script's words
    t = v['lead_in']; track = []; report = []; out_lines = []
    for i, l in enumerate(lines):
        if l['para_before']: t += v['para_gap'] - v['gap']
        k = line_key(l['text'], v)
        a, _ = sf.read(os.path.join(cache_dir, k + '.flac'), dtype='float32')
        meta = json.load(open(os.path.join(cache_dir, k + '.json')))
        words = l['text'].split()
        sw = [_norm(w) for w in words]; hw = [_norm(h['w']) for h in meta['heard']]
        sm = difflib.SequenceMatcher(a=sw, b=hw, autojunk=False)
        times = [None] * len(words)
        for blk in sm.get_matching_blocks():
            for q in range(blk.size):
                h = meta['heard'][blk.b + q]; times[blk.a + q] = (h['s'], h['e'])
        # fill words whisper wrote differently (numbers, names) by interpolating between neighbours
        known = [j for j, x in enumerate(times) if x]
        for j in range(len(words)):
            if times[j] is None:
                prev = max([q for q in known if q < j], default=None); nxt = min([q for q in known if q > j], default=None)
                s0 = times[prev][1] if prev is not None else 0.0
                s1 = times[nxt][0] if nxt is not None else meta['dur']
                lo = prev if prev is not None else -1; hi = nxt if nxt is not None else len(words)
                f0 = (j - lo) / (hi - lo); f1 = (j - lo + 1) / (hi - lo)
                times[j] = (s0 + (s1 - s0) * f0 - 0.0, s0 + (s1 - s0) * f1)
        ratio = sm.ratio()
        if ratio < v['min_match']:
            report.append({'line': i + 1, 'script': l['text'], 'heard': ' '.join(h['w'] for h in meta['heard']),
                           'match': round(ratio, 2)})
        out_lines.append({'i': i, 'text': l['text'], 'start': round(t, 3), 'end': round(t + meta['dur'], 3),
                          'words': [{'w': w, 'start': round(t + s, 3), 'end': round(t + e, 3)} for w, (s, e) in zip(words, times)]})
        track.append((t, a))
        t += meta['dur'] + (l['pause'] if l['pause'] is not None else v['gap'])
    dur = t - v['gap'] + v['tail']
    vo = np.zeros(int(dur * SR) + 1, np.float32)
    for s, a in track:
        i0 = int(round(s * SR)); vo[i0:i0 + len(a)] += a
    sf.write(os.path.join(out_dir, 'vo.wav'), vo, SR)
    timing = {'duration': round(dur, 3), 'voice': v, 'lines': out_lines, 'mismatches': report}
    json.dump(timing, open(os.path.join(out_dir, 'timings.json'), 'w'), indent=1)
    print(f'voice: {len(lines)} lines ({len(todo)} new) -> {dur:.2f}s of narration in {time.time() - t0:.1f}s')
    for r in report:
        print(f"PRONUNCIATION CHECK line {r['line']} match {r['match']}: script='{r['script']}' heard='{r['heard']}'")
    return timing


def estimate(script_path, wps=2.85, gap=0.45):
    t, lines = 0.15, []
    for i, l in enumerate(parse_script(script_path)):
        text = l['text']; words = []
        for w in text.split():
            d = max(0.16, 0.055 * len(w.strip('.,?!')) + 0.1) * (2.85 / wps)
            words.append({'w': w, 'start': round(t, 3), 'end': round(t + d * 0.9, 3)}); t += d
            if w[-1] in ',;': t += 0.18
        lines.append({'i': i, 'text': text, 'start': words[0]['start'], 'end': words[-1]['end'], 'words': words})
        t += l['pause'] if l['pause'] is not None else (gap * 1.6 if l.get('para_before') else gap)
    return {'duration': round(t, 2), 'lines': lines, 'mismatches': [], 'estimated': True}


class Timing:
    """What a scene uses: T = Timing(job_dir); T.line(3).start; T.word('Munch').start; T.duration."""
    def __init__(self, job_dir):
        p = os.path.join(job_dir, 'voice', 'timings.json')
        self.ok = os.path.exists(p)
        self.estimated = False
        self.d = json.load(open(p)) if self.ok else {'duration': 0, 'lines': []}
        if not self.ok and os.path.exists(os.path.join(job_dir, 'script.txt')):
            # no narration yet (local preview): estimate word times from the script so the cut still works
            self.d = estimate(os.path.join(job_dir, 'script.txt')); self.ok = self.estimated = True
        self.duration = self.d['duration']

    class _W:
        def __init__(self, d): self.start, self.end, self.text = d['start'], d['end'], d.get('w', d.get('text'))

    def line(self, i):
        return self._W(self.d['lines'][i])

    def word(self, w, nth=1, after=0.0):
        n = 0
        for l in self.d['lines']:
            for x in l['words']:
                if x['start'] >= after and _norm(x['w']) == _norm(w):
                    n += 1
                    if n == nth: return self._W(x)
        raise KeyError(f'word {w!r} #{nth} not in narration')
