"""Voice: edge-tts (en-US-AndrewNeural, lolly's chosen voice) line by line, word timestamps from the
synthesiser's WordBoundary events, then an independent check by faster-whisper (word timestamps on the real
audio, aligned to the KNOWN script with number normalisation, audit T1).

Output: vo.wav (48 kHz mono float) + words.json {'words': [{w, s, e}], 'duration_s', 'check': {...}}.
There is exactly one timed entry per written script word (the index space of w:N anchors). A word the
synthesiser did not report fails the job (no silent interpolation, audit T2).
"""
from __future__ import annotations

import asyncio
import difflib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from . import numwords as NW
from .validate import clean_word

SR = 48000
FF = os.environ.get('FFMPEG', 'ffmpeg')


async def _tts(text, voice, rate):
    import edge_tts
    c = edge_tts.Communicate(text, voice, rate=rate, boundary='WordBoundary')
    words, audio = [], bytearray()
    async for ch in c.stream():
        if ch['type'] == 'audio':
            audio += ch['data']
        elif ch['type'] == 'WordBoundary':
            s = ch['offset'] / 1e7
            d = ch['duration'] / 1e7
            words.append({'w': ch['text'], 's': s, 'e': s + d})
    return words, bytes(audio)


def tts_line(text, voice, rate, retries=4):
    last = None
    for k in range(retries):
        try:
            w, a = asyncio.run(asyncio.wait_for(_tts(text, voice, rate), timeout=90))
            if a and w:
                return w, a
            last = RuntimeError('empty audio or no word boundaries')
        except Exception as ex:   # noqa: BLE001  (network: retry, then fail loudly)
            last = ex
    raise RuntimeError(f'edge-tts failed for line {text!r}: {last}')


def decode_mp3(mp3: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix='.mp3') as f:
        f.write(mp3)
        f.flush()
        raw = subprocess.run([FF, '-v', 'error', '-i', f.name, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                             capture_output=True, check=True, timeout=120).stdout
    return np.frombuffer(raw, np.float32).copy()


def map_boundaries(written: list[str], bounds: list[dict], line: str) -> list[dict]:
    """Map synthesiser word boundaries onto the written words of one line (punctuation is not a word;
    numbers may be split or merged by the synthesiser). Every written word must get a time."""
    wt = [clean_word(w) for w in written]
    bt = [clean_word(b['w']) for b in bounds]
    sm = difflib.SequenceMatcher(a=wt, b=bt, autojunk=False)
    out: list = [None] * len(written)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for k in range(i2 - i1):
                b = bounds[j1 + k]
                out[i1 + k] = (b['s'], b['e'])
        elif tag == 'replace' and j2 > j1:
            # e.g. '1893' vs 'eighteen ninety three': share the span of the replaced boundaries
            s, e = bounds[j1]['s'], bounds[j2 - 1]['e']
            n = i2 - i1
            for k in range(n):
                out[i1 + k] = (s + (e - s) * k / n, s + (e - s) * (k + 1) / n)
    missing = [written[i] for i, x in enumerate(out) if x is None]
    if missing:
        raise RuntimeError(f'no timestamp for {missing} in line {line!r} (synthesiser boundaries: {[b["w"] for b in bounds]})')
    return [{'w': w, 's': round(s, 4), 'e': round(e, 4)} for w, (s, e) in zip(written, out)]


def synth(voice_cfg: dict, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    lines = voice_cfg['lines']
    gaps = voice_cfg.get('gap_s', 0.35)
    gaps = gaps if isinstance(gaps, list) else [gaps] * max(0, len(lines) - 1)
    t = float(voice_cfg.get('lead_s', 0.0))
    chunks, words = [], []
    if t > 0:
        chunks.append(np.zeros(int(round(t * SR)), np.float32))
    for i, line in enumerate(lines):
        bounds, mp3 = tts_line(line, voice_cfg['voice'], voice_cfg['rate'])
        audio = decode_mp3(mp3)
        for w in map_boundaries(line.split(), bounds, line):
            words.append({'w': w['w'], 's': round(t + w['s'], 4), 'e': round(t + w['e'], 4), 'line': i})
        chunks.append(audio)
        t += len(audio) / SR
        if i < len(lines) - 1:
            g = float(gaps[i])
            chunks.append(np.zeros(int(round(g * SR)), np.float32))
            t += g
    tail = float(voice_cfg.get('tail_s', 0.6))
    chunks.append(np.zeros(int(round(tail * SR)), np.float32))
    vo = np.concatenate(chunks)
    import soundfile as sf
    sf.write(os.path.join(out_dir, 'vo.wav'), vo, SR, subtype='FLOAT')
    res = {'words': words, 'duration_s': round(len(vo) / SR, 4), 'voice': voice_cfg['voice'], 'rate': voice_cfg['rate']}
    json.dump(res, open(os.path.join(out_dir, 'words.json'), 'w'), indent=1)
    return res


def whisper_check(vo_path: str, words: list[dict], model: str = 'small.en', max_median_s: float = 0.12,
                  min_coverage: float = 0.85) -> dict:
    """Independent check of the synthesiser's word times: faster-whisper word timestamps on the real audio,
    aligned to the known script (numbers normalised both ways). Fails if too few words align or if the
    times disagree (text would then not land on the spoken word)."""
    import soundfile as sf
    from faster_whisper import WhisperModel
    audio, sr = sf.read(vo_path, dtype='float32')
    if sr != 16000:
        from scipy.signal import resample_poly
        audio = resample_poly(audio, 1, sr // 16000).astype(np.float32)   # 48k -> 16k
    m = WhisperModel(model, device='cpu', compute_type='int8',
                     download_root=os.environ.get('ACRO5_MODELS', os.path.expanduser('~/.cache/acro5-models')))
    segs, _ = m.transcribe(audio, language='en', word_timestamps=True, beam_size=5, vad_filter=False)
    heard = [{'w': x.word, 's': x.start, 'e': x.end} for s in segs for x in (s.words or [])]

    def toks(ws):
        out = []
        for i, w in enumerate(ws):
            for tk in NW.norm_tokens([clean_word(w['w'])]):
                if tk:
                    out.append((tk, i))
        return out
    a, b = toks(words), toks(heard)
    sm = difflib.SequenceMatcher(a=[x[0] for x in a], b=[x[0] for x in b], autojunk=False)
    deltas, matched = [], set()
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            wi, hi = a[blk.a + k][1], b[blk.b + k][1]
            if wi in matched:
                continue
            matched.add(wi)
            deltas.append(heard[hi]['s'] - words[wi]['s'])
    cov = len(matched) / max(len(words), 1)
    med = float(np.median(np.abs(deltas))) if deltas else 9.9
    res = {'model': model, 'heard_words': len(heard), 'aligned': len(matched), 'coverage': round(cov, 3),
           'median_abs_delta_s': round(med, 3), 'p90_abs_delta_s': round(float(np.percentile(np.abs(deltas), 90)), 3) if deltas else None,
           'transcript': ' '.join(h['w'].strip() for h in heard)}
    res['ok'] = cov >= min_coverage and med <= max_median_s
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('--out', required=True)
    ap.add_argument('--check-model', default='small.en')
    ap.add_argument('--no-check', action='store_true')
    a = ap.parse_args(argv)
    plan = json.load(open(a.plan))
    res = synth(plan['voice'], a.out)
    print(f"voice: {len(res['words'])} words, {res['duration_s']} s")
    if not a.no_check:
        chk = whisper_check(os.path.join(a.out, 'vo.wav'), res['words'], a.check_model)
        res['check'] = chk
        json.dump(res, open(os.path.join(a.out, 'words.json'), 'w'), indent=1)
        print(json.dumps(chk, indent=1))
        if not chk['ok']:
            msg = f"word-timing check failed: coverage {chk['coverage']}, median |delta| {chk['median_abs_delta_s']} s"
            print(('::error title=voice::' if os.environ.get('GITHUB_ACTIONS') else '') + msg)
            sys.exit(1)


if __name__ == '__main__':
    main()
