import time, os, json, numpy as np, soundfile as sf
from kokoro import KPipeline
os.makedirs('out', exist_ok=True)
TEXT = ("In 1893, a man named Edvard Munch painted a scream so loud you can almost hear it. "
        "But hidden in the corner of the canvas is a tiny pencil note. And for over a century, nobody knew who wrote it.")
pipe = KPipeline(lang_code='a')
res = {}
for voice in ['am_michael', 'am_fenrir', 'af_heart', 'bm_george', 'am_puck']:
    lang = 'b' if voice.startswith('b') else 'a'
    p = pipe if lang == 'a' else KPipeline(lang_code='b')
    t = time.time(); audio = []; words = []; off = 0.0
    for r in p(TEXT, voice=voice, speed=1.0):
        a = r.audio.numpy() if hasattr(r.audio, 'numpy') else np.asarray(r.audio)
        for tok in (r.tokens or []):
            if getattr(tok, 'start_ts', None) is not None:
                words.append([tok.text, round(off + tok.start_ts, 3), round(off + (tok.end_ts or tok.start_ts), 3)])
        audio.append(a); off += len(a) / 24000
    a = np.concatenate(audio); el = time.time() - t
    sf.write(f'out/{voice}.wav', a, 24000)
    res[voice] = {'seconds': round(len(a) / 24000, 2), 'synth_s': round(el, 2), 'x_realtime': round(len(a) / 24000 / el, 2), 'words': words}
    print(voice, res[voice]['seconds'], 's audio in', res[voice]['synth_s'], 's ->', res[voice]['x_realtime'], 'x realtime; word stamps', len(words))
from faster_whisper import WhisperModel
m = WhisperModel('base.en', device='cpu', compute_type='int8')
t = time.time(); segs, _ = m.transcribe('out/am_michael.wav', word_timestamps=True)
ww = [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for s in segs for w in s.words]
print('whisper align', round(time.time() - t, 1), 's', len(ww), 'words')
k = res['am_michael']['words']
for a, b in list(zip(k, ww))[:12]: print('kokoro', a, '| whisper', b)
json.dump({'kokoro': res, 'whisper': ww}, open('out/timings.json', 'w'), indent=1)
