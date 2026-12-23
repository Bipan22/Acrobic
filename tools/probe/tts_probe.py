import time, os, json, urllib.request, soundfile as sf
from kokoro_onnx import Kokoro
os.makedirs('out', exist_ok=True)
TEXT = ("In 1893, a man named Edvard Munch painted a scream so loud you can almost hear it. "
        "But hidden in the corner of the canvas is a tiny pencil note. And for over a century, nobody knew who wrote it.")
for f, u in [('/tmp/k.onnx', 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx'),
             ('/tmp/v.bin', 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin')]:
    urllib.request.urlretrieve(u, f)
k = Kokoro('/tmp/k.onnx', '/tmp/v.bin')
print('voices', len(k.get_voices()), k.get_voices()[:60])
res = {}
for voice, lang in [('am_michael', 'en-us'), ('am_fenrir', 'en-us'), ('am_onyx', 'en-us'), ('af_heart', 'en-us'), ('bm_george', 'en-gb'), ('bm_fable', 'en-gb')]:
    t = time.time(); a, sr = k.create(TEXT, voice=voice, speed=1.0, lang=lang); el = time.time() - t
    sf.write(f'out/{voice}.wav', a, sr)
    res[voice] = {'seconds': round(len(a) / sr, 2), 'synth_s': round(el, 2), 'x_realtime': round(len(a) / sr / el, 2)}
    print(voice, res[voice])
from faster_whisper import WhisperModel
for size in ['base.en', 'small.en']:
    m = WhisperModel(size, device='cpu', compute_type='int8')
    import numpy as np
    from scipy.signal import resample_poly
    wav, sr0 = sf.read('out/am_michael.wav', dtype='float32')
    wav16 = resample_poly(wav, 2, 3).astype(np.float32)  # 24k -> 16k
    t = time.time(); segs, _ = m.transcribe(wav16, word_timestamps=True, language='en')
    ww = [[w.word.strip(), round(w.start, 3), round(w.end, 3)] for s in segs for w in s.words]
    print('whisper', size, round(time.time() - t, 1), 's', len(ww), 'words:', ' '.join(w[0] for w in ww))
    print('  first words', ww[:8])
json.dump({'tts': res, 'whisper_words': ww}, open('out/timings.json', 'w'), indent=1)
