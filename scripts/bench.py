# Research benchmarks on the GitHub runner (4 vCPU, no GPU). Writes bench.json. Each test is independent; failures are
# recorded, not fatal. usage: JOB_DIR=... python scripts/bench.py OUT_DIR
import os, sys, json, time, subprocess, asyncio, traceback
import numpy as np
from PIL import Image
OUT = sys.argv[1].rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)
D = os.environ['JOB_DIR'].rstrip('/') + '/'; M = os.environ.get('MODELS_DIR', os.path.expanduser('~/models')) + '/'
R = {}
def test(name):
    def deco(fn):
        t0 = time.time()
        try: R[name] = dict(ok=True, **(fn() or {}))
        except Exception as e: R[name] = dict(ok=False, error='%s: %s' % (type(e).__name__, e), tb=traceback.format_exc()[-800:])
        R[name]['wall_s'] = round(time.time() - t0, 2); print(name, json.dumps(R[name])[:400], flush=True)
    return deco

@test('edge_tts_on_runner')
def _():
    import edge_tts
    async def go():
        c = edge_tts.Communicate('Nineteen seventy-two, Munich Olympics: seventeen-year-old Olga Korbut climbs on top of the high bar.',
                                 'en-US-AndrewMultilingualNeural', rate='-4%', boundary='WordBoundary')
        buf = b''; w = []
        async for ch in c.stream():
            if ch['type'] == 'audio': buf += ch['data']
            elif ch['type'] == 'WordBoundary': w.append((ch['text'], ch['offset'] / 1e7, (ch['offset'] + ch['duration']) / 1e7))
        open(OUT + 'tts.mp3', 'wb').write(buf); return w
    for k in range(5):
        try: w = asyncio.run(go()); break
        except Exception as e: err = e; time.sleep(3)
    else: raise err
    json.dump(w, open(OUT + 'tts_words.json', 'w'))
    return dict(version=edge_tts.__version__ if hasattr(edge_tts, '__version__') else '?', words=len(w), mp3_bytes=os.path.getsize(OUT + 'tts.mp3'))

@test('faster_whisper_align_vs_wordboundary')
def _():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faster-whisper==1.2.1', 'av<15'], check=True)
    from faster_whisper import WhisperModel
    m = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=4)
    t0 = time.time(); seg, _ = m.transcribe(OUT + 'tts.mp3', word_timestamps=True, beam_size=1); ws = [w for s in seg for w in s.words]
    t = time.time() - t0
    wb = json.load(open(OUT + 'tts_words.json'))
    n = min(len(ws), len(wb)); d = [abs(ws[i].start - wb[i][1]) for i in range(n)]
    return dict(transcribe_s=round(t, 2), whisper_words=[w.word for w in ws][:20], n_cmp=n, median_start_diff_s=round(float(np.median(d)), 3) if d else None,
                p90_start_diff_s=round(float(np.percentile(d, 90)), 3) if d else None)

@test('depth_anything_v2_small_onnx')
def _():
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    S = ort.InferenceSession(M + 'depth_anything_v2_small.onnx', so)
    im = Image.open(D + 'plates/p_bench.png').convert('RGB').resize((518, 924))
    x = ((np.asarray(im, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    S.run(None, {S.get_inputs()[0].name: x}); t0 = time.time(); d = S.run(None, {S.get_inputs()[0].name: x})[0].reshape(924, 518)
    t = time.time() - t0; d = (d - d.min()) / (d.max() - d.min() + 1e-6)
    ref = np.load(D + 'plates/d_p_bench.npy'); ref = np.array(Image.fromarray(ref).resize((518, 924))) if ref.shape != d.shape else ref
    return dict(infer_s=round(t, 2), corr_vs_shipped=round(float(np.corrcoef(d.ravel(), ref.ravel())[0, 1]), 4))

@test('realesrgan_x4v3_onnx_768x1376')
def _():
    sys.path.insert(0, 'engine'); import importlib
    sys.argv = ['x', M + 'gen_x4v3.onnx', '/tmp', '/tmp', '1536']; up = importlib.import_module('upscale')
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; up.S = ort.InferenceSession(M + 'gen_x4v3.onnx', so)
    im = np.asarray(Image.open(D + 'plates/p_bench.png').convert('RGB').resize((768, 1376), Image.LANCZOS), np.float32) / 255
    t0 = time.time(); o = up.up(im); t = time.time() - t0
    return dict(x4_s_4threads=round(t, 1), out=list(o.shape))

@test('rembg_models_on_green_sprite')
def _():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rembg[cpu]==2.0.94'], check=True)
    from rembg import remove, new_session
    sp = Image.open(D + 'sprites/coach.png').convert('RGBA'); sp.thumbnail((768, 1376))
    bg = Image.new('RGBA', sp.size, (0, 177, 64, 255)); bg.alpha_composite(sp); rgb = bg.convert('RGB')
    gt = np.asarray(sp)[..., 3] > 127; out = {}
    for name in ('u2net', 'isnet-general-use', 'birefnet-general-lite'):
        try:
            s = new_session(name); remove(rgb, session=s); t0 = time.time(); a = np.asarray(remove(rgb, session=s))[..., 3] > 127
            out[name] = dict(s=round(time.time() - t0, 2), iou=round(float((a & gt).sum() / max(1, (a | gt).sum())), 4))
        except Exception as e: out[name] = dict(error=str(e)[:200])
    # our excess-green keyer on the same composite
    sys.path.insert(0, 'engine'); A = np.asarray(rgb, np.float32); r, g, b = A[..., 0], A[..., 1], A[..., 2]
    t0 = time.time(); ex = g - np.maximum(r, b); a = ex < 20; out['greenkey'] = dict(s=round(time.time() - t0, 3), iou=round(float((a & gt).sum() / max(1, (a | gt).sum())), 4))
    return out

@test('pyloudnorm_vs_ffmpeg_ebur128')
def _():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyloudnorm==0.2.0'], check=True)
    import pyloudnorm as pyln
    wav = D + 'vo_full.wav'
    x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', wav, '-ac', '2', '-ar', '48000', '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).reshape(-1, 2)
    t0 = time.time(); L = pyln.Meter(48000).integrated_loudness(x); t1 = time.time() - t0
    e = subprocess.run(['ffmpeg', '-hide_banner', '-i', wav, '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True).stderr
    import re; I = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', e)[-1])
    return dict(pyloudnorm_lufs=round(L, 2), ffmpeg_lufs=I, pyloudnorm_s=round(t1, 2))

@test('pipe_ffmpeg_subprocess_vs_pyav')
def _():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'av==19.1.0'], check=False)
    fr = (np.random.default_rng(1).random((1920, 1080, 3)) * 255).astype(np.uint8); n = 60
    t0 = time.time()
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', '30', '-i', '-', '-c:v', 'libx264',
                          '-preset', 'veryfast', '-crf', '6', '-pix_fmt', 'yuv444p', '-threads', '1', '/tmp/a.mp4'], stdin=subprocess.PIPE)
    for _ in range(n): p.stdin.write(fr.tobytes())
    p.stdin.close(); p.wait(); ta = time.time() - t0
    try:
        import av
        t0 = time.time(); c = av.open('/tmp/b.mp4', 'w'); s = c.add_stream('libx264', rate=30); s.width, s.height, s.pix_fmt = 1080, 1920, 'yuv444p'
        s.options = {'crf': '6', 'preset': 'veryfast', 'threads': '1'}
        for _ in range(n):
            for pk in s.encode(av.VideoFrame.from_ndarray(fr, format='rgb24')): c.mux(pk)
        for pk in s.encode(): c.mux(pk)
        c.close(); tb = time.time() - t0
    except Exception as e: tb = str(e)[:100]
    return dict(subprocess_pipe_s=round(ta, 2), pyav_s=tb if isinstance(tb, str) else round(tb, 2), frames=n, note='noise frames = worst case')

json.dump(R, open(OUT + 'bench.json', 'w'), indent=1)
print('BENCH DONE')
