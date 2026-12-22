# Footage stage: real clips and stills -> one clean 1080x1920 30 fps clip per shot (jobs/<slug>/work/shots/<id>.mp4).
#  - sources (job.json "sources"): url (+ sha256) downloaded once, kept in the content-hash cache (release cache-<slug>,
#    asset src-<hash of url>), or a file shipped in the job release (e.g. flow/F1.mp4)
#  - shots (job.json "shots"): source stock | archive | flow | still
#      video: frame-accurate trim to the exact in/out seconds, optional speed change (frames are dropped/repeated, never
#             interpolated), crop to 9:16 around a manual x-centre or the MediaPipe pose centre (smoothed crop path),
#             scale (Lanczos) to 1080x1920 at 30 fps. Muted unless the shot says "keep_audio".
#      flow:  a Google Flow clip the user makes; when the file is missing the run stops with status waiting_for_clips and
#             flow_requests.md (exact seconds + a ready-to-paste prompt per shot)
#      still: gentle camera move only (push_in, pull_out, pan_left, pan_right, drift), already moving at frame 0
#  - never any grade, tint, LUT, bloom, blur, smoke or speed ramp: the picture is the source, cropped and scaled.
# usage: footage.py            (prepare every shot; reuse cached ones)
#        footage.py --check    (only check flow assets; writes work/flow_requests.md + work/status.json)
import json, os, subprocess, sys, time, types, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

FOOTAGE_V = 'footage-2'                       # bump when the shot output changes for the same inputs
UA = 'AcrobicRenderFarm/2.0 (https://github.com/Bipan22/Acrobic; GitHub Actions)'
NO_CACHE = os.environ.get('NO_CACHE') == '1' or not os.environ.get('SLUG')


_ensured = []


def cache():
    if NO_CACHE: return None
    import cachestore
    if not _ensured: cachestore.ensure(); _ensured.append(1)
    return cachestore


# ------------------------------------------------------------------ sources
def source_path(J, name):
    S = J['sources'][name]
    if S.get('file'):
        p = cfg.job_dir() + S['file']
        if not os.path.exists(p): raise SystemExit('source %s: file %s is not in the job release' % (name, S['file']))
        return p
    d = cfg.work_dir() + 'src/'; os.makedirs(d, exist_ok=True)
    ext = os.path.splitext(S['url'].split('?')[0])[1][:6] or '.bin'
    key = 'src-%s%s' % (cfg.sha(S['url']), ext); p = d + key
    if os.path.exists(p): return p
    C = cache()
    if C and key in C.names():
        C.get(key, d); cfg.log('source', name, 'from cache')
    else:
        for k in range(6):
            try:
                r = urllib.request.Request(S['url'], headers={'User-Agent': UA})
                with urllib.request.urlopen(r, timeout=180) as resp, open(p + '.part', 'wb') as f:
                    while True:
                        b = resp.read(1 << 20)
                        if not b: break
                        f.write(b)
                os.replace(p + '.part', p); break
            except Exception as e:
                cfg.log('download retry', name, k, type(e).__name__, str(e)[:120]); time.sleep(5 * (k + 1))
        else: raise SystemExit('could not download source %s: %s' % (name, S['url']))
        cfg.log('source', name, 'downloaded %.1f MB' % (os.path.getsize(p) / 1e6))
        if C:
            import tarfile
            tmp = '/tmp/' + key
            with tarfile.open(tmp, 'w') as T: T.add(p, arcname=key)
            C.gh('release', 'upload', C.TAG, tmp, '--clobber', '-R', C.REPO, check=False); os.remove(tmp)
    if S.get('sha256'):
        got = cfg.file_sha256(p)
        if got != S['sha256']: os.remove(p); raise SystemExit('source %s: sha256 mismatch (got %s)' % (name, got))
    return p


# ------------------------------------------------------------------ flow clips
def flow_missing(J):
    return [s for s in J['shots'] if s.get('source') == 'flow' and not os.path.exists(cfg.job_dir() + s['asset'])]


def flow_requests(J, missing):
    L = ['# Google Flow clips needed - %s' % J.get('title', J['slug']), '',
         'Make each clip in Google Flow (Veo), download it, and add it to the job release at the path shown',
         '(Hark: `hark_submit.py assets %s <stage_dir>` with the file at that path), then run the job again.' % J['slug'],
         'The farm uses only the seconds listed; the rest of the ~8 s clip is ignored.', '']
    for s, f0, f1 in cfg.shot_frames(J):
        if s not in missing: continue
        fl = s.get('flow', {}); fps = J['fps']; sp = float(s.get('speed', 1.0)); a = float(s.get('use_in', 1.0)); b = a + cfg.shot_dur(s) * sp
        L += ['## Shot %s' % s['id'], '',
              '- Edit position: %.2f s to %.2f s (%.2f s on screen, frames %d-%d of the short)' % (f0 / fps, f1 / fps, (f1 - f0) / fps, f0, f1 - 1),
              '- Use seconds %.2f to %.2f of the Flow clip%s' % (a, b, '' if sp == 1 else ' (played at %gx)' % sp),
              '- Upload as: `%s`' % s['asset'], '',
              'Prompt (paste into Flow, aspect ratio 9:16):', '', '```']
        p = ('Vertical 9:16 video, photorealistic, shot on a real camera, natural light only, no colour grade. %s %s '
             'The action starts with %s and ends with %s; the key moment happens between second %.1f and second %.1f of the clip. '
             '%s Real proportions, real skin and fabric texture, steady exposure. '
             'No text, no captions, no logos, no watermark, no slow motion, no lens flare, no smoke.'
             % (fl.get('setting', ''), fl.get('subject', ''), fl.get('action_start', 'the action already under way'),
                fl.get('action_end', 'the action complete'), a, b, fl.get('camera', 'Handheld, eye level, natural framing.')))
        L += [' '.join(p.split()), '```', '']
    return '\n'.join(L) + '\n'


def check_flow(J):
    miss = flow_missing(J); W_ = cfg.work_dir()
    if miss:
        open(W_ + 'flow_requests.md', 'w').write(flow_requests(J, miss))
        json.dump(dict(status='waiting_for_clips', missing=[s['asset'] for s in miss]), open(W_ + 'status.json', 'w'))
        cfg.log('waiting_for_clips:', ', '.join(s['asset'] for s in miss))
        return False
    json.dump(dict(status='clips_ready'), open(W_ + 'status.json', 'w')); return True


# ------------------------------------------------------------------ pose (MediaPipe) subject centre
def _mp():
    # mediapipe 1.5 imports matplotlib only for its drawing helpers; we never draw, so a stub keeps the install small
    for n in ('matplotlib', 'matplotlib.pyplot'):
        if n not in sys.modules: sys.modules[n] = types.ModuleType(n)
    sys.modules['matplotlib'].pyplot = sys.modules['matplotlib.pyplot']
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    return mp, vision, BaseOptions


def pose_model():
    p = os.path.join(os.environ.get('MODELS_DIR', os.path.expanduser('~/models')), 'pose_full.task')
    if not os.path.exists(p): raise SystemExit('pose model missing: %s (setup action with models: true)' % p)
    return p


def pose_centres(frames, fps, still=False, hint=(0.5, 0.45)):
    """frames: iterable of RGB uint8 arrays -> array [n,3] (x, y, height) normalised, NaN where the subject is not found.
    Up to 3 people are detected per frame; the subject is the one that continues the track (starting nearest `hint`),
    so a judge or coach at the side never pulls the crop away."""
    mp, vision, BaseOptions = _mp()
    o = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=pose_model()),
                                     running_mode=vision.RunningMode.IMAGE if still else vision.RunningMode.VIDEO,
                                     num_poses=3, min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3, min_tracking_confidence=0.3)
    out, prev, lost = [], np.array(hint, float), 0
    err = os.dup(2); os.dup2(os.open(os.devnull, os.O_WRONLY), 2)      # MediaPipe's C++ log spam
    try:
        return _track(vision, mp, o, frames, fps, still, out, prev, lost)
    finally:
        os.dup2(err, 2); os.close(err)


def _track(vision, mp, o, frames, fps, still, out, prev, lost):
    with vision.PoseLandmarker.create_from_options(o) as L:
        for i, fr in enumerate(frames):
            im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr))
            r = L.detect(im) if still else L.detect_for_video(im, int(i * 1000 / fps))
            cands = []
            for lm in (r.pose_landmarks or []):
                P = [(q.x, q.y) for q in lm if (q.visibility or 0) > 0.3 and 0 <= q.x <= 1 and 0 <= q.y <= 1]
                if len(P) >= 4: a_ = np.array(P); cands.append((a_[:, 0].mean(), a_[:, 1].mean(), a_[:, 1].max() - a_[:, 1].min()))
            best = min(cands, key=lambda c: np.hypot(c[0] - prev[0], c[1] - prev[1]), default=None)
            if best is not None and np.hypot(best[0] - prev[0], best[1] - prev[1]) < min(0.2, 0.10 + 0.02 * lost):
                out.append(best); prev = np.array(best[:2]); lost = 0
            else:
                out.append((np.nan, np.nan, np.nan)); lost += 1
    return np.array(out, float)


def smooth_path(c, fallback, fps, sigma_s=0.35, vmax=0.5):
    """fill gaps, Gaussian-smooth (sigma ~0.35 s) and cap the pan speed (vmax = fraction of frame per second)"""
    from scipy.ndimage import gaussian_filter1d
    c = np.array(c, float); ok = np.isfinite(c)
    if ok.sum() == 0: return np.full(len(c), fallback), 0.0
    idx = np.arange(len(c)); c = np.interp(idx, idx[ok], c[ok])
    c = gaussian_filter1d(c, sigma_s * fps, mode='nearest') if len(c) > 3 else c
    lim = vmax / fps
    for i in range(1, len(c)): c[i] = c[i - 1] + np.clip(c[i] - c[i - 1], -lim, lim)
    return c, float(ok.mean())


# ------------------------------------------------------------------ video shots
def decode(src, a, b, speed, n, width=None):
    """frame-accurate: accurate input seek to `a`, exactly n output frames at 30 fps (retimed by dropping/repeating)"""
    pr = cfg.probe(src); w, h = pr['width'], pr['height']
    if width and w > width: h = int(round(h * width / w / 2) * 2); w = width
    vf = 'setpts=(PTS-STARTPTS)/%g,fps=%d:round=near,scale=%d:%d:flags=lanczos,tpad=stop_mode=clone:stop=%d,format=rgb24' % (speed, cfg.FPS, w, h, n)
    cmd = ['ffmpeg', '-v', 'error', '-ss', '%.4f' % a, '-t', '%.4f' % (b - a), '-i', src, '-an', '-vf', vf, '-frames:v', str(n), '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE); sz = w * h * 3; k = 0
    while k < n:
        buf = p.stdout.read(sz)
        if len(buf) < sz: break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3); k += 1
    p.stdout.close(); p.wait()
    if k < n: raise SystemExit('decode %s: got %d of %d frames (in=%.2f out=%.2f)' % (src, k, n, a, b))


def crop_geom(w, h, zoom):
    if w / h > 9 / 16: ch = h; cw = h * 9 / 16
    else: cw = w; ch = w * 16 / 9
    return cw / zoom, ch / zoom


def encoder(out, n):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (cfg.W, cfg.H), '-r', str(cfg.FPS),
                             '-i', '-', '-frames:v', str(n), '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '10', '-pix_fmt', 'yuv420p',
                             '-g', '30', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', out], stdin=subprocess.PIPE)


def warp(fr, x0, y0, cw, ch):
    import cv2
    s = cfg.W / cw
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(fr, M, (cfg.W, cfg.H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def make_video(J, s, src, out):
    fps = J['fps']; sp = float(s.get('speed', 1.0)); n = int(round(cfg.shot_dur(s) * fps))
    a = float(s['in'] if s.get('source') != 'flow' else s.get('use_in', 1.0)); b = a + n / fps * sp
    pr = cfg.probe(src); w, h = pr['width'], pr['height']; zoom = float(s.get('zoom', 1.0))
    cw, ch = crop_geom(w, h, zoom)
    meta = dict(id=s['id'], src=os.path.basename(src), src_size=[w, h], src_fps=round(pr['fps'], 3), trim=[round(a, 4), round(b, 4)], speed=sp,
                frames=n, zoom=zoom, crop=[round(cw, 1), round(ch, 1)])
    cx_fb = float(s['center']) if isinstance(s.get('center'), (int, float)) else float(s.get('center_fallback', 0.5))
    cy_fb = float(s.get('center_y', 0.5)); C = None
    if s.get('center', 'auto') == 'auto' and (cw < w - 1 or ch < h - 1):
        aw = min(w, 720)
        C = pose_centres(decode(src, a, b, sp, n, aw), fps, hint=tuple(s.get('subject_hint', (cx_fb, cy_fb))))
        cx, cov = smooth_path(C[:, 0], cx_fb, fps)
        cy, _ = smooth_path(C[:, 1], cy_fb, fps) if ch < h - 1 else (np.full(n, cy_fb), 0)
        meta.update(centre='pose', pose_coverage=round(cov, 3), cx=[round(float(x), 4) for x in cx[::6]])
        if cov < 0.2: cfg.log('WARNING %s: pose found in %.0f%% of frames, centre mostly from fallback %.2f' % (s['id'], cov * 100, cx_fb))
    else:
        cx = np.full(n, cx_fb); cy = np.full(n, cy_fb); meta.update(centre='manual', cx=cx_fb)
    E = encoder(out, n); subj = []
    for i, fr in enumerate(decode(src, a, b, sp, n)):
        x0 = float(np.clip(cx[i] * w - cw / 2, 0, w - cw)); y0 = float(np.clip(cy[i] * h - ch / 2, 0, h - ch))
        E.stdin.write(warp(fr, x0, y0, cw, ch).tobytes())
        if C is not None and np.isfinite(C[i, 0]):     # where the subject is on screen (output pixels), for tracked graphics
            k = cfg.W / cw; subj.append([round((C[i, 0] * w - x0) * k, 1), round((C[i, 1] * h - y0) * k, 1)])
        else: subj.append(None)
    meta['subject'] = subj
    E.stdin.close(); E.wait()
    if E.returncode: raise SystemExit('encode failed for shot ' + s['id'])
    return meta


def make_still(J, s, src, out):
    import cv2
    fps = J['fps']; n = int(round(cfg.shot_dur(s) * fps))
    im = cv2.cvtColor(cv2.imread(src, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    mv = s.get('move', 'push_in'); amt = float(s.get('amount', 0.07)); zoom = float(s.get('zoom', 1.0))
    cx0 = s.get('center', 0.5)
    if cx0 == 'auto':
        C = pose_centres([cv2.resize(im, (720, int(720 * h / w)))], fps, still=True)
        cx0 = float(C[0, 0]) if np.isfinite(C[0, 0]) else float(s.get('center_fallback', 0.5))
    cy0 = float(s.get('center_y', 0.5)); cx0 = float(cx0)
    cw0, ch0 = crop_geom(w, h, zoom)
    meta = dict(id=s['id'], src=os.path.basename(src), src_size=[w, h], move=mv, amount=amt, frames=n, centre=round(cx0, 4))
    E = encoder(out, n)
    for i in range(n):
        t = i / max(1, n - 1)
        p = 0.55 * t + 0.45 * np.sin(t * np.pi / 2)            # already moving at frame 0, settles gently
        z = {'push_in': 1 + amt * p, 'pull_out': 1 + amt * (1 - p)}.get(mv, 1 + amt * 0.5)
        dx = {'pan_left': amt * (0.5 - p), 'pan_right': amt * (p - 0.5), 'drift': amt * 0.4 * (p - 0.5)}.get(mv, 0.0)
        dy = {'drift': -amt * 0.25 * (p - 0.5)}.get(mv, 0.0)
        cw, ch = cw0 / z, ch0 / z
        x0 = float(np.clip((cx0 + dx) * w - cw / 2, 0, w - cw)); y0 = float(np.clip((cy0 + dy) * h - ch / 2, 0, h - ch))
        E.stdin.write(warp(im, x0, y0, cw, ch).tobytes())
    E.stdin.close(); E.wait()
    if E.returncode: raise SystemExit('encode failed for still ' + s['id'])
    return meta


def shot_key(J, s):
    srcs = J['sources']
    if s.get('source') == 'flow':
        p = cfg.job_dir() + s['asset']; ident = cfg.file_sha256(p)
    else:
        S = srcs[s['src']]; ident = S.get('sha256') or S.get('url') or cfg.file_sha256(cfg.job_dir() + S['file'])
    keep = {k: v for k, v in s.items() if k not in ('flow', 'credit', 'standin_credit', 'note')}
    return cfg.sha(FOOTAGE_V, ident, keep, cfg.code_hash('engine/footage.py'))


def prepare(J):
    D = cfg.work_dir() + 'shots/'; os.makedirs(D, exist_ok=True)
    C = cache(); t0 = time.time()
    sj = cfg.work_dir() + 'shots.json'; metas = json.load(open(sj)) if os.path.exists(sj) else {}
    only = [x for x in os.environ.get('ONLY', '').split(',') if x]
    for s in J['shots']:
        if only and s['id'] not in only: continue
        key = shot_key(J, s); name = 'st-shot-%s.tar' % key
        out = D + s['id'] + '.mp4'; mj = D + s['id'] + '.json'
        if os.path.exists(mj) and json.load(open(mj)).get('key') == key and os.path.exists(out):
            metas[s['id']] = json.load(open(mj)); continue
        if C and name in C.names() and 'footage' not in os.environ.get('REDO', '') and C.get(name, D) and os.path.exists(out):
            m = json.load(open(mj)); metas[s['id']] = m; cfg.log('shot', s['id'], 'from cache'); continue
        t1 = time.time()
        src = cfg.job_dir() + s['asset'] if s.get('source') == 'flow' else source_path(J, s['src'])
        m = make_still(J, s, src, out) if s.get('source') == 'still' else make_video(J, s, src, out)
        m.update(key=key, source=s.get('source'), seconds=round(time.time() - t1, 1))
        if s.get('keep_audio') and s.get('source') != 'still':
            a = float(s['in']); sp = float(s.get('speed', 1.0)); d = cfg.shot_dur(s)
            cfg.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(a), '-t', str(d * sp), '-i', src, '-vn', '-af', 'atempo=%g' % sp if sp != 1 else 'anull',
                     '-ar', '48000', '-ac', '1', '-c:a', 'pcm_f32le', D + s['id'] + '.wav'])
            m['audio'] = s['id'] + '.wav'
        json.dump(m, open(mj, 'w'), indent=0)
        nf = int(cfg.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', out]).stdout.strip())
        if nf != m['frames']: raise SystemExit('shot %s: %d frames written, %d expected' % (s['id'], nf, m['frames']))
        cfg.log('shot %s: %s %d frames in %.1fs' % (s['id'], s.get('source'), m['frames'], time.time() - t1))
        if C:
            files = [s['id'] + '.mp4', s['id'] + '.json'] + ([s['id'] + '.wav'] if m.get('audio') else [])
            try: C.put(name, files, cwd=D)
            except Exception as e: cfg.log('cache put failed (not fatal):', e)
        metas[s['id']] = m
    json.dump(metas, open(cfg.work_dir() + 'shots.json', 'w'), indent=1)
    cfg.log('footage ready: %d shots in %.1fs' % (len(metas), time.time() - t0))
    return metas


if __name__ == '__main__':
    J = cfg.load()
    ok = check_flow(J)
    if '--check' in sys.argv: sys.exit(0)
    if not ok: sys.exit(0)
    prepare(J)
