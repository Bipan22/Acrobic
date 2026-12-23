"""Acrobic engine CLI.
  plan      estimate every frame's cost (no rendering), cut the timeline into small chunks and
            spread them with longest-processing-time-first so every runner finishes together.
  work      render this runner's chunks on all its cores, encode each chunk, log measured times.
  assemble  join chunks in order, final encode, sound design mix, contact sheet, learn costs.
  preview   render chosen frames to PNG (local check, any scale)."""
import argparse, importlib.util, json, math, os, subprocess, sys, time
import numpy as np

try:
    import imageio_ffmpeg
    FF = os.environ.get('FFMPEG') or imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FF = os.environ.get('FFMPEG', 'ffmpeg')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CALIB = os.path.join(ROOT, 'engine', 'calib.json')
DEFAULT_CALIB = {'c0': 0.006, 'c_px': 7e-9, 'c_blur': 9e-9, 'c_frame': 1.4e-8, 'c_enc': 0.004, 'setup_s': 45,
                 'runs': 0}


def load_job(job):
    path = os.path.join(job, 'scene.py')
    spec = importlib.util.spec_from_file_location('scene', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    from . import config
    cfg = config.load(os.path.abspath(job))
    film = m.build(os.path.abspath(job), cfg)
    film.cfg = cfg; film.features = cfg['features']
    return m, film


def calib():
    if os.path.exists(CALIB):
        c = dict(DEFAULT_CALIB); c.update(json.load(open(CALIB))); return c
    return dict(DEFAULT_CALIB)


def features(R, i):
    """Cheap per-frame features from geometry only (no pixels drawn)."""
    from .film import layer_quad
    from .render import Glow
    import cv2
    f = R.film; t = i / f.fps
    px = blur = 0.0
    for L in f.layers:
        if not (L.start <= t < L.end) or isinstance(L, Glow): continue
        p = L.props(t)
        if p['opacity'] <= 0.002: continue
        q, d, _ = layer_quad(L, t, R._cam(t), (R.ow, R.oh))
        x0, y0 = np.clip(q.min(0), 0, [R.ow, R.oh]); x1, y1 = np.clip(q.max(0), 0, [R.ow, R.oh])
        a = max(0.0, (x1 - x0) * (y1 - y0))
        n = R.sample_count(L, t, R._cam)
        px += a * n
        cam = R._cam(t)
        if p['blur'] > 0.4 or (L.dof and cam['aperture'] > 0): blur += a
    return np.array([1.0, px, blur, R.ow * R.oh, 1.0])


def cost(c, fv):
    return c['c0'] * fv[0] + c['c_px'] * fv[1] + c['c_blur'] * fv[2] + c['c_frame'] * fv[3] + c['c_enc'] * fv[4]


def safe_zone_violations(film, R):
    from .film import layer_quad
    from .config import SAFE_ZONE as Z
    out, seen = [], set()
    for i in range(0, film.frames, 3):
        t = i / film.fps
        for L in film.layers:
            if getattr(L, 'role', '') != 'text' or not (L.start <= t < L.end) or L.name in seen: continue
            if L.props(t)['opacity'] < 0.5: continue
            q, _, _ = layer_quad(L, t, R._cam(t), (R.ow, R.oh))
            im, _ = L.image(t)
            a = im[..., 3]
            ys, xs = np.where(a > 0.1)
            if not len(xs): continue
            h, w = a.shape
            u0, u1, v0, v1 = xs.min() / w, xs.max() / w, ys.min() / h, ys.max() / h
            P = lambda u, v: (q[0] * (1 - u) * (1 - v) + q[1] * u * (1 - v) + q[2] * u * v + q[3] * (1 - u) * v)
            pts = np.array([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)]) * (1080 / R.ow)
            if pts[:, 0].min() < Z['x0'] or pts[:, 0].max() > Z['x1'] or pts[:, 1].min() < Z['y0'] or pts[:, 1].max() > Z['y1']:
                # only flag once the text has settled (moving through the edge during a transition is fine)
                p0 = L.props(t); p1 = L.props(t + 0.2)
                if abs(p0['x'] - p1['x']) + abs(p0['y'] - p1['y']) < 2 and sum(abs(R._cam(t)[k] - R._cam(t + 0.2)[k]) for k in ('x', 'y', 'z')) < 5:
                    out.append(f'{L.name} at {t:.2f}s box x {pts[:, 0].min():.0f}-{pts[:, 0].max():.0f} y {pts[:, 1].min():.0f}-{pts[:, 1].max():.0f}')
                    seen.add(L.name)
    return out


def cmd_plan(a):
    from .render import Renderer
    m, film = load_job(a.job)
    R = Renderer(film, float(os.environ.get('ACRO_SCALE', '1')))
    c = calib()
    N = film.frames
    fv = np.array([features(R, i) for i in range(N)])
    fc = np.array([cost(c, v) for v in fv])
    K = a.chunk
    total = float(fc.sum())
    procs = 4
    # enough runners that each core has >= a.min_work seconds; never more than the cap
    W = int(max(1, min(a.max_workers, math.ceil(total / (procs * a.min_work)))))
    # adaptive chunks: at most K frames, and no chunk heavier than ~1/4 of one core's share, so a heavy
    # shot is cut into single frames and spread over every core of every runner
    target = max(total / (W * procs * 4), 1e-6)
    chunks, s0, acc = [], 0, 0.0
    for i in range(N):
        if i > s0 and (i - s0 >= K or acc + fc[i] > target):
            chunks.append((s0, i)); s0, acc = i, 0.0
        acc += fc[i]
    chunks.append((s0, N))
    cc = [float(fc[s:e].sum()) for s, e in chunks]
    loads = [0.0] * W; assign = [[] for _ in range(W)]
    for idx in sorted(range(len(chunks)), key=lambda j: -cc[j]):  # LPT
        w = min(range(W), key=lambda k: loads[k])
        assign[w].append(idx); loads[w] += cc[idx]
    plan = {'job': a.job, 'frames': N, 'fps': film.fps, 'size': list(film.size), 'chunk': K, 'chunks': chunks,
            'chunk_cost': cc, 'workers': W, 'assign': [sorted(x) for x in assign], 'pred_load': loads,
            'pred_total_cpu_s': total, 'calib': c}
    if film.features.get('safe_zone_check'):
        bad = safe_zone_violations(film, R)
        if bad:
            for b in bad[:12]: print('SAFE-ZONE', b)
            raise SystemExit(f'{len(bad)} text layers leave the Shorts safe zone (see SAFE-ZONE lines)')
    json.dump(plan, open(a.out, 'w'))
    np.save(a.out.replace('.json', '_features.npy'), fv)
    heavy = sorted(range(len(cc)), key=lambda j: -cc[j])[:3]
    print(f'frames={N} chunks={len(chunks)} workers={W} pred_cpu={total:.1f}s '
          f'pred_per_runner={max(loads):.1f}/{min(loads):.1f}s (max/min, before /{procs} cores) '
          f'heaviest_chunks={[(chunks[j], round(cc[j], 2)) for j in heavy]}')
    if a.matrix:
        with open(os.environ.get('GITHUB_OUTPUT', '/dev/null'), 'a') as g:
            g.write('matrix=' + json.dumps({'worker': list(range(W))}) + '\n')


def _render_chunks(args):
    job, idxs, plan_path, outdir = args
    from .render import Renderer
    plan = json.load(open(plan_path))
    _, film = load_job(job)
    R = Renderer(film, float(os.environ.get('ACRO_SCALE', '1')))
    log = []
    for idx in idxs:
        s, e = plan['chunks'][idx]
        t0 = time.time()
        p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                              f'{R.ow}x{R.oh}', '-r', str(film.fps), '-i', '-', '-c:v', 'libx264', '-preset',
                              'ultrafast', '-crf', '10', '-g', str(plan['chunk']), '-pix_fmt', 'yuv420p',
                              '-threads', '1', os.path.join(outdir, f'c{idx:05d}.mkv')], stdin=subprocess.PIPE)
        for i in range(s, e):
            p.stdin.write(R.frame(i).tobytes())
        p.stdin.close(); p.wait()
        if p.returncode: raise SystemExit(f'encode failed chunk {idx}')
        log.append({'chunk': idx, 'frames': e - s, 'seconds': time.time() - t0})
    return log


def cmd_work(a):
    from multiprocessing import Pool
    plan = json.load(open(a.plan))
    mine = plan['assign'][a.worker]
    os.makedirs(a.out, exist_ok=True)
    procs = a.procs or os.cpu_count() or 2
    # LPT again inside the runner, across its cores
    cc = plan['chunk_cost']; loads = [0.0] * procs; parts = [[] for _ in range(procs)]
    for idx in sorted(mine, key=lambda j: -cc[j]):
        k = min(range(procs), key=lambda q: loads[q]); parts[k].append(idx); loads[k] += cc[idx]
    t0 = time.time()
    with Pool(procs) as pool:
        logs = pool.map(_render_chunks, [(a.job, sorted(p), a.plan, a.out) for p in parts if p])
    flat = [x for l in logs for x in l]
    json.dump({'worker': a.worker, 'wall_s': time.time() - t0, 'procs': procs, 'chunks': flat},
              open(os.path.join(a.out, f'timing_{a.worker:02d}.json'), 'w'))
    print(f'worker {a.worker}: {len(mine)} chunks, {sum(x["frames"] for x in flat)} frames, '
          f'wall {time.time() - t0:.1f}s on {procs} procs')


def auto_cues(film, R):
    """Whooshes where the camera or a layer moves fastest (peaks of measured screen speed)."""
    from .film import layer_quad
    from .render import Glow
    N = film.frames; sp = np.zeros(N)
    for i in range(1, N):
        t0, t1 = (i - 1) / film.fps, i / film.fps
        best = 0.0
        for L in film.layers:
            if isinstance(L, Glow) or not (L.start <= t1 < L.end) or not L.mblur: continue
            a, _, _ = layer_quad(L, t0, R._cam(t0), (R.ow, R.oh)); b, _, _ = layer_quad(L, t1, R._cam(t1), (R.ow, R.oh))
            best = max(best, float(np.max(np.linalg.norm(a - b, axis=1))))
        sp[i] = best
    cues = []
    thr = 28.0 * R.ow / 1080
    i = 1
    while i < N - 1:
        if sp[i] > thr and sp[i] >= sp[i - 1] and sp[i] >= sp[i + 1]:
            strength = float(min(1.0, sp[i] / (thr * 4)))
            cues.append(((i / film.fps) - 0.33, 'whoosh', {'dur': 0.6, 'strength': 0.55 + 0.45 * strength}))
            i += int(film.fps * 0.4)
        i += 1
    return cues, sp


def cmd_assemble(a):
    from .render import Renderer
    from . import sfx
    plan = json.load(open(a.plan))
    m, film = load_job(a.job)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    files = [os.path.join(a.chunks, f'c{i:05d}.mkv') for i in range(len(plan['chunks']))]
    miss = [f for f in files if not os.path.exists(f)]
    if miss: raise SystemExit(f'missing chunks: {miss[:5]}')
    R = Renderer(film, float(os.environ.get('ACRO_SCALE', '1')))
    F = film.features
    cues = auto_cues(film, R)[0] if (F.get('sfx') and F.get('auto_whoosh')) else []
    if F.get('sfx'):
        cues += [c for c in film.cues if F.get('ticks') or c[1] != 'tick']
    wav = a.out + '.wav'
    sfx.write_wav(wav, sfx.mix(film.duration, cues, tone=F.get('room_tone', True)))
    af = []
    if F.get('loudness_target') and cues:
        m = subprocess.run([FF, '-hide_banner', '-i', wav, '-af', 'loudnorm=I=-14:TP=-1:LRA=11:print_format=json',
                            '-f', 'null', '-'], capture_output=True, text=True).stderr
        js = json.loads(m[m.rindex('{'):m.rindex('}') + 1])
        af = ['-af', 'loudnorm=I=-14:TP=-1:LRA=11:measured_I={input_i}:measured_TP={input_tp}:measured_LRA={input_lra}:'
                     'measured_thresh={input_thresh}:offset={target_offset}:linear=true'.format(**js)]
    t0 = time.time()
    # join at the raw-frame level: exact frame count, no container timestamp rounding between chunks
    fb = R.ow * R.oh * 3
    enc = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{R.ow}x{R.oh}',
                            '-r', str(film.fps), '-i', '-', '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264',
                            '-preset', 'veryfast', '-crf', '19', '-profile:v', 'high', '-pix_fmt', 'yuv420p',
                            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                            '-color_range', 'tv', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000'] + af + ['-movflags', '+faststart', '-shortest', a.out], stdin=subprocess.PIPE)
    from concurrent.futures import ThreadPoolExecutor
    def dec(i):
        return subprocess.run([FF, '-v', 'error', '-i', files[i], '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                              capture_output=True, check=True).stdout
    yb = R.ow * R.oh * 3 // 2
    with ThreadPoolExecutor(4) as ex:
        for i, data in enumerate(ex.map(dec, range(len(files)))):
            s_, e_ = plan['chunks'][i]
            if len(data) != (e_ - s_) * yb:
                enc.kill(); raise SystemExit(f'chunk {i} ({s_}-{e_}) has {len(data) / yb:.2f} frames, expected {e_ - s_}')
            enc.stdin.write(data)
    enc.stdin.close(); enc.wait()
    if enc.returncode: raise SystemExit('final encode failed')
    enc = time.time() - t0
    pr = subprocess.run([FF, '-v', 'error', '-i', a.out, '-map', '0:v:0', '-c', 'copy', '-f', 'framecrc', '-'],
                        capture_output=True, text=True).stdout
    nf = sum(1 for l in pr.splitlines() if l and not l.startswith('#'))
    print(f'final: {a.out} frames={nf} expected={plan["frames"]} encode={enc:.1f}s cues={len(cues)}')
    if int(nf) != plan['frames']: raise SystemExit('frame count mismatch')
    # QA: black frames, frozen stretches, loudness
    q = subprocess.run([FF, '-hide_banner', '-i', a.out, '-vf', 'blackdetect=d=0.3:pix_th=0.06,freezedetect=n=0.003:d=3',
                        '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    import re
    blacks = re.findall(r'black_start:([\d.]+) black_end:([\d.]+)', q)
    freezes = re.findall(r'freeze_start: ([\d.]+)', q)
    li = re.findall(r'I:\s+(-?[\d.]+) LUFS', q)
    print(f'QA: black stretches={blacks} frozen>3s starts={freezes} loudness={li[-1] if li else "?"} LUFS')
    if F.get('pacing_check') and freezes:
        print('PACING WARNING: nothing moves for 3 s or more at', freezes)
    # learn: fit cost coefficients to measured chunk times
    fv = np.load(a.plan.replace('.json', '_features.npy'))
    X, y = [], []
    for tf in sorted(os.listdir(a.chunks)):
        if tf.startswith('timing_'):
            for c in json.load(open(os.path.join(a.chunks, tf)))['chunks']:
                s, e = plan['chunks'][c['chunk']]
                X.append(fv[s:e].sum(0)); y.append(c['seconds'])
    if X:
        X, y = np.array(X), np.array(y)
        c = plan['calib']
        pred = np.array([cost(c, v) for v in X])
        err = float(np.median(np.abs(pred - y) / np.maximum(y, 1e-3)))
        sol, *_ = np.linalg.lstsq(X / X.max(0).clip(1e-9), y, rcond=None)
        sol = np.clip(sol / X.max(0).clip(1e-9), 0, None)
        keys = ['c0', 'c_px', 'c_blur', 'c_frame', 'c_enc']
        new = dict(c)
        npred = X @ sol
        nerr = float(np.median(np.abs(npred - y) / np.maximum(y, 1e-3)))
        if nerr < err:
            for k_, v in zip(keys, sol): new[k_] = float(0.5 * c[k_] + 0.5 * v) if c.get('runs') else float(v)
        new['runs'] = int(c.get('runs', 0)) + 1
        json.dump(new, open(CALIB, 'w'), indent=1)
        print(f'cost model: median error before {err * 100:.0f}% -> fitted {nerr * 100:.0f}% '
              f'(chunks={len(y)}, measured cpu={y.sum():.1f}s, predicted={pred.sum():.1f}s)')
    if a.sheet:
        n = plan['frames']
        sel = '+'.join(f'eq(n\\,{int(n * k / 12)})' for k in range(12))
        subprocess.run([FF, '-v', 'error', '-y', '-i', a.out, '-vf', f"select='{sel}',scale=270:-2,tile=6x2",
                        '-frames:v', '1', '-update', '1', a.sheet], check=True)


def cmd_preview(a):
    from .render import Renderer
    import cv2
    _, film = load_job(a.job)
    R = Renderer(film, a.scale)
    os.makedirs(a.out, exist_ok=True)
    for t in a.times:
        i = int(round(t * film.fps)); t0 = time.time()
        img = R.frame(i)
        cv2.imwrite(os.path.join(a.out, f'f{i:05d}.png'), img[..., ::-1])
        print(f'frame {i} ({t:.2f}s) {time.time() - t0:.3f}s warps={R.stats["warps"]}')


def cmd_features(a):
    from . import config
    print(config.table())
    if a.job:
        cfg = config.load(os.path.abspath(a.job))
        print('\n' + a.job + ': ' + ', '.join(k for k, v in cfg['features'].items() if v))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('features'); p.add_argument('--job')
    p = sp.add_parser('plan'); p.add_argument('--job', required=True); p.add_argument('--out', default='plan.json')
    p.add_argument('--chunk', type=int, default=6); p.add_argument('--max-workers', type=int, default=20)
    p.add_argument('--min-work', type=float, default=2.0); p.add_argument('--matrix', action='store_true')
    p = sp.add_parser('work'); p.add_argument('--job', required=True); p.add_argument('--plan', required=True)
    p.add_argument('--worker', type=int, required=True); p.add_argument('--out', required=True)
    p.add_argument('--procs', type=int, default=0)
    p = sp.add_parser('assemble'); p.add_argument('--job', required=True); p.add_argument('--plan', required=True)
    p.add_argument('--chunks', required=True); p.add_argument('--out', required=True); p.add_argument('--sheet')
    p = sp.add_parser('preview'); p.add_argument('--job', required=True); p.add_argument('--out', default='preview')
    p.add_argument('--scale', type=float, default=0.5); p.add_argument('--times', type=float, nargs='+', required=True)
    a = ap.parse_args()
    {'features': cmd_features, 'plan': cmd_plan, 'work': cmd_work, 'assemble': cmd_assemble, 'preview': cmd_preview}[a.cmd](a)


if __name__ == '__main__':
    main()
