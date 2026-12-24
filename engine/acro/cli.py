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
    from . import blocks as B
    m, film = load_job(a.job)
    from . import variety
    slug = os.path.basename(os.path.normpath(a.job))
    look = json.load(open(os.path.join(a.job, 'job.json'))).get('look')
    verr = variety.check(slug, look)
    if verr:
        for e in verr: print('VARIETY', e)
        raise SystemExit('this video repeats the look of recent videos (see VARIETY lines): change fonts, palette, worlds or transitions')
    print('variety: look is new vs the log')
    R = Renderer(film, float(os.environ.get('ACRO_SCALE', '1')))
    c = calib()
    N = film.frames
    fv = np.array([features(R, i) for i in range(N)])
    fc = np.array([cost(c, v) for v in fv])                  # learned: used to balance runners
    proxy = np.array([cost(DEFAULT_CALIB, v) for v in fv])  # fixed: decides block cuts (stable across runs)
    crf = int(film.cfg.get('render', {}).get('crf', 19))
    if film.features.get('safe_zone_check'):
        bad = safe_zone_violations(film, R)
        if bad:
            for b in bad[:12]: print('SAFE-ZONE', b)
            raise SystemExit(f'{len(bad)} text layers leave the Shorts safe zone (see SAFE-ZONE lines)')
    t0 = time.time()
    sigs = {id(L): B.layer_signature(L, film.duration) for L in film.layers}
    fps_list = B.frame_fingerprints(film, R, sigs)
    gd = B.global_digest(film, R, crf)
    blocks = B.make_blocks(proxy, a.tmax)
    keys = B.block_keys(gd, blocks, fps_list)
    cached = set()
    if a.cache and os.path.isdir(a.cache):
        cached = {f[:-4] for f in os.listdir(a.cache) if f.endswith('.mp4')}
    bc = [float(fc[s:e].sum()) + c['c_enc'] * 2 for s, e in blocks]
    todo = [j for j, k in enumerate(keys) if k not in cached]
    total = float(sum(bc[j] for j in todo))
    procs = 4
    W = 0 if not todo else int(max(1, min(a.max_workers, len(todo), math.ceil(total / (procs * a.min_work)))))
    loads = [0.0] * W; assign = [[] for _ in range(W)]
    for idx in sorted(todo, key=lambda j: -bc[j]):  # LPT: heaviest first onto the least-loaded runner
        w = min(range(W), key=lambda k: loads[k])
        assign[w].append(idx); loads[w] += bc[idx]
    plan = {'job': a.job, 'frames': N, 'fps': film.fps, 'size': [R.ow, R.oh], 'crf': crf, 'blocks': blocks,
            'keys': keys, 'block_cost': bc, 'todo': todo, 'workers': W, 'assign': [sorted(x) for x in assign],
            'pred_load': loads, 'pred_total_cpu_s': total, 'calib': c}
    plan['slug'], plan['look'] = slug, look
    json.dump(plan, open(a.out, 'w'))
    np.save(a.out.replace('.json', '_features.npy'), fv)
    print(f'frames={N} blocks={len(blocks)} reused={len(blocks) - len(todo)} to_render={len(todo)} workers={W} '
          f'pred_cpu={total:.1f}s per_runner={max(loads or [0]):.1f}/{min(loads or [0]):.1f}s (max/min) '
          f'fingerprint={time.time() - t0:.1f}s')
    if a.matrix:
        with open(os.environ.get('GITHUB_OUTPUT', '/dev/null'), 'a') as g:
            g.write('matrix=' + json.dumps({'worker': list(range(W)) or [0]}) + '\n')
            g.write(f'need_render={"true" if W else "false"}\n')


def _render_blocks(args):
    job, idxs, plan_path, outdir = args
    from .render import Renderer
    from .blocks import enc_args
    plan = json.load(open(plan_path))
    _, film = load_job(job)
    R = Renderer(film, float(os.environ.get('ACRO_SCALE', '1')))
    log = []
    for idx in idxs:
        s, e = plan['blocks'][idx]; key = plan['keys'][idx]
        t0 = time.time()
        tmp = os.path.join(outdir, f'.{key}.mp4'); dst = os.path.join(outdir, f'{key}.mp4')
        p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{R.ow}x{R.oh}',
                              '-r', str(film.fps), '-i', '-'] + enc_args(film.fps, plan['crf']) + [tmp],
                             stdin=subprocess.PIPE)
        for i in range(s, e):
            p.stdin.write(R.frame(i).tobytes())
        p.stdin.close(); p.wait()
        if p.returncode: raise SystemExit(f'encode failed block {idx}')
        os.replace(tmp, dst)
        log.append({'block': idx, 'frames': e - s, 'seconds': time.time() - t0})
    return log


def cmd_work(a):
    from multiprocessing import Pool
    plan = json.load(open(a.plan))
    os.makedirs(a.out, exist_ok=True)
    if a.worker >= len(plan['assign']):
        print('nothing to render'); return
    mine = plan['assign'][a.worker]
    procs = a.procs or os.cpu_count() or 2
    cc = plan['block_cost']; loads = [0.0] * procs; parts = [[] for _ in range(procs)]
    for idx in sorted(mine, key=lambda j: -cc[j]):  # LPT again across this runner's cores
        k = min(range(procs), key=lambda q: loads[q]); parts[k].append(idx); loads[k] += cc[idx]
    t0 = time.time()
    with Pool(procs) as pool:
        logs = pool.map(_render_blocks, [(a.job, sorted(p), a.plan, a.out) for p in parts if p])
    flat = [x for l in logs for x in l]
    json.dump({'worker': a.worker, 'wall_s': time.time() - t0, 'procs': procs, 'blocks': flat},
              open(os.path.join(a.out, f'timing_{a.worker:02d}.json'), 'w'))
    print(f'worker {a.worker}: {len(mine)} blocks, {sum(x["frames"] for x in flat)} frames, '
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
    import re, shutil
    plan = json.load(open(a.plan))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    files = []
    for k in plan['keys']:
        cands = [os.path.join(d, k + '.mp4') for d in (a.new, a.cache) if d]
        f = next((c for c in cands if os.path.exists(c)), None)
        if not f: raise SystemExit(f'missing block {k}')
        files.append(f)
    import tempfile
    work = tempfile.mkdtemp(prefix='join_')
    os.makedirs(work, exist_ok=True)
    lst = os.path.join(work, 'list.txt')
    open(lst, 'w').write(''.join(f"file '{os.path.abspath(f)}'\n" for f in files))
    vid = os.path.join(work, 'video.mp4')
    subprocess.run([FF, '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', vid], check=True)
    mux = [FF, '-v', 'error', '-y', '-i', vid]
    if a.audio and os.path.exists(a.audio):
        mux += ['-i', a.audio, '-map', '0:v', '-map', '1:a', '-c', 'copy', '-shortest']
    else:
        mux += ['-c', 'copy']
    subprocess.run(mux + ['-movflags', '+faststart', a.out], check=True)
    join_s = time.time() - t0
    nf = _count_frames(a.out)
    print(f'final: {a.out} frames={nf} expected={plan["frames"]} join+mux={join_s:.1f}s '
          f'blocks={len(files)} reused={len(files) - len(plan["todo"])}')
    if nf != plan['frames']: raise SystemExit('frame count mismatch')
    # QA: black frames, frozen stretches, loudness
    q = subprocess.run([FF, '-hide_banner', '-i', a.out, '-vf', 'blackdetect=d=0.3:pix_th=0.06,freezedetect=n=0.003:d=3']
                       + (['-af', 'ebur128=peak=true'] if a.audio else []) + ['-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    blacks = re.findall(r'black_start:([\d.]+) black_end:([\d.]+)', q)
    freezes = re.findall(r'freeze_start: ([\d.]+)', q)
    li = re.findall(r'I:\s+(-?[\d.]+) LUFS', q)
    print(f'QA: black stretches={blacks} frozen>3s starts={freezes} loudness={li[-1] if li else "-"} LUFS')
    if plan.get('look'):
        from . import variety
        variety.record(plan['slug'], plan['look'], time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()))
        print('variety: look recorded for', plan['slug'])
    if freezes: print('PACING WARNING: nothing moves for 3 s or more at', freezes)
    # keep only this video's blocks for the next run's cache
    if a.cache_out:
        os.makedirs(a.cache_out, exist_ok=True)
        for k, f in zip(plan['keys'], files):
            d = os.path.join(a.cache_out, k + '.mp4')
            if os.path.abspath(f) != os.path.abspath(d): shutil.copy2(f, d)
    # learn render costs from measured block times
    fv = np.load(a.plan.replace('.json', '_features.npy'))
    X, y = [], []
    for d in [a.new] if a.new and os.path.isdir(a.new) else []:
        for tf in sorted(os.listdir(d)):
            if tf.startswith('timing_'):
                for b in json.load(open(os.path.join(d, tf)))['blocks']:
                    s, e = plan['blocks'][b['block']]
                    X.append(fv[s:e].sum(0)); y.append(b['seconds'])
    if len(X) >= 6:
        X, y = np.array(X), np.array(y)
        c = plan['calib']
        pred = np.array([cost(c, v) for v in X])
        err = float(np.median(np.abs(pred - y) / np.maximum(y, 1e-3)))
        sol, *_ = np.linalg.lstsq(X / X.max(0).clip(1e-9), y, rcond=None)
        sol = np.clip(sol / X.max(0).clip(1e-9), 0, None)
        keys = ['c0', 'c_px', 'c_blur', 'c_frame', 'c_enc']
        new = dict(c); nerr = float(np.median(np.abs(X @ sol - y) / np.maximum(y, 1e-3)))
        if nerr < err:
            for k_, v in zip(keys, sol): new[k_] = float(0.5 * c[k_] + 0.5 * v) if c.get('runs') else float(v)
        new['runs'] = int(c.get('runs', 0)) + 1
        json.dump(new, open(CALIB, 'w'), indent=1)
        print(f'cost model: median error before {err * 100:.0f}% -> fitted {nerr * 100:.0f}% '
              f'(blocks={len(y)}, measured cpu={y.sum():.1f}s, predicted={pred.sum():.1f}s)')
    if a.sheet:
        n = plan['frames']
        sel = '+'.join(f'eq(n\\,{int(n * k / 12)})' for k in range(12))
        subprocess.run([FF, '-v', 'error', '-y', '-i', a.out, '-vf', f"select='{sel}',scale=270:-2,tile=6x2",
                        '-frames:v', '1', '-update', '1', a.sheet], check=True)


def _count_frames(path):
    pr = subprocess.run([FF, '-v', 'error', '-i', path, '-map', '0:v:0', '-c', 'copy', '-f', 'framecrc', '-'],
                        capture_output=True, text=True).stdout
    return sum(1 for l in pr.splitlines() if l and not l.startswith('#'))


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


def cmd_prep(a):
    from . import prep, config
    job = os.path.abspath(a.job)
    cfg = config.load(job)
    if cfg['features'].get('licence_gate'):
        bad = prep.licence_problems(job)
        if bad: raise SystemExit(f'assets without source/licence in assets.json: {bad}')
    T = prep.tasks(job)
    have = set(os.listdir(a.cache)) if a.cache and os.path.isdir(a.cache) else set()
    todo = [t for t in T if t['key'] + '.png' not in have]
    if a.matrix:
        W = min(len(todo), a.max_workers)
        with open(os.environ.get('GITHUB_OUTPUT', '/dev/null'), 'a') as g:
            g.write('matrix=' + json.dumps({'part': list(range(W)) or [0]}) + '\n')
            g.write(f'need_prep={"true" if todo else "false"}\n')
        print(f'prep: {len(T)} prepared assets, {len(todo)} to make on {W} runners')
        return
    loads = [0.0] * a.of; parts = [[] for _ in range(a.of)]
    for t in sorted(todo, key=lambda t: -t['cost']):
        k = min(range(a.of), key=lambda q: loads[q]); parts[k].append(t); loads[k] += t['cost']
    os.makedirs(a.out, exist_ok=True)
    for t in parts[a.part]:
        print(f"prep {t['name']} {t['ops']} {prep.run_task(job, t, a.out):.1f}s")


def cmd_install(a):
    from . import prep
    miss = prep.install(os.path.abspath(a.job), a.cache)
    if miss: raise SystemExit(f'prepared assets missing: {miss}')
    print('prepared assets installed')


def cmd_voice(a):
    from . import voice, config
    job = os.path.abspath(a.job)
    cfg = config.load(job)
    if not os.path.exists(os.path.join(job, 'script.txt')) or not cfg['features'].get('voiceover'):
        print('no narration for this job'); return
    t = voice.build(job, cfg.get('voice'), a.cache, a.models, os.path.join(job, 'voice'))
    if t['mismatches'] and a.strict:
        raise SystemExit('narration does not match the script (see PRONUNCIATION CHECK lines); fix spelling or respell')


def cmd_sound(a):
    from .render import Renderer
    from . import sound
    m, film = load_job(a.job)
    F = film.features
    vo = os.path.join(os.path.abspath(a.job), 'voice', 'vo.wav')
    if not F.get('sfx') and not os.path.exists(vo):
        print('no sound for this job'); return
    if F.get('sfx'):
        R = Renderer(film, 0.25)
        auto = auto_cues(film, R)[0] if F.get('auto_whoosh') else []
        film.cues = [c for c in list(film.cues) + auto if F.get('ticks') or c[1] not in ('tick', 'type')]
    else:
        film.cues = []
    wav = a.out + '.wav'
    if F.get('sfx'):
        log = sound.render(film, a.lib, vo, wav, os.path.basename(os.path.abspath(a.job)), use_history=not a.no_history)
    else:
        log = sound.render_voice_only(film, vo, wav)
    js = sound.loudness(FF, wav, a.out) if F.get('loudness_target') else None
    json.dump(log, open(a.out + '.cues.json', 'w'), indent=0)
    cats = {}
    for x in log: cats[x['cat']] = cats.get(x['cat'], 0) + 1
    print(f'sound: {len(log)} sounds, all different recordings: {cats}; input loudness {js and js["input_i"]} LUFS')


def cmd_features(a):
    from . import config
    print(config.table())
    if a.job:
        cfg = config.load(os.path.abspath(a.job))
        print('\n' + a.job + ': ' + ', '.join(k for k, v in cfg['features'].items() if v))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('features'); p.add_argument('--job')
    p = sp.add_parser('prep'); p.add_argument('--job', required=True); p.add_argument('--cache')
    p.add_argument('--matrix', action='store_true'); p.add_argument('--max-workers', type=int, default=10)
    p.add_argument('--part', type=int, default=0); p.add_argument('--of', type=int, default=1); p.add_argument('--out', default='prepout')
    p = sp.add_parser('install'); p.add_argument('--job', required=True); p.add_argument('--cache', required=True)
    p = sp.add_parser('voice'); p.add_argument('--job', required=True); p.add_argument('--cache', default='voicecache')
    p.add_argument('--models', default=os.path.expanduser('~/.cache/acro-models')); p.add_argument('--strict', action='store_true')
    p = sp.add_parser('sound'); p.add_argument('--job', required=True); p.add_argument('--lib', default='sfxlib')
    p.add_argument('--out', required=True); p.add_argument('--no-history', action='store_true')
    p = sp.add_parser('plan'); p.add_argument('--job', required=True); p.add_argument('--out', default='plan.json')
    p.add_argument('--tmax', type=float, default=1.5); p.add_argument('--max-workers', type=int, default=20)
    p.add_argument('--cache', help='folder of already-rendered blocks (restored cache)')
    p.add_argument('--min-work', type=float, default=2.0); p.add_argument('--matrix', action='store_true')
    p = sp.add_parser('work'); p.add_argument('--job', required=True); p.add_argument('--plan', required=True)
    p.add_argument('--worker', type=int, required=True); p.add_argument('--out', required=True)
    p.add_argument('--procs', type=int, default=0)
    p = sp.add_parser('assemble'); p.add_argument('--job', required=True); p.add_argument('--plan', required=True)
    p.add_argument('--new', help='blocks rendered in this run'); p.add_argument('--cache', help='blocks from earlier runs')
    p.add_argument('--audio'); p.add_argument('--cache-out'); p.add_argument('--out', required=True); p.add_argument('--sheet')
    p = sp.add_parser('preview'); p.add_argument('--job', required=True); p.add_argument('--out', default='preview')
    p.add_argument('--scale', type=float, default=0.5); p.add_argument('--times', type=float, nargs='+', required=True)
    a = ap.parse_args()
    {'features': cmd_features, 'prep': cmd_prep, 'install': cmd_install, 'voice': cmd_voice, 'sound': cmd_sound, 'plan': cmd_plan, 'work': cmd_work, 'assemble': cmd_assemble, 'preview': cmd_preview}[a.cmd](a)


if __name__ == '__main__':
    main()
