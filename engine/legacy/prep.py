# Prep orchestrator (prep job, after the inputs are fetched). Stages are registered by name and run in the order
# job.json "prep" lists them; every stage only builds what is missing, and every item it builds is stored in the
# content-hash cache (release cache-<slug>, assets st-<stage>-<key>.tar) so a re-run restores instead of rebuilding.
# REDO (env, comma list) bypasses the cache for named stages: tts, upscale, depth, cutout, or "all".
#   tts      edge-tts per sentence (key: text + voice + rate + edge-tts version)      -> vo/sNN.mp3 + .json, then assembly
#   upscale  Real-ESRGAN x4v3 ONNX (key: source bytes + width + model sha)            -> plates/, raw_sr/
#   depth    Depth Anything V2 small ONNX (key: source bytes + size + model sha)      -> plates/d_*.npy
#   cutout   green key / rembg + edge clean (key: source bytes + config + code)       -> sprites/
import os, sys, json, glob, hashlib, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir(); E = jobcfg.ENGINE
MODELS = os.environ.get('MODELS_DIR', os.path.expanduser('~/models')).rstrip('/') + '/'
PINS = json.load(open(jobcfg.REPO + '/pins.json'))
P = J.get('prep', {})
REDO = {x.strip() for x in os.environ.get('REDO', '').split(',') if x.strip()}
LOG = {}; CACHE = {}
H = lambda *xs: hashlib.sha256('\x1f'.join(map(str, xs)).encode()).hexdigest()[:32]
fh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else 'missing'
try:
    import cachestore as CS
    if os.environ.get('SLUG'): CS.ensure(); CS.names()
    else: CS = None
except Exception as e:
    print('cache unavailable:', e); CS = None


def run(name, cmd):
    t0 = time.time(); print('::group::' + name, flush=True)
    subprocess.run(cmd, check=True)
    print('::endgroup::', flush=True); LOG[name] = round(LOG.get(name, 0) + time.time() - t0, 1)


def restore(stage, items):
    """items: [(key, [relpaths])]. Restores cached items whose outputs are missing. Returns items still to build."""
    todo = []; got = 0
    for key, files in items:
        if all(os.path.exists(D + f) for f in files): continue           # shipped or already built
        n = 'st-%s-%s.tar' % (stage, key)
        if CS and stage not in REDO and 'all' not in REDO and n in CS.names():
            CS.get(n, D); got += 1
        else: todo.append((key, files))
    CACHE[stage] = dict(restored=got, to_build=len(todo)); return todo


def save(stage, built):
    if not CS: return
    ok = [('st-%s-%s.tar' % (stage, k), fs, D) for k, fs in built if all(os.path.exists(D + f) for f in fs)]
    if ok: CS.put_many(ok); CACHE[stage]['cached'] = len(ok)


def stage_tts():
    V = J.get('vo', {})
    if not (V.get('mode') == 'tts' or not os.path.exists(D + 'vo_full.wav')): return
    import importlib.metadata as md
    script = json.load(open(D + V.get('script', 'script_tts.json')))
    ver = md.version('edge-tts')
    items = [(H(s, V.get('voice'), V.get('rate'), ver), ['vo/s%02d.mp3' % i, 'vo/s%02d.json' % i]) for i, s in enumerate(script)]
    for k, fs in items:            # a changed sentence must not reuse a stale file of the same index
        if os.path.exists(D + fs[1]) and json.load(open(D + fs[1])).get('text') != script[int(fs[0][4:6])]:
            for f in fs: os.remove(D + f)
    todo = restore('tts', items)
    run('tts', [sys.executable, E + '/tts.py']); save('tts', todo)


def stage_upscale():
    for k_, u in enumerate(P.get('upscale', [])):
        model = MODELS + u.get('model', 'gen_x4v3.onnx'); msha = PINS['models'].get(os.path.basename(model), {}).get('sha256', fh(model))
        srcs = sorted({f for g in u['glob'] for f in glob.glob(D + u['src'] + '/' + g)})
        items = [(H(fh(f), u['width'], msha, fh(E + '/upscale.py')), ['%s/%s' % (u['dst'], os.path.basename(f))]) for f in srcs]
        todo = restore('upscale', items)
        if todo: run('upscale', [sys.executable, E + '/upscale.py', model, D + u['src'], D + u['dst'], str(u['width'])] + u['glob'])
        save('upscale', todo)


def stage_depth():
    d = P['depth']; w, h = d.get('size', [518, 924]); model = MODELS + d.get('model', 'depth_anything_v2_small.onnx')
    msha = PINS['models'].get(os.path.basename(model), {}).get('sha256', fh(model))
    srcs = sorted(glob.glob(D + d['src'] + '/' + d.get('glob', 'p_*.png')))
    items = [(H(fh(f), w, h, msha), ['%s/d_%s.npy' % (d['dst'], os.path.basename(f)[:-4])]) for f in srcs]
    todo = restore('depth', items)
    if todo: run('depth', [sys.executable, E + '/depth.py', model, D + d['src'], D + d['dst'], D + 'qa/depth', str(w), str(h), d.get('glob', 'p_*.png')])
    save('depth', todo)


def stage_cutout():
    c = P['cutout']; split = c.get('split', {})
    srcs = sorted(glob.glob(D + c.get('src', 'raw_sr') + '/' + c.get('glob', 's_*.png')))
    cfg = json.dumps(c, sort_keys=True); code = fh(E + '/cutout.py')
    items = []
    for f in srcs:
        n = os.path.basename(f)[:-4]; outs = split.get(n, [n[2:] if n.startswith('s_') else n])
        items.append((H(fh(f), cfg, code), ['%s/%s.png' % (c.get('dst', 'sprites'), o) for o in outs]))
    todo = restore('cutout', items)
    if todo: run('cutout', [sys.executable, E + '/cutout.py'])
    save('cutout', todo)


STAGES = {'tts': stage_tts, 'upscale': stage_upscale, 'depth': stage_depth, 'cutout': stage_cutout}   # registry
order = ['tts'] + [k for k in P if k in STAGES]          # job.json "prep" key order; tts always first
for name in order:
    if name in J.get('disable_stages', []): continue
    STAGES[name]()
run('credits', [sys.executable, E + '/credits.py'])
json.dump(dict(seconds=LOG, cache=CACHE), open(D + 'prep_timing.json', 'w'), indent=1)
print('PREP DONE', LOG, CACHE)
