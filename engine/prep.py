# Prep orchestrator (runs in the prep job after assets are fetched). Every step builds only what is missing, so a job
# can ship finished plates/sprites/VO (parity re-render) or only raw AI images + a script (GitHub does everything).
# Steps (order): VO (edge-tts) -> upscale (Real-ESRGAN x4v3) -> depth (Depth Anything V2 small) -> cut-outs -> CREDITS.
import os, sys, json, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir(); E = jobcfg.ENGINE
MODELS = os.environ.get('MODELS_DIR', os.path.expanduser('~/models')).rstrip('/') + '/'
P = J.get('prep', {})
LOG = {}


def run(name, cmd):
    t0 = time.time(); print('::group::' + name, flush=True)
    subprocess.run(cmd, check=True)
    print('::endgroup::', flush=True); LOG[name] = round(time.time() - t0, 1)


py = sys.executable
V = J.get('vo', {})
if V.get('mode') == 'tts' or not os.path.exists(D + 'vo_full.wav'):
    run('tts', [py, E + '/tts.py'])
for k, u in enumerate(P.get('upscale', [])):
    run('upscale_%d' % k, [py, E + '/upscale.py', MODELS + u.get('model', 'gen_x4v3.onnx'), D + u['src'], D + u['dst'], str(u['width'])] + u['glob'])
if 'depth' in P:
    d = P['depth']; w, h = d.get('size', [518, 924])
    run('depth', [py, E + '/depth.py', MODELS + d.get('model', 'depth_anything_v2_small.onnx'), D + d['src'], D + d['dst'],
                  D + 'qa/depth', str(w), str(h), d.get('glob', 'p_*.png')])
if 'cutout' in P:
    run('cutout', [py, E + '/cutout.py'])
run('credits', [py, E + '/credits.py'])
json.dump(LOG, open(D + 'prep_timing.json', 'w'), indent=1)
print('PREP DONE', LOG)
