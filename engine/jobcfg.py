# Job config loader shared by every engine step. A job lives in $JOB_DIR (jobs/<slug>/ code + fetched assets).
import os, json, sys

ENGINE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ENGINE)


def job_dir():
    return os.environ.get('JOB_DIR', '.').rstrip('/') + '/'


def load(path=None):
    p = path or job_dir() + 'job.json'
    J = json.load(open(p))
    J.setdefault('fps', 30)
    J.setdefault('width', 1080)
    J.setdefault('height', 1920)
    J.setdefault('block', 6)                 # frames per render block (unit of work dealt to the shards)
    J.setdefault('intermediate', (J.get('encode', {}).get('intermediate') or 'intermediate_hq').replace('intermediate_', ''))
    return J


def load_shots():
    """Import jobs/<slug>/<shots_module> with ENGINE_DIR/JOB_DIR set. Returns the module (needs render(fi), NFR)."""
    import importlib.util
    os.environ.setdefault('ENGINE_DIR', ENGINE)
    sys.path.insert(0, ENGINE)
    J = load()
    spec = importlib.util.spec_from_file_location('shots', job_dir() + J.get('shots_module', 'shots.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    apply_plugins(m, J)
    return m


def apply_plugins(m, J):
    """device choices from job.json + job-local plugins (jobs/<slug>/plugins/*.py)."""
    import glob, registry
    G = getattr(m, 'G', None)
    for f in sorted(glob.glob(os.path.join(ENGINE, 'devices', '*.py'))):
        exec(compile(open(f).read(), f, 'exec'), {'register': registry.register, 'G': G, '__name__': 'device_' + os.path.basename(f)[:-3]})
    for f in sorted(glob.glob(job_dir() + 'plugins/*.py')):
        exec(compile(open(f).read(), f, 'exec'), {'register': registry.register, 'G': G, 'S': m, '__name__': 'plugin_' + os.path.basename(f)[:-3]})
    for slot, name in J.get('devices', {}).items():          # e.g. "timeline": "timeline_v2"
        setattr(G, slot, registry.get('device', name))


def enc_args(kind=None):
    import encoders
    J = load()
    if kind: J['intermediate'] = kind
    return encoders.pick(J, 'intermediate')
