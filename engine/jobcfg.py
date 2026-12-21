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
    J.setdefault('intermediate', 'hq')       # hq = x264 yuv444p crf 6 | lossless = x264 yuv444p qp 0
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
    return m


def enc_args(kind):
    if kind == 'lossless':
        return ['-c:v', 'libx264', '-preset', 'ultrafast', '-qp', '0', '-pix_fmt', 'yuv444p']
    return ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '6', '-pix_fmt', 'yuv444p']
