# Engine v2 shared helpers: job loading, paths, hashing, ffmpeg/ffprobe, logging.
# A job is jobs/<slug>/job.json (+ files from release job-<slug>, unpacked into the same folder on the runner).
import hashlib, json, os, subprocess, sys, time

ENGINE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ENGINE)
VERSION = open(os.path.join(ENGINE, 'VERSION')).read().strip()
W, H, FPS = 1080, 1920, 30
SAFE = dict(x0=54, y0=154, x1=950, y1=1440)      # Shorts UI: not top 8 %, not bottom 25 %, not right 12 %


def job_dir():
    return os.environ.get('JOB_DIR', '.').rstrip('/') + '/'


def work_dir():
    d = job_dir() + 'work/'; os.makedirs(d, exist_ok=True); return d


def load():
    J = json.load(open(job_dir() + 'job.json'))
    J.setdefault('fps', FPS); J.setdefault('width', W); J.setdefault('height', H)
    J.setdefault('block', 30)
    J.setdefault('safe', SAFE)
    return J


def log(*a): print(time.strftime('%H:%M:%S'), *a, file=sys.stderr, flush=True)


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode() if not isinstance(p, bytes) else p); h.update(b'|')
    return h.hexdigest()[:24]


def file_sha256(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(n), b''): h.update(b)
    return h.hexdigest()


def code_hash(*rel):
    """hash of engine files (relative to the repo) so a code change invalidates what it produced"""
    h = hashlib.sha256()
    for r in rel:
        p = os.path.join(REPO, r)
        files = [p] if os.path.isfile(p) else sorted(os.path.join(a, f) for a, _, fs in os.walk(p) for f in fs if 'node_modules' not in a)
        for f in files: h.update(f.encode()); h.update(open(f, 'rb').read())
    return h.hexdigest()[:16]


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=kw.pop('text', True), **kw)
    if r.returncode != 0:
        raise RuntimeError('command failed (%d): %s\n%s' % (r.returncode, ' '.join(map(str, cmd))[:400], (r.stderr or '')[-1500:]))
    return r


def probe(p):
    j = json.loads(run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,width,height,r_frame_rate,nb_frames,duration:format=duration',
                        '-of', 'json', p]).stdout)
    v = next((s for s in j['streams'] if s['codec_type'] == 'video'), None)
    out = dict(duration=float(j['format'].get('duration', 0) or 0), has_audio=any(s['codec_type'] == 'audio' for s in j['streams']))
    if v:
        a, b = v['r_frame_rate'].split('/'); out.update(width=int(v['width']), height=int(v['height']), fps=float(a) / float(b or 1))
    return out


def shot_frames(J):
    """[(shot, f0, f1)] on the edit timeline (hard cuts, frame-exact)"""
    out, f = [], 0
    for s in J['shots']:
        n = int(round(shot_dur(s) * J['fps'])); out.append((s, f, f + n)); f += n
    return out


def shot_dur(s):
    if 'dur' in s: return float(s['dur'])
    return (float(s['out']) - float(s['in'])) / float(s.get('speed', 1.0))


def total_frames(J): return shot_frames(J)[-1][2]


def fail(report_path, title, items):
    """write a readable gate report and exit 1"""
    os.makedirs(os.path.dirname(report_path) or '.', exist_ok=True)
    json.dump(dict(result='FAIL', gate=title, problems=items), open(report_path, 'w'), indent=1)
    print('::error::%s FAILED: %s' % (title, '; '.join(map(str, items))[:900])); sys.exit(1)
