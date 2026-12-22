#!/usr/bin/env python3
"""Hark-side handshake for the GitHub render farm (stdlib only - runs on the low-power sandbox).

Hark does ONLY: AI images (generate_image), writing/planning (job.json, shots.py, mix.py, script), and this upload.
Everything else (TTS, upscale, depth, cut-outs, render, concat, mix, master, gates, QA) runs on GitHub Actions.

  hark_submit.py push   [--repo DIR]                     sync code (engine/, jobs/, fonts/, workflows...) via git data API
  hark_submit.py assets SLUG STAGE_DIR                   tar STAGE_DIR -> release job-SLUG asset assets.tar (replaced)
  hark_submit.py run    SLUG [--width 18] [--out DIR]    dispatch render.yml, poll, download outputs
  hark_submit.py submit SLUG STAGE_DIR [--repo DIR] [--width 18] [--out DIR]   = push + assets + run
  hark_submit.py fetch  SLUG RUN_ID [--out DIR]          download outputs of a finished run
  hark_submit.py dispatch SLUG [--width 18]              start a run, print its id (returns at once)
  hark_submit.py status RUN_ID                           one poll of a run (use this from a 120 s-capped shell)
  hark_submit.py rerun RUN_ID                            re-run only the failed jobs (a failed shard + join)
  Engine v2 jobs run render.yml; jobs pinned to engine 1.x run render-legacy.yml (picked from jobs/<slug>/job.json).
  A v2 run that ends with farm_status waiting_for_clips left flow_requests.md (fetch puts it in the output dir).
  --redo B3,audio   force those shots/stages to rebuild (else everything unchanged comes from the content-hash cache)

Auth: the GitHub token is injected by Hark's gateway on api.github.com / uploads.github.com; nothing is read from env.
Default output dir: /workspace/work/<slug>/gh/   (never overwrites the user's finals elsewhere).
"""
import base64, hashlib, io, json, os, sys, tarfile, time, urllib.request, urllib.error, zipfile, uuid

OWNER_REPO = os.environ.get('FARM_REPO', 'Bipan22/Acrobic')
BRANCH = os.environ.get('FARM_BRANCH', 'main')
API = 'https://api.github.com/repos/' + OWNER_REPO
UP = 'https://uploads.github.com/repos/' + OWNER_REPO
HDR = {'User-Agent': 'hark', 'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {'.git', '__pycache__', 'node_modules'}
JOB_SKIP = {'work', 'flow', 'gh'}          # jobs/<slug>/work (local test output) and flow clips never go to git: clips go to the release


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def req(method, url, body=None, data=None, ctype=None, raw=False, ok=(200, 201, 202, 204), tries=5):
    h = dict(HDR)
    if body is not None: data = json.dumps(body).encode(); h['Content-Type'] = 'application/json'
    if ctype: h['Content-Type'] = ctype
    for k in range(tries):
        try:
            r = urllib.request.Request(url, data=data, method=method, headers=h)
            with urllib.request.urlopen(r, timeout=600) as resp:
                b = resp.read()
                return b if raw else (json.loads(b) if b else {})
        except urllib.error.HTTPError as e:
            msg = e.read()[:400]
            if e.code in ok: return {}
            if e.code in (502, 503, 504) or (e.code == 403 and b'rate limit' in msg.lower()) or e.code == 409:
                log('retry', e.code, url, msg[:120]); time.sleep(5 * (k + 1)); continue
            raise RuntimeError('%s %s -> %d %s' % (method, url, e.code, msg))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log('retry', type(e).__name__, url); time.sleep(5 * (k + 1))
    raise RuntimeError('giving up: %s %s' % (method, url))


# ------------------------------------------------------------------ code sync (git data API, one commit)
def git_blob_sha(b): return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def push(repo=REPO_DIR, message=None, delete_missing=True):
    ref = req('GET', API + '/git/ref/heads/' + BRANCH); head = ref['object']['sha']
    base_tree = req('GET', API + '/git/commits/' + head)['tree']['sha']
    remote = {t['path']: t['sha'] for t in req('GET', API + '/git/trees/%s?recursive=1' % base_tree)['tree'] if t['type'] == 'blob'}
    local = {}
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (os.path.basename(os.path.dirname(root)) == 'jobs' and d in JOB_SKIP)]
        for f in files:
            p = os.path.join(root, f); rel = os.path.relpath(p, repo).replace(os.sep, '/')
            if os.path.getsize(p) > 50 * 1024 * 1024: raise SystemExit('refusing to commit >50 MB file: ' + rel + ' (use release assets)')
            local[rel] = p
    todo = []
    for rel, p in sorted(local.items()):
        b = open(p, 'rb').read()
        if remote.get(rel) != git_blob_sha(b): todo.append((rel, p, b))

    def blob(x):
        rel, p, b = x
        sha = req('POST', API + '/git/blobs', {'content': base64.b64encode(b).decode(), 'encoding': 'base64'})['sha']
        log('blob', rel); return {'path': rel, 'mode': '100755' if os.access(p, os.X_OK) else '100644', 'type': 'blob', 'sha': sha}
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(8) as ex: tree = list(ex.map(blob, todo))
    if delete_missing:
        for rel in remote:
            if rel not in local: tree.append({'path': rel, 'mode': '100644', 'type': 'blob', 'sha': None}); log('delete', rel)
    if not tree: log('push: nothing changed', head[:10]); return head
    t = req('POST', API + '/git/trees', {'base_tree': base_tree, 'tree': tree})['sha']
    c = req('POST', API + '/git/commits', {'message': message or 'hark: sync %d files' % len(tree), 'tree': t, 'parents': [head]})['sha']
    req('PATCH', API + '/git/refs/heads/' + BRANCH, {'sha': c, 'force': False})
    log('pushed', c); return c


# ------------------------------------------------------------------ releases
def release(tag, create=True):
    try: return req('GET', API + '/releases/tags/' + tag)
    except RuntimeError as e:
        if '404' not in str(e) or not create: raise
    return req('POST', API + '/releases', {'tag_name': tag, 'name': tag, 'target_commitish': BRANCH,
                                           'body': 'Job assets uploaded by Hark (inputs only; outputs go to out-* releases).'})


def upload_asset(rel, path, name=None):
    name = name or os.path.basename(path)
    for a in rel.get('assets', []):
        if a['name'] == name: req('DELETE', API + '/releases/assets/%d' % a['id']); log('replaced old asset', name)
    size = os.path.getsize(path); t0 = time.time()
    with open(path, 'rb') as f:
        r = req('POST', UP + '/releases/%d/assets?name=%s' % (rel['id'], urllib.request.quote(name)), data=f.read(), ctype='application/octet-stream')
    log('uploaded %s %.1f MB in %.0fs' % (name, size / 1e6, time.time() - t0)); return r


def assets(slug, stage, part_mb=1900):
    """tar STAGE_DIR (uncompressed: PNG/MP3 are already compressed) -> release job-<slug>, split under 2 GB per asset."""
    files = []
    for root, dirs, fs in os.walk(stage):
        for f in fs: p = os.path.join(root, f); files.append((os.path.relpath(p, stage), p, os.path.getsize(p)))
    files.sort()
    parts, cur, acc = [], [], 0
    for x in files:
        if acc + x[2] > part_mb * 1e6 and cur: parts.append(cur); cur, acc = [], 0
        cur.append(x); acc += x[2]
    if cur: parts.append(cur)
    rel = release('job-' + slug)
    for a in rel.get('assets', []):                     # drop stale parts
        if a['name'].startswith('assets') and a['name'] not in ['assets%s.tar' % ('' if len(parts) == 1 else '-%02d' % i) for i in range(len(parts))]:
            req('DELETE', API + '/releases/assets/%d' % a['id'])
    manifest = dict(release='job-' + slug, files=[])
    for i, part in enumerate(parts):
        name = 'assets%s.tar' % ('' if len(parts) == 1 else '-%02d' % i)
        tmp = '/tmp/%s-%s' % (slug, name)
        with tarfile.open(tmp, 'w') as T:
            for rel_, p, s in part: T.add(p, arcname=rel_)
        upload_asset(release('job-' + slug), tmp, name); os.remove(tmp)
        manifest['files'] += [dict(path=r_, bytes=s, asset=name) for r_, p, s in part]
    manifest['urls'] = ['https://github.com/%s/releases/download/job-%s/%s' % (OWNER_REPO, slug, 'assets%s.tar' % ('' if len(parts) == 1 else '-%02d' % i))
                        for i in range(len(parts))]
    return manifest


# ------------------------------------------------------------------ run
def workflow_for(slug):
    """engine v1 jobs ("engine": "1.x") rebuild on render-legacy.yml; everything else on render.yml (engine v2)"""
    try: eng = json.load(open(os.path.join(REPO_DIR, 'jobs', slug, 'job.json'))).get('engine', '')
    except Exception: eng = ''
    return 'render-legacy.yml' if eng.startswith('1.') else 'render.yml'


def dispatch(slug, width=18, publish=True, redo=''):
    tag = uuid.uuid4().hex[:10]; t0 = time.time(); wf = workflow_for(slug)
    req('POST', API + '/actions/workflows/%s/dispatches' % wf,
        {'ref': BRANCH, 'inputs': {'slug': slug, 'width': str(width), 'tag': tag, 'redo': redo, 'publish': 'true' if publish else 'false'}})
    for _ in range(60):
        time.sleep(4)
        runs = req('GET', API + '/actions/workflows/%s/runs?event=workflow_dispatch&per_page=10' % wf)['workflow_runs']
        for r in runs:
            if r.get('display_title', '').endswith(tag) or r.get('name', '').endswith(tag):
                log('run', r['id'], r['html_url']); return r['id'], t0
    raise RuntimeError('dispatched but run not found (tag %s)' % tag)


def wait(run_id, every=20):
    last = None
    while True:
        r = req('GET', API + '/actions/runs/%d' % run_id)
        jobs = req('GET', API + '/actions/runs/%d/jobs?per_page=100' % run_id)['jobs']
        summ = {}
        for j in jobs: summ[j['status'] if j['status'] != 'completed' else j['conclusion']] = summ.get(j['status'] if j['status'] != 'completed' else j['conclusion'], 0) + 1
        s = '%s/%s %s' % (r['status'], r['conclusion'], summ)
        if s != last: log(s); last = s
        if r['status'] == 'completed': return r
        time.sleep(every)


def timings(run_id):
    from datetime import datetime
    P = lambda s: datetime.strptime(s, '%Y-%m-%dT%H:%M:%SZ') if s else None
    jobs = req('GET', API + '/actions/runs/%d/jobs?per_page=100' % run_id)['jobs']
    out = []
    for j in jobs:
        a, b = P(j.get('started_at')), P(j.get('completed_at'))
        out.append(dict(name=j['name'], conclusion=j['conclusion'], started=j.get('started_at'), completed=j.get('completed_at'),
                        seconds=(b - a).total_seconds() if a and b else None))
    return out


def fetch(slug, run_id, out=None):
    out = (out or '/workspace/work/%s/gh' % slug).rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    arts = req('GET', API + '/actions/runs/%d/artifacts?per_page=100' % run_id)['artifacts']
    for a in arts:
        if a['name'] not in ('outputs', 'audio', 'qa-joints', 'flow_requests', 'prep-qa'): continue
        z = req('GET', a['archive_download_url'], raw=True)
        d = out if a['name'] in ('outputs', 'flow_requests') else out + a['name'] + '/'
        zipfile.ZipFile(io.BytesIO(z)).extractall(d); log('artifact', a['name'], '%.1f MB' % (len(z) / 1e6), '->', d)
    json.dump(dict(run_id=run_id, url='https://github.com/%s/actions/runs/%d' % (OWNER_REPO, run_id), jobs=timings(run_id)),
              open(out + 'run.json', 'w'), indent=1)
    return out


def main():
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    cmd = a[0]
    if cmd == 'push': push(opt('--repo', REPO_DIR), opt('-m'))
    elif cmd == 'assets': print(json.dumps(assets(a[1], a[2]), indent=1)[:2000])
    elif cmd in ('run', 'submit'):
        slug = a[1]
        if cmd == 'submit':
            m = assets(slug, a[2])
            jd = os.path.join(opt('--repo', REPO_DIR), 'jobs', slug)
            json.dump(m, open(os.path.join(jd, 'manifest.json'), 'w'), indent=0)
            push(opt('--repo', REPO_DIR), 'hark: job %s' % slug)
        rid, t0 = dispatch(slug, int(opt('--width', 18)), redo=opt('--redo', ''))
        r = wait(rid)
        log('run finished: %s in %.1f min (dispatch -> completed)' % (r['conclusion'], (time.time() - t0) / 60))
        o = fetch(slug, rid, opt('--out'))
        log('outputs in', o)
        if r['conclusion'] != 'success': sys.exit('RUN FAILED: ' + r['html_url'])
    elif cmd == 'fetch': fetch(a[1], int(a[2]), opt('--out'))
    elif cmd == 'dispatch':                      # non-blocking: prints the run id (sandbox shells are capped at 120 s)
        rid, _ = dispatch(a[1], int(opt('--width', 18)), redo=opt('--redo', '')); print(rid)
    elif cmd == 'rerun':                         # re-run only the failed jobs (e.g. one render shard) of a run
        req('POST', API + '/actions/runs/%d/rerun-failed-jobs' % int(a[1])); print('re-running failed jobs of', a[1])
    elif cmd == 'status':                        # one poll: prints status + per-job state, exit 0
        r = req('GET', API + '/actions/runs/%d' % int(a[1]))
        arts = [x['name'] for x in req('GET', API + '/actions/runs/%d/artifacts?per_page=100' % int(a[1]))['artifacts']]
        st = 'waiting_for_clips' if 'flow_requests' in arts else ('rendered' if 'outputs' in arts and r['conclusion'] == 'success' else r['conclusion'])
        print(json.dumps(dict(status=r['status'], conclusion=r['conclusion'], farm_status=st, url=r['html_url'], artifacts=arts, jobs=timings(int(a[1]))), indent=1))
    else: print(__doc__)


if __name__ == '__main__':
    main()
