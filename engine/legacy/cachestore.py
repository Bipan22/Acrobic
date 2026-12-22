# Content-addressed cache in the release "cache-<slug>" (public, durable, no 7-day eviction like actions/cache).
# Asset names: blk-<key>.tar (render blocks + their QA logs), st-<stage>-<key>.tar (prep items, audio stems).
# CLI:
#   cachestore.py list                         -> prints asset names
#   cachestore.py get  NAME DEST_DIR           -> extracts the tar (exit 1 if absent)
#   cachestore.py put  NAME FILE...            -> tars the files (paths relative to cwd) and uploads (--clobber)
#   cachestore.py prune KEEP.json              -> deletes blk-* assets whose name is not in KEEP (when over the limit)
import os, sys, json, subprocess, tarfile, time, urllib.request, concurrent.futures as cf

REPO = os.environ.get('GITHUB_REPOSITORY', 'Bipan22/Acrobic')
SLUG = os.environ['SLUG']
TAG = 'cache-' + SLUG
_names = None


def gh(*a, check=True, capture=True):
    for k in range(4):
        r = subprocess.run(['gh'] + list(a), capture_output=capture, text=True)
        if r.returncode == 0 or not check: return r
        print('gh retry', k, ' '.join(a)[:120], (r.stderr or '')[:200], flush=True); time.sleep(3 * (k + 1))
    raise RuntimeError('gh failed: ' + ' '.join(a) + ' ' + (r.stderr or ''))


def ensure():
    if gh('release', 'view', TAG, '-R', REPO, check=False).returncode != 0:
        gh('release', 'create', TAG, '-R', REPO, '--prerelease', '--title', TAG, '--notes',
           'Render-farm content-hash cache for %s (render blocks, prep items, audio stems). Safe to delete: everything rebuilds.' % SLUG, check=False)


def release_id():
    r = gh('api', 'repos/%s/releases/tags/%s' % (REPO, TAG), check=False)
    return json.loads(r.stdout)['id'] if r.returncode == 0 else None


def names(refresh=False):
    global _names
    if _names is None or refresh:
        rid = release_id(); _names = set()
        if rid:
            r = gh('api', '--paginate', 'repos/%s/releases/%d/assets?per_page=100' % (REPO, rid), '--jq', '.[].name')
            _names = set(r.stdout.split())
    return _names


def url(name): return 'https://github.com/%s/releases/download/%s/%s' % (REPO, TAG, name)


def get(name, dest):
    os.makedirs(dest, exist_ok=True); tmp = '/tmp/cache_%s' % name
    for k in range(5):
        try:
            urllib.request.urlretrieve(url(name), tmp); break
        except Exception as e:
            if k == 4: raise
            time.sleep(2 * (k + 1))
    with tarfile.open(tmp) as T: T.extractall(dest)
    os.remove(tmp); return True


def get_many(names_, dest, workers=16):
    with cf.ThreadPoolExecutor(workers) as ex: return list(ex.map(lambda n: get(n, dest), names_))


def put(name, files, cwd='.'):
    tmp = '/tmp/%s' % name
    with tarfile.open(tmp, 'w') as T:
        for f in files: T.add(os.path.join(cwd, f), arcname=f)
    gh('release', 'upload', TAG, tmp, '--clobber', '-R', REPO); os.remove(tmp)


def put_many(items, workers=6):
    """items: [(name, [files], cwd)]"""
    with cf.ThreadPoolExecutor(workers) as ex: list(ex.map(lambda it: put(*it), items))


def prune(keep, limit=600):
    ns = names(refresh=True)
    if len(ns) <= limit: print('cache: %d assets, no prune' % len(ns)); return
    rid = release_id()
    assets = [json.loads(l) for l in gh('api', '--paginate', 'repos/%s/releases/%d/assets?per_page=100' % (REPO, rid), '--jq', '.[] | {id, name, updated_at}').stdout.split('\n') if l.strip()]
    old = [a for a in assets if a['name'].startswith('blk-') and a['name'] not in keep]
    old.sort(key=lambda a: a['updated_at'])
    for a in old[:len(ns) - limit]: gh('api', '-X', 'DELETE', 'repos/%s/releases/assets/%d' % (REPO, a['id']), check=False)
    print('cache: pruned %d stale block assets' % min(len(old), len(ns) - limit))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'list': print('\n'.join(sorted(names())))
    elif c == 'get': sys.exit(0 if sys.argv[2] in names() and get(sys.argv[2], sys.argv[3]) else 1)
    elif c == 'put': put(sys.argv[2], sys.argv[3:])
    elif c == 'prune': prune(set(json.load(open(sys.argv[2]))))
    elif c == 'ensure': ensure()
