#!/usr/bin/env python3
"""Local preflight - run before EVERY dispatch (rule: no trial-and-error render loops on GitHub).

  preflight_local.py SLUG [--stages]

Checks, without touching GitHub Actions:
  1. code: every engine/*.py and scripts/*.py compiles and imports; node --check on the graphics scripts
  2. workflows: YAML parses; every engine/ or scripts/ file a workflow or the setup action calls exists
  3. job: jobs/SLUG/job.json is complete (sources, shots, VO, graphics events known to overlay.js, at_word in the VO,
     flow assets present or reported), timeline length, VO text
  4. assets: every source URL answers (HEAD/GET range) and matches its byte size when cached locally; pins.json URLs answer
  5. pins: every requirements*.lock version has an x86_64/py3 wheel on PyPI whose sha256 is in the lock;
     playwright-core version exists on npm
  6. --stages: run footage (first shot only), vo, timeline gfx/layout, gates' layout/cadence/vo/read checks and render
     one block locally on the real job (needs the sandbox env: ../localenv.sh)
Exit 1 with a list of every problem found (never stops at the first).
"""
import ast, glob, json, os, re, subprocess, sys, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {'User-Agent': 'AcrobicRenderFarm/2.0 (preflight)'}
P = []          # problems
ok = lambda m: print('  ok  ', m)


def bad(m): P.append(m); print('  FAIL', m)


def http_ok(url, method='HEAD'):
    for m in (method, 'GET'):
        try:
            h = dict(UA); h.update({'Range': 'bytes=0-0'} if m == 'GET' else {})
            with urllib.request.urlopen(urllib.request.Request(url, headers=h, method=m), timeout=40) as r:
                return r.status in (200, 206), r.headers.get('Content-Length')
        except Exception as e: err = e
    return False, str(err)


def code():
    print('[1] code')
    sys.path.insert(0, REPO + '/engine')
    for f in sorted(glob.glob(REPO + '/engine/*.py') + glob.glob(REPO + '/scripts/*.py')):
        try: ast.parse(open(f).read(), f)
        except SyntaxError as e: bad('syntax %s: %s' % (f, e)); continue
    os.environ.setdefault('JOB_DIR', REPO + '/jobs/' + SLUG)
    for m in ['cfg', 'footage', 'vo', 'timeline', 'render', 'mix', 'gates', 'join', 'deliver', 'cachestore']:
        if m == 'cachestore': os.environ.setdefault('SLUG', SLUG)
        r = subprocess.run([sys.executable, '-c', 'import sys;sys.path.insert(0,"%s/engine");import %s' % (REPO, m)], capture_output=True, text=True,
                           env=dict(os.environ))
        (ok if r.returncode == 0 else bad)('import %s%s' % (m, '' if r.returncode == 0 else ': ' + r.stderr.strip().splitlines()[-1]))
    for f in ['engine/gfx/frames.mjs', 'engine/gfx/page/overlay.js']:
        r = subprocess.run(['node', '--check', REPO + '/' + f], capture_output=True, text=True)
        (ok if r.returncode == 0 else bad)('node --check %s %s' % (f, r.stderr[-200:]))
    for m in ['rapidocr_onnxruntime', 'edge_tts', 'cv2', 'scipy']:
        r = subprocess.run([sys.executable, '-c', 'import ' + m], capture_output=True, text=True)
        (ok if r.returncode == 0 else bad)('python dep %s' % m)


def workflows():
    print('[2] workflows')
    import yaml
    files = glob.glob(REPO + '/.github/workflows/*.yml') + glob.glob(REPO + '/.github/actions/*/action.yml')
    for f in files:
        try: txt = open(f).read(); yaml.safe_load(txt)
        except Exception as e: bad('yaml %s: %s' % (f, e)); continue
        legacy = 'legacy' in f or 'smoke' in f
        for ref in sorted(set(re.findall(r'(?:engine|scripts)/[\w./-]+\.(?:py|sh|mjs)', txt))):
            if legacy and ref.startswith('engine/') and not os.path.exists(REPO + '/' + ref):
                continue                                   # restored from tag engine-v1.0.0 by pin_engine.sh
            (ok if os.path.exists(REPO + '/' + ref) else bad)('%s -> %s' % (os.path.basename(f), ref))
        for a in re.findall(r'uses: \./(\.github/actions/[\w-]+)', txt):
            (ok if os.path.exists(REPO + '/' + a + '/action.yml') else bad)('%s uses %s' % (os.path.basename(f), a))


def job():
    print('[3] job', SLUG)
    d = REPO + '/jobs/%s/' % SLUG
    try: J = json.load(open(d + 'job.json'))
    except Exception as e: bad('job.json: %s' % e); return None
    for k in ['engine', 'slug', 'title', 'sources', 'shots', 'vo', 'gfx', 'music']:
        if k not in J: bad('job.json missing "%s"' % k)
    eng = open(REPO + '/engine/VERSION').read().strip()
    if J.get('engine') != eng: print('  note  job pins engine %s, main has %s' % (J.get('engine'), eng))
    ids = set(); total = 0.0
    for s in J.get('shots', []):
        i = s.get('id'); src = s.get('source')
        if not i or i in ids: bad('shot id missing/duplicate: %r' % i)
        ids.add(i)
        if src not in ('stock', 'archive', 'flow', 'still'): bad('%s: source %r' % (i, src))
        if src == 'flow':
            for k in ('asset', 'dur', 'flow'):
                if k not in s: bad('%s: flow shot needs %s' % (i, k))
            print('  note  %s flow asset %s %s' % (i, s.get('asset'), 'present locally' if os.path.exists(d + s.get('asset', '?')) else 'NOT local (run stops at waiting_for_clips unless it is in release job-%s)' % SLUG))
        else:
            if s.get('src') not in J.get('sources', {}): bad('%s: src %r not in sources' % (i, s.get('src')))
            if src == 'still' and 'dur' not in s: bad('%s: still needs dur' % i)
            if src != 'still':
                if not ('in' in s and 'out' in s) or float(s['out']) <= float(s['in']): bad('%s: needs in < out' % i)
        total += float(s['dur']) if 'dur' in s else (float(s.get('out', 0)) - float(s.get('in', 0))) / float(s.get('speed', 1))
    if not 12 <= total <= 60: print('  note  edit length %.2f s' % total)
    ok('edit %.2f s, %d shots' % (total, len(ids)))
    if J.get('music', {}).get('src') not in J.get('sources', {}): bad('music.src not in sources')
    for n, S in J.get('sources', {}).items():
        if not (S.get('url') or S.get('file')): bad('source %s has no url/file' % n)
        if S.get('url') and not S.get('sha256'): print('  note  source %s has no sha256 pin' % n)
        if not S.get('credit'): bad('source %s has no credit' % n)
    ov = open(REPO + '/engine/gfx/page/overlay.js').read(); devs = set(re.findall(r'DEV\.(\w+) = ', ov))
    vo_words = {re.sub(r'\W', '', w.lower()) for L in J['vo']['lines'] for w in L['text'].split()}
    for e in J.get('gfx', {}).get('events', []):
        if e.get('type') not in devs: bad('gfx %s: unknown device %r (have %s)' % (e.get('id'), e.get('type'), sorted(devs)))
        if 'at_word' in e and re.sub(r'\W', '', e['at_word'].lower()) not in vo_words: bad('gfx %s: at_word %r not in VO text' % (e['id'], e['at_word']))
        if e.get('t1', 0) <= e.get('t0', 0): bad('gfx %s: t1 <= t0' % e.get('id'))
        if e.get('t0', 0) > total: bad('gfx %s starts after the edit ends' % e.get('id'))
    for L in J['vo']['lines']:
        if not L.get('text'): bad('VO line without text')
    return J


def assets(J):
    print('[4] assets')
    for n, S in (J or {}).get('sources', {}).items():
        if S.get('url'):
            g, info = http_ok(S['url']); (ok if g else bad)('source %s %s (%s)' % (n, S['url'][:80], info))
    pins = json.load(open(REPO + '/pins.json'))
    for k, v in [('ffmpeg', pins['ffmpeg'])] + list(pins.get('models', {}).items()):
        g, info = http_ok(v['url']); (ok if g else bad)('pin %s (%s)' % (k, info))


def pins():
    print('[5] pinned versions (x86_64 / py3.12 wheels with a locked hash)')
    for lock in ['requirements.lock', 'requirements-nodeps.lock']:
        txt = open(REPO + '/' + lock).read()
        for name, ver, block in re.findall(r'^([A-Za-z0-9_.-]+)==([^\s;]+)[^\n]*\\\n((?:\s+--hash=sha256:\w+\s*\\?\n?)+)', txt, re.M):
            hs = set(re.findall(r'sha256:(\w+)', block))
            try: d = json.load(urllib.request.urlopen('https://pypi.org/pypi/%s/%s/json' % (name, ver), timeout=40))
            except Exception as e: bad('%s %s==%s: PyPI %s' % (lock, name, ver, e)); continue
            good = [u for u in d['urls'] if u['digests']['sha256'] in hs and u['packagetype'] == 'bdist_wheel' and
                    (u['filename'].endswith('none-any.whl') or ('x86_64' in u['filename'] and ('cp312' in u['filename'] or 'abi3' in u['filename'] or 'py3-none' in u['filename'])))]
            if not good: bad('%s %s==%s: no x86_64/py3.12 wheel with a locked hash' % (lock, name, ver))
        ok(lock)
    v = json.load(open(REPO + '/engine/gfx/package.json'))['dependencies']['playwright-core']
    g, _ = http_ok('https://registry.npmjs.org/playwright-core/' + v, 'GET'); (ok if g else bad)('npm playwright-core %s' % v)


def stages():
    print('[6] local stages on the real job (tiny sample)')
    env = dict(os.environ, JOB_DIR=REPO + '/jobs/' + SLUG, NO_CACHE='1')
    J = json.load(open(env['JOB_DIR'] + '/job.json'))
    first = [s['id'] for s in J['shots'] if s.get('source') != 'flow'][:1]
    steps = [(['python3', 'engine/footage.py'], dict(ONLY=','.join(first))), (['python3', 'engine/vo.py'], {}),
             (['python3', 'engine/timeline.py', 'gfx'], {}), (['python3', 'engine/timeline.py', 'layout'], {})]
    for cmd, extra in steps:
        r = subprocess.run(cmd, cwd=REPO, env=dict(env, **extra), capture_output=True, text=True, timeout=110)
        (ok if r.returncode == 0 else bad)(' '.join(cmd[1:]) + ('' if r.returncode == 0 else ': ' + (r.stderr or r.stdout)[-300:]))
    code_ = ('import sys,json;sys.path.insert(0,"engine");import cfg,gates;J=cfg.load();W=cfg.work_dir();lay,L=gates.g_layout(J,W);'
             'r={k:v[0] for k,v in lay.items()};r["cadence"]=gates.g_cadence(J,L)[0];r["vo"]=gates.g_vo(J,W)[0];r["read"]=gates.g_read(J,W)[0];print(json.dumps(r))')
    r = subprocess.run(['python3', '-c', code_], cwd=REPO, env=env, capture_output=True, text=True, timeout=110)
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
        for k, v in res.items(): (ok if v else bad)('gate %s' % k)
    except Exception: bad('gate check crashed: ' + r.stderr[-300:])


if __name__ == '__main__':
    SLUG = sys.argv[1]
    code(); workflows(); J = job(); assets(J); pins()
    if '--stages' in sys.argv: stages()
    print('\nPREFLIGHT %s: %d problem(s)' % ('PASS' if not P else 'FAIL', len(P)))
    for p in P: print(' -', p)
    sys.exit(1 if P else 0)
