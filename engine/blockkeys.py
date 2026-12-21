# Content-hash keys for every render block, so a re-run re-renders ONLY the blocks whose inputs changed.
# A block's key = hash of
#   - the render engine (core/gk/style code + style.json + render_shard encode args + fonts + numpy/opencv pins)
#   - the job's global picture inputs (job.json picture fields, words.json timings, job plugins)
#   - the "assembly" code of the shot module (everything render()/render_core() reach, minus the shot functions and
#     the headline table)
#   - for every frame in the block: the active shot's own spec = its function source + every module-level helper it
#     reaches (transitively) + the content of the plates/sprites/rig entries it names
#   - for every frame: the headline lines visible on it (text, timing, row), so a headline edit touches only the frames
#     where that line is on screen
#   - loop-blend frames also depend on frame 0 (the cold open)
# usage: blockkeys.py OUT.json   -> {"engine": h, "blocks": {"<start>": {"end": e, "key": k, "shots": [...]}}}
import ast, hashlib, json, os, re, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir(); E = jobcfg.ENGINE; R = jobcfg.REPO
H = lambda *xs: hashlib.sha256('\x1f'.join(map(str, xs)).encode()).hexdigest()
_fh = {}


def fhash(p):
    if p not in _fh: _fh[p] = hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else 'missing'
    return _fh[p]


def engine_hash():
    style = J.get('style', 'arena')
    files = [E + '/core.py', E + '/gk.py', E + '/jobcfg.py', E + '/styles/%s.py' % style, E + '/styles/%s.json' % style]
    files += sorted(glob.glob(E + '/devices/*.py')) + sorted(glob.glob(R + '/fonts/*.ttf')) + [R + '/requirements.lock']
    rs = open(E + '/render_shard.py').read()          # only the encode/record part matters, not logging tweaks
    return H(*[fhash(f) for f in files], json.dumps(jobcfg.enc_args(J['intermediate'])), len(rs) and 'rs-v1')


src = open(D + J.get('shots_module', 'shots.py')).read()
tree = ast.parse(src)
defs = {}                                    # name -> source segment of the module-level def/assignment
for node in tree.body:
    seg = ast.get_source_segment(src, node)
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)): defs[node.name] = seg
    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        tg = node.targets if isinstance(node, ast.Assign) else [node.target]
        for t in tg:
            for n in ast.walk(t):
                if isinstance(n, ast.Name): defs[n.id] = defs.get(n.id, '') + '\n' + seg
imports = '\n'.join(ast.get_source_segment(src, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))
calls_at_top = '\n'.join(ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.Expr))
EXCLUDE = {'build_hl', 'fix_hl', 'HL', 'hl', 'HL_END'}     # headline table: hashed per frame as data instead


def closure(names, skip=()):
    seen, todo = set(), list(names)
    while todo:
        n = todo.pop()
        if n in seen or n not in defs or n in EXCLUDE or n in skip: continue
        seen.add(n)
        for x in ast.walk(ast.parse(defs[n])):
            if isinstance(x, ast.Name) and x.id in defs: todo.append(x.id)
    return seen


S = jobcfg.load_shots()
FPS = J['fps']; NFR = J['frames']
shot_fns = [(t0, fn.__name__, nm) for t0, fn, nm in S.SHOTS]
shot_names = {fn for _, fn, _ in shot_fns}
assembly = closure(['render', 'render_core', 'to8'], skip=shot_names)
sprites_dir = D + 'sprites/'
rigs = json.load(open(D + 'rigs.json')) if os.path.exists(D + 'rigs.json') else {}


def assets_of(code):
    h = []
    for p in sorted(set(re.findall(r"'(p_[a-z0-9_]+)'", code))):
        h += [fhash(D + 'plates/%s.png' % p), fhash(D + 'plates/d_%s.npy' % p)]
    for s in sorted(set(re.findall(r"'([a-z][a-z0-9_]+)'", code))):
        if os.path.exists(sprites_dir + s + '.png'): h += [s, fhash(sprites_dir + s + '.png'), json.dumps(rigs.get(s), sort_keys=True)]
    for p in sorted(set(re.findall(r"'(raw_sr/[^']+)'", code))): h.append(fhash(D + p))
    return H(*h)


shot_hash = {}
for t0, fn, nm in shot_fns:
    dep = closure([fn]) - assembly
    code = '\n'.join(defs[d] for d in sorted(dep))
    shot_hash[nm] = H(code, assets_of(code))
glob_hash = H(engine_hash(), imports, calls_at_top, '\n'.join(defs[d] for d in sorted(assembly)),
              json.dumps({k: J.get(k) for k in ('width', 'height', 'fps', 'frames', 'intermediate', 'style')}, sort_keys=True),
              fhash(D + 'words.json'), *[fhash(p) for p in sorted(glob.glob(D + 'plugins/*.py'))])


def shot_at(t):
    i = 0
    for k, (t0, fn, nm) in enumerate(shot_fns):
        if t >= t0 - 1e-6: i = k
    return shot_fns[i][2]


slide, fade = 3, 4
def hl_at(t):
    out = []
    for L in S.HL:
        k_in = ((t - L[1]) * FPS + slide) / slide
        if k_in <= 0: continue
        if L[2] is not None and (t - L[2]) * FPS / fade >= 1: continue
        out.append(repr(tuple(L)))
    return out


LOOP = getattr(S, 'LOOP', 0.); T_END = NFR / FPS
B = J['block']; blocks = {}
f0_dep = H(shot_hash[shot_at(0.)], *hl_at(0.))
for s in range(0, NFR, B):
    e = min(s + B, NFR); parts = []; shots = []
    for fi in range(s, e):
        t = fi / FPS; nm = shot_at(t); shots.append(nm)
        parts += [fi, nm, shot_hash[nm], *hl_at(t)]
        if LOOP and t >= T_END - LOOP: parts.append(f0_dep)
    blocks[str(s)] = dict(end=e, key=H(glob_hash, *parts)[:32], shots=sorted(set(shots)))
out = dict(engine=engine_hash()[:16], global_=glob_hash[:16], shots={k: v[:12] for k, v in shot_hash.items()}, blocks=blocks)
json.dump(out, open(sys.argv[1], 'w'), indent=0)
print('block keys: %d blocks, %d shots, engine %s' % (len(blocks), len(shot_hash), out['engine']))
