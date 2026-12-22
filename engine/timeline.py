# Timeline: the edit (hard cuts, frame-exact) + the graphics layer description + block keys + the shard plan.
#  gfx      -> work/gfx.json   (data for engine/gfx/page/overlay.js: safe zone, avoid boxes from the pose track, events)
#  layout   -> work/layout.json (frames.mjs --layout: per-frame text/stamp boxes, hit times for the sound plan)
#  keys     -> work/keys.json  (one content key per block of `block` frames; shift-invariant, so moving a shot reuses it)
#  plan     -> work/plan.json  (blocks not in the cache, cut into <= width contiguous shards); prints the matrix JSON
# usage: timeline.py gfx | layout | plan WIDTH [REDO]
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

GFX_CODE = ['engine/gfx/page', 'engine/gfx/frames.mjs', 'engine/gfx/vendor/gsap', 'engine/gfx/vendor/d3', 'fonts/v2']
RENDER_V = 'render-2'


def subject_avoid(J, shots):
    """stamps never land on the athlete: one box per shot around where the pose track saw the subject"""
    out = []
    for s, f0, f1 in cfg.shot_frames(J):
        P = [p for p in shots.get(s['id'], {}).get('subject', []) if p]
        if len(P) < 3: continue
        xs = sorted(p[0] for p in P); ys = sorted(p[1] for p in P); k = max(1, len(P) // 10)
        out.append(dict(t0=f0 / J['fps'], t1=f1 / J['fps'], x0=xs[k] - 160, y0=ys[k] - 200, x1=xs[-k - 1] + 160, y1=ys[-k - 1] + 180, why='subject ' + s['id']))
    return out


def gfx(J):
    W_ = cfg.work_dir()
    shots = json.load(open(W_ + 'shots.json')) if os.path.exists(W_ + 'shots.json') else {}
    G = J.get('gfx', {}); evs = [dict(e) for e in G.get('events', [])]
    words = json.load(open(W_ + 'words.json')) if os.path.exists(W_ + 'words.json') else []
    norm = lambda w: ''.join(c for c in w.lower() if c.isalnum())
    for e in evs:                                  # "at_word": land the event's hit on a spoken word (caption spelling)
        if 'at_word' not in e: continue
        hits = [w for w in words if norm(w['word']) == norm(e['at_word'])]
        k = int(e.get('at_word_n', 1)) - 1
        if len(hits) <= k: raise SystemExit('gfx %s: word %r not in the VO' % (e['id'], e['at_word']))
        d = e['t1'] - e['t0']; e['t0'] = round(hits[k]['start'] - float(e.get('lead', 0.14)), 3); e['t1'] = round(e['t0'] + d, 3)
    D = dict(w=J['width'], h=J['height'], fps=J['fps'], dur=cfg.total_frames(J) / J['fps'], safe=J['safe'],
             avoid=G.get('avoid', []) + subject_avoid(J, shots), palette=G.get('palette', {}), events=evs)
    json.dump(D, open(W_ + 'gfx.json', 'w'), indent=0)
    cfg.log('gfx: %d events, %d avoid boxes' % (len(D['events']), len(D['avoid'])))
    return D


def layout(J):
    W_ = cfg.work_dir()
    cfg.run(['node', cfg.REPO + '/engine/gfx/frames.mjs', '--data', W_ + 'gfx.json', '--layout', W_ + 'layout.json'], timeout=900)
    L = json.load(open(W_ + 'layout.json')); cfg.log('layout: %d frames, %d events' % (len(L['frames']), len(L['hits'])))
    return L


def keys(J):
    W_ = cfg.work_dir(); fps = J['fps']; B = J['block']; N = cfg.total_frames(J)
    shots = json.load(open(W_ + 'shots.json')); G = json.load(open(W_ + 'gfx.json'))
    gcode = cfg.code_hash(*GFX_CODE); rcode = cfg.code_hash('engine/render.py')
    SF = cfg.shot_frames(J); out = {}
    for s0 in range(0, N, B):
        s1 = min(N, s0 + B); t0, t1 = s0 / fps, s1 / fps
        parts = [(shots[s['id']]['key'], max(s0, a) - a, min(s1, b) - a) for s, a, b in SF if a < s1 and b > s0]
        evs = [e for e in G['events'] if e['t0'] < t1 + 0.05 and e['t1'] > t0 - 0.05]
        for st in [e for e in evs if e['type'] == 'stamp']:          # a stamp's placement depends on its neighbours
            evs += [e for e in G['events'] if e not in evs and e['t0'] < st['t1'] and e['t1'] > st['t0']]
        rel = [dict(e, t0=round(e['t0'] - t0, 4), t1=round(e['t1'] - t0, 4)) for e in evs]
        av = [dict(a, t0=round(a['t0'] - t0, 3), t1=round(a['t1'] - t0, 3)) for a in G['avoid'] if a['t0'] < t1 + 3 and a['t1'] > t0 - 3] if rel else []
        out[str(s0)] = dict(end=s1, key=cfg.sha(RENDER_V, rcode, gcode if rel else '', parts, rel, av, G['palette'] if rel else {}, G['safe'] if rel else {},
                                               cfg.code_hash('engine/footage.py')),
                            shots=[s['id'] for s, a, b in SF if a < s1 and b > s0], gfx=[e['id'] for e in evs])
    json.dump(dict(frames=N, block=B, blocks=out), open(W_ + 'keys.json', 'w'), indent=0)
    return out


def plan(J, width, redo):
    K = keys(J); W_ = cfg.work_dir(); redo = {x for x in redo.split(',') if x}
    have = set()
    if os.environ.get('SLUG') and 'nocache' not in redo and os.environ.get('NO_CACHE') != '1':
        try:
            import cachestore; cachestore.ensure(); have = cachestore.names()
        except Exception as e: cfg.log('cache listing failed (rendering everything):', e)
    force = bool(redo & {'all', 'picture', 'nocache'})
    blocks = sorted((int(s), b['end'], b['key'], set(b['shots']) | set(b['gfx'])) for s, b in K.items())
    todo = [[s, e] for s, e, k, tags in blocks if force or 'blk-%s.tar' % k not in have or tags & redo]
    n = max(1, min(width, len(todo))) if todo else 0
    assign = [todo[i * len(todo) // n:(i + 1) * len(todo) // n] for i in range(n)] if todo else []
    P = dict(frames=J and cfg.total_frames(J), block=J['block'], shards=len(assign), assign=assign, todo_blocks=len(todo),
             cached_blocks=len(blocks) - len(todo), redo=sorted(redo), keys={str(s): k for s, e, k, t in blocks})
    json.dump(P, open(W_ + 'plan.json', 'w'), indent=0)
    cfg.log('plan: %d blocks to render in %d shards, %d reused from cache' % (len(todo), len(assign), P['cached_blocks']))
    print(json.dumps(list(range(len(assign)))))


if __name__ == '__main__':
    J = cfg.load(); c = sys.argv[1]
    if c == 'gfx': gfx(J)
    elif c == 'layout': layout(J)
    elif c == 'plan': plan(J, int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else '')
