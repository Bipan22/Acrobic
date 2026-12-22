# Render one shard: every block dealt to it in plan.json, 4 worker processes pulling blocks dynamically.
# Each block -> OUT/b_<start>.mp4 (x264 4:4:4 high-quality or lossless intermediate). Writes OUT/timing_<shard>.json.
# usage: render_shard.py plan.json SHARD OUT [--procs 4]     also: render_shard.py --stills f1,f2 OUTDIR
import os, sys, json, time, subprocess, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load()
S = None
CUR = [0]          # frame being rendered (for the QA recorders)
TXT = []           # [fi, kind, text, x0, x1] for labels/chips actually on screen
POSES = set()      # (puppet, ((hinge, deg), ...)) actually drawn


def _instrument():
    """QA recorders around the style's text and puppet calls (no change to what is drawn)."""
    G = S.G; K = G.K; FPS = J['fps']
    if hasattr(G, 'label'):
        _lab = G.label
        def label(f, t, text, x, y, t_in, t_out=None, size=44, col=None, kind='cond', anchor='l', track=2., *a, **kw):
            if (t - t_in) * FPS / 4 > 0 and (t_out is None or (t - t_out) * FPS / 4 < 1):
                try:
                    al, bl, xp = G._text_alpha(text, kind, size, track); w = al.shape[1] - 2 * xp
                    x0 = x - w / 2 if anchor == 'c' else (x - w if anchor == 'r' else x)
                    TXT.append([CUR[0], 'label', text, int(x0), int(x0 + w)])
                except Exception: TXT.append([CUR[0], 'label', text, None, None])
            return _lab(f, t, text, x, y, t_in, t_out, size, col, kind, anchor, track, *a, **kw)
        G.label = label
    if hasattr(G, 'chip'):
        _chip = G.chip
        def chip(f, t, text, x, y, t_in, t_out=None, *a, **kw):
            if (t - t_in) * FPS >= 0 and (t_out is None or (t - t_out) * FPS / 3 < 1): TXT.append([CUR[0], 'chip', text, None, None])
            return _chip(f, t, text, x, y, t_in, t_out, *a, **kw)
        G.chip = chip
    if hasattr(G, 'Puppet'):
        _pi, _pp = G.Puppet.__init__, G.Puppet.put
        def pinit(self, name, *a, **kw): _pi(self, name, *a, **kw); self.qa_name = name
        def pput(self, f, x, y, anchor=(.5, 1.), angles=None, *a, **kw):
            POSES.add((getattr(self, 'qa_name', '?'), tuple(sorted((k, round(float(v))) for k, v in (angles or {}).items()))))
            return _pp(self, f, x, y, anchor, angles, *a, **kw)
        G.Puppet.__init__ = pinit; G.Puppet.put = pput


def _init():
    global S
    if S is None: S = jobcfg.load_shots(); _instrument()


def render_block(arg, tries=3):
    for k in range(tries):                      # a flaky block (ffmpeg pipe, OOM-kill) is retried in place
        try: return _render_block(arg)
        except Exception as ex:
            print('block %d attempt %d failed: %r' % (arg[0], k + 1, ex), flush=True)
            if k == tries - 1: raise


def _render_block(arg):
    s, e, out = arg
    _init(); del TXT[:]; POSES.clear()
    W, H = J['width'], J['height']
    tmp = out + '.tmp.mp4'
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                          '-r', str(J['fps']), '-i', '-', '-threads', '1'] + jobcfg.enc_args(J['intermediate']) + [tmp],
                         stdin=subprocess.PIPE)
    ts = []
    for fi in range(s, e):
        t0 = time.time(); CUR[0] = fi
        p.stdin.write(S.to8(S.render(fi)).tobytes())
        ts.append(round(time.time() - t0, 4))
    p.stdin.close()
    if p.wait() != 0: raise RuntimeError('ffmpeg failed on block %d' % s)
    os.replace(tmp, out)
    json.dump(dict(start=s, end=e, sec_per_frame=ts, texts=sorted(TXT, key=lambda r: (r[0], r[1], r[2])),
                   poses=[[n, list(map(list, a))] for n, a in sorted(POSES)]), open(out[:-4] + '.json', 'w'))
    return s, ts, list(TXT), sorted(POSES)


if __name__ == '__main__':
    if sys.argv[1] == '--stills':
        from PIL import Image
        _init(); os.makedirs(sys.argv[3], exist_ok=True)
        for x in sys.argv[2].split(','):
            fi = int(x); Image.fromarray(S.to8(S.render(fi))).save('%s/f_%05d.png' % (sys.argv[3], fi)); print('still', fi, flush=True)
        sys.exit()
    plan = json.load(open(sys.argv[1])); k = int(sys.argv[2]); out = sys.argv[3].rstrip('/')
    procs = int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else os.cpu_count()
    os.makedirs(out, exist_ok=True)
    blocks = plan['assign'][k]
    # biggest-first is not known without costs; dealing order already interleaves shots
    work = [(s, e, '%s/b_%05d.mp4' % (out, s)) for s, e in blocks]
    T0 = time.time()
    _init()                                     # import once in the parent; workers fork with the module loaded
    ctx = mp.get_context('fork')
    res = {}; texts = []; poses = set()
    with ctx.Pool(procs) as pool:
        for s, ts, tx, po in pool.imap_unordered(render_block, work, chunksize=1):
            res[s] = ts; texts += tx; poses |= {(n, tuple(map(tuple, a))) for n, a in po}; print('block %d done (%d f, %.2f s/f)' % (s, len(ts), sum(ts) / len(ts)), flush=True)
    wall = time.time() - T0
    json.dump(dict(shard=k, wall_s=round(wall, 1), procs=procs, blocks={str(s): ts for s, ts in sorted(res.items())},
                   texts=sorted(texts, key=lambda r: (r[0], r[1], r[2])), poses=[[n, list(map(list, a))] for n, a in sorted(poses)]),
              open('%s/timing_%02d.json' % (out, k), 'w'))
    print('SHARD %d DONE %d blocks %.1f s' % (k, len(work), wall))
    if os.environ.get('SLUG') and plan.get('keys') and '--no-cache' not in sys.argv:   # publish blocks to the content-hash cache
        import cachestore
        t0 = time.time()
        cachestore.put_many([('blk-%s.tar' % plan['keys'][str(s)], ['b_%05d.mp4' % s, 'b_%05d.json' % s], out) for s, e in blocks])
        print('cached %d blocks in %.1f s' % (len(blocks), time.time() - t0))
