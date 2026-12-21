# Shard plan over the blocks that must be (re)rendered.
#  1) blockkeys.py gives every 6-frame block a content-hash key; blocks whose blk-<key>.tar is already in the cache
#     release are reused, the rest are rendered ("redo" forces shots or the whole picture).
#  2) the to-do blocks are cut into <= N CONTIGUOUS shards of equal render cost (each new shot costs a warm-up per
#     process, so contiguous beats dealing). Cost = costs.json (s/frame from a previous run) or 1 per frame.
# usage: plan_shards.py N KEYS.json OUT.json [REDO]   prints the GitHub matrix JSON ("[]" when nothing to render)
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load()
N = int(sys.argv[1]); K = json.load(open(sys.argv[2])); out = sys.argv[3]
redo = {x.strip() for x in (sys.argv[4] if len(sys.argv) > 4 else '').split(',') if x.strip()}
NFR = int(J['frames'])
have = set()
if os.environ.get('SLUG') and 'nocache' not in redo:
    try:
        import cachestore; cachestore.ensure(); have = cachestore.names()
    except Exception as e: print('cache listing failed (rendering everything):', e, file=sys.stderr)
blocks = sorted((int(s), b['end'], b['key'], b['shots']) for s, b in K['blocks'].items())
force_all = bool(redo & {'all', 'picture', 'nocache'})
todo = [(s, e) for s, e, k, sh in blocks if force_all or 'blk-%s.tar' % k not in have or set(sh) & redo]
cached = [(s, k) for s, e, k, sh in blocks if (s, e) not in set(todo)]
c = None
cp = jobcfg.job_dir() + 'costs.json'
if os.path.exists(cp):
    c = json.load(open(cp)).get('sec_per_frame')
    if not c or len(c) != NFR: c = None
w = lambda s, e: sum(c[s:e]) if c else (e - s)
assign = []
if todo:
    N = max(1, min(N, len(todo)))
    tot = sum(w(s, e) for s, e in todo); acc = 0.; cur = []; k = 1
    for s, e in todo:
        if cur and acc >= tot * k / N - w(s, e) / 2 and len(assign) < N - 1:
            assign.append(cur); cur = []; k += 1
        cur.append([s, e]); acc += w(s, e)
    if cur: assign.append(cur)
plan = dict(frames=NFR, block=J['block'], shards=len(assign), method='equal-cost' if c else 'equal-frames',
            assign=assign, todo_blocks=len(todo), cached_blocks=len(cached), redo=sorted(redo),
            keys={str(s): k for s, e, k, sh in blocks}, est_cost=[round(sum(w(s, e) for s, e in a), 1) for a in assign])
json.dump(plan, open(out, 'w'), indent=0)
print(json.dumps(list(range(len(assign)))))
print('plan: %d blocks to render in %d shards, %d reused from cache' % (len(todo), len(assign), len(cached)), file=sys.stderr)
