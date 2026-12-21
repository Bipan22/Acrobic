# Split the timeline into N CONTIGUOUS shards of equal render cost, each cut into small blocks that the shard's worker
# processes pull dynamically. Contiguous matters: each new shot costs a warm-up (plates, depth, sprites, relight, ~5-15 s
# per process), so dealing frames across the whole video would pay every warm-up on every machine.
#  - With jobs/<slug>/costs.json (seconds per frame, written by a previous run's join) -> equal-cost cut points.
#  - Without it -> equal frame counts, cut points snapped to the nearest shot cut when it is within 15 % of a shard.
# usage: plan_shards.py N out.json      (prints the matrix JSON for GitHub: [0,1,...,N-1])
import json, sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load()
N = int(sys.argv[1]); out = sys.argv[2]
NFR = int(J['frames']); B = int(J['block']); FPS = J['fps']
N = max(1, min(N, NFR // max(B, 1)))
cost_p = jobcfg.job_dir() + 'costs.json'
c = None
if os.path.exists(cost_p):
    c = json.load(open(cost_p)).get('sec_per_frame')
    if not c or len(c) != NFR: c = None
method = 'equal-cost (costs.json)' if c else 'equal-frames'
w = c or [1.0] * NFR
cum = [0.]
for x in w: cum.append(cum[-1] + x)
cuts = [0]
for k in range(1, N):
    target = cum[-1] * k / N
    i = min(range(cuts[-1] + 1, NFR), key=lambda j: abs(cum[j] - target))
    cuts.append(i)
cuts.append(NFR)
if not c:            # snap to shot cuts when close (fewer warm-ups); shot table parsed from the shots module source
    src = open(jobcfg.job_dir() + J.get('shots_module', 'shots.py')).read()
    m = re.search(r'SHOTS\s*=\s*\[(.*?)\]\s*\n', src, re.S)
    shot_f = sorted({int(round(float(x) * FPS)) for x in re.findall(r'\(\s*([\d.]+)\s*,\s*s_\w+', m.group(1))}) if m else []
    tol = int(NFR / N * .15)
    for k in range(1, N):
        near = [f for f in shot_f if abs(f - cuts[k]) <= tol and cuts[k - 1] < f < cuts[k + 1]]
        if near: cuts[k] = min(near, key=lambda f: abs(f - cuts[k]))
assign = []
for a, b in zip(cuts, cuts[1:]):
    assign.append([[s, min(s + B, b)] for s in range(a, b, B)])
plan = dict(frames=NFR, block=B, shards=N, method=method, cuts=cuts, assign=assign,
            est_cost=[round(cum[b] - cum[a], 1) for a, b in zip(cuts, cuts[1:])])
json.dump(plan, open(out, 'w'), indent=0)
print(json.dumps(list(range(N))))
