# Joint audit for rigged puppets: 100 % crops around every hinge pivot of every puppet drawn, at the frames listed in
# job.json qa.joints {"SHOT": [t, ...] or null (= 4 evenly spaced)}; contact sheets qa/joints/sheet_NN.jpg for review.
# Works for any style module exposing Puppet (put/render/parts/pad/w/h) - patched here, the engine is untouched.
# usage: joints.py OUTDIR
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg
from PIL import Image, ImageDraw

J = jobcfg.load(); OUT = sys.argv[1].rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)
sel = J.get('qa', {}).get('joints', {})
if not sel: print('no joint audit configured'); sys.exit()
S = jobcfg.load_shots(); G = S.G
REC = []
_orig = G.Puppet.put
_init = G.Puppet.__init__


def init(self, name, *a, **kw):
    _init(self, name, *a, **kw); self.tag = name


def put_rec(self, f, x, y, anchor=(.5, 1.), angles=None, *a, **kw):
    s = kw.get('s', a[1] if len(a) > 1 else 1.)
    ax = self.pad + anchor[0] * self.w; ay = self.pad + anchor[1] * self.h
    mats = {}
    for p in self.parts:
        ang = (angles or {}).get(p['name'], 0.)
        M = np.vstack([cv2.getRotationMatrix2D(tuple(map(float, p['pivot'])), -ang, 1.), [0, 0, 1]])
        if p['parent'] in mats: M = mats[p['parent']] @ M
        mats[p['name']] = M
        px, py = (M @ np.array([p['pivot'][0], p['pivot'][1], 1.]))[:2]
        REC.append((getattr(self, 'tag', '?'), p['name'], x + (px - ax) * s, y + (py - ay) * s))
    return _orig(self, f, x, y, anchor, angles, *a, **kw)


G.Puppet.__init__ = init; G.Puppet.put = put_rec
FPS = J['fps']; W, H = J['width'], J['height']; END = J['frames'] / FPS
shots = {nm: (t0, S.SHOTS[i + 1][0] if i + 1 < len(S.SHOTS) else END) for i, (t0, fn, nm) in enumerate(S.SHOTS)}
crops = []
for nm, ts in sel.items():
    t0, t1 = shots[nm]
    ts = ts or [t0 + .1, t0 + (t1 - t0) * .35, t0 + (t1 - t0) * .65, t1 - .12]
    for t in ts:
        REC.clear(); fi = int(round(t * FPS)); f = S.to8(S.render(fi))
        for tag, part, X, Y in REC:
            if not (0 <= X < W and 0 <= Y < H): continue
            R = 130; x0, y0 = int(max(0, X - R)), int(max(0, Y - R)); x1, y1 = int(min(W, X + R)), int(min(H, Y + R))
            fn = '%s%s_%s_%s_f%04d.png' % (OUT, nm, tag, part, fi); Image.fromarray(f[y0:y1, x0:x1]).save(fn); crops.append(fn)
        print('joints', nm, fi, len(REC), flush=True)
# sheets: 6x5 crops (260 px, 100 %) with labels
for k in range(0, len(crops), 30):
    sh = Image.new('RGB', (6 * 264, 5 * 284), (20, 20, 20)); d = ImageDraw.Draw(sh)
    for i, fn in enumerate(crops[k:k + 30]):
        im = Image.open(fn); x, y = (i % 6) * 264, (i // 6) * 284
        sh.paste(im, (x + 2, y + 22)); d.text((x + 4, y + 4), os.path.basename(fn)[:-4][:40], fill=(255, 255, 0))
    sh.save(OUT + 'sheet_%02d.jpg' % (k // 30), quality=88)
json.dump(dict(crops=len(crops), shots=list(sel)), open(OUT + 'joints.json', 'w'))
print('JOINT AUDIT: %d crops' % len(crops))
