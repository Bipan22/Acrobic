# Cut-out edge gate: black fringe / bright halo / green spill on alpha boundaries of every sprite, measured on the matte
# exactly as the engine prepares it (haze drop -> bleed -> close slivers -> clean_edges), BEFORE relighting (the rim light
# is a deliberate highlight). Ring = 2 px band just inside the alpha edge; reference = the same sprite 5-10 px inside,
# locally averaged, so dark clothing next to a dark edge is not a false alarm.
# Writes QA/sprite_edges.json + crops of the worst offenders; exit 1 if any sprite fails.
# Puppets (rigs.json in the job): each rig rendered at rest and with every hinge at +-ANG deg; gate = same edge metrics on the
# composite + seams/pinholes (alpha holes inside the silhouette) + floating fragments (extra alpha islands).
# usage: qa_sprites.py SPRITES_DIR QA_DIR [POSES.json]   (JOB_DIR set -> puppets from JOB_DIR/rigs.json too; without POSES
#        the puppets are tested at rest + every hinge at +-QA_RIG_ANGLE (default 6) as a warning-level pre-check)
import sys, os, glob, json, numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core as C

LIM = dict(dark=0.035, halo=0.030, spill=0.030)      # max fraction of ring pixels (calibrated on audited gymbans sprites)


def prep(path):
    im = np.asarray(Image.open(path).convert('RGBA'), np.float32) / 255.
    im[..., 3] = np.clip((im[..., 3] - .05) / .95, 0, 1)
    im = C.bleed(im); im[..., 3] = C.close_slivers(im[..., 3], 2)
    return C.clean_edges(im)


def measure(im):
    a = im[..., 3]; rgb = im[..., :3]
    L = rgb @ np.array([.2126, .7152, .0722], np.float32)
    solid = (a > .5).astype(np.uint8)
    e2 = cv2.erode(solid, np.ones((5, 5), np.uint8)); ring = (solid > 0) & (e2 == 0)
    i5 = cv2.erode(solid, np.ones((11, 11), np.uint8)); i10 = cv2.erode(solid, np.ones((21, 21), np.uint8))
    ref = ((i5 > 0) & (i10 == 0)).astype(np.float32)
    if ref.sum() < 50: ref = i5.astype(np.float32)
    num = cv2.GaussianBlur(L * ref, (0, 0), 7); den = cv2.GaussianBlur(ref, (0, 0), 7) + 1e-5
    Lr = num / den
    n = max(1, int(ring.sum())); ok = ring & (den > .02)
    dark = ok & (L < .45 * Lr) & (Lr > .15) & (L < .12)
    halo = ok & (L > Lr + .35) & (L > .85)
    spill = ring & (rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2]) > .08)
    return dict(ring_px=n, dark=float(dark.sum() / n), halo=float(halo.sum() / n), spill=float(spill.sum() / n)), dark | halo | spill


if __name__ == '__main__':
    SPD, QA = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'
    os.makedirs(QA + 'sprite_edges', exist_ok=True)
    res = {}; bad = []
    for p in sorted(glob.glob(SPD + '*.png')):
        n = os.path.basename(p)[:-4]; im = prep(p); m, mask = measure(im)
        m['pass'] = all(m[k] <= LIM[k] for k in LIM); res[n] = m
        if not m['pass']:
            bad.append(n)
            ys, xs = np.where(mask); cy, cx = int(np.median(ys)), int(np.median(xs))
            y0, x0 = max(0, cy - 150), max(0, cx - 150)
            crop = im[y0:y0 + 300, x0:x0 + 300]; bg = np.full(crop.shape[:2] + (3,), .5, np.float32)
            comp = crop[..., :3] * crop[..., 3:] + bg * (1 - crop[..., 3:])
            Image.fromarray((comp * 255).astype(np.uint8)).save(QA + 'sprite_edges/%s.png' % n)
        print('%-14s ring %6d  dark %.4f  halo %.4f  spill %.4f  %s' % (n, m['ring_px'], m['dark'], m['halo'], m['spill'], 'ok' if m['pass'] else 'FAIL'), flush=True)
    rigp = os.environ.get('JOB_DIR', '').rstrip('/') + '/rigs.json'
    pup = {}
    if os.environ.get('JOB_DIR') and os.path.exists(rigp):
        from styles import arena as G
        POSES = None
        if len(sys.argv) > 3:
            if sys.argv[3] == 'REST': POSES = []
            elif os.path.isdir(sys.argv[3]):         # blocks dir: poses logged by every render shard
                POSES = []
                for tf in glob.glob(sys.argv[3].rstrip('/') + '/timing_*.json'): POSES += [(n, [tuple(x) for x in a]) for n, a in json.load(open(tf)).get('poses', [])]
                POSES = sorted({(n, tuple(a)) for n, a in POSES}); print('poses used in the video:', len(POSES))
            else: POSES = json.load(open(sys.argv[3]))
        RIGS = json.load(open(rigp)); ANG0 = float(os.environ.get('QA_RIG_ANGLE', '6'))
        for name, rig in RIGS.items():
            P = G.Puppet(name, rig, 600)
            parts = [p_['name'] for p_ in rig['parts']]; ANG = float(rig.get('qa_angle', ANG0))
            from scipy import ndimage as nd
            base_a = P.base[..., 3] > .5
            piv = np.zeros(base_a.shape, np.uint8)
            for p_ in rig['parts']:      # seams open at hinges: count holes only within 3 disc radii of a pivot
                r_ = int(3 * p_.get('disc', .03) * base_a.shape[0]); cv2.circle(piv, (int(p_['pivot'][0] * base_a.shape[1]), int(p_['pivot'][1] * base_a.shape[0])), max(8, r_), 1, -1)
            def topo(a):
                py0, px0 = (a.shape[0] - piv.shape[0]) // 2, (a.shape[1] - piv.shape[1]) // 2
                near = np.zeros(a.shape, bool); near[py0:py0 + piv.shape[0], px0:px0 + piv.shape[1]] = piv[:a.shape[0] - py0, :a.shape[1] - px0] > 0
                holes = nd.binary_fill_holes(a) & ~a & near
                hl_, nh = nd.label(holes)
                edt = nd.distance_transform_edt(holes)
                # a seam is a THIN opening (<= 3 px half-width); a wide enclosed gap (arm touching the head) is real space
                hs = [v for i, v in enumerate(nd.sum(holes, hl_, range(1, nh + 1))) if nd.maximum(edt, hl_, i + 1) <= 3.0] if nh else []
                lab, nl = nd.label(a); sz = sorted(nd.sum(a, lab, range(1, nl + 1)), reverse=True) if nl else [0]
                return sum(1 for v in hs if v >= 4), sum(1 for v in sz[1:] if v > 30)
            ref = None
            if POSES is not None:     # poses actually drawn in the video (logged by render_shard.py), extremes first, <= 40
                used = [dict(p_) for n_, p_ in POSES if n_ == name and p_]
                used.sort(key=lambda d: -max(abs(v) for v in d.values()))
                used = used[:20] + used[20::max(1, len(used) // 20)][:20]
                cand = [('rest', {})] + [(','.join('%s%+.0f' % kv for kv in sorted(d.items())), d) for d in used]
            else:
                cand = [('rest', {})] + [('%s%+d' % (q, sg * ANG), {q: sg * ANG}) for q in parts for sg in (-1, 1)]
            for tag, ang in cand:
                comp = P.render(ang); m, mask = measure(np.ascontiguousarray(comp, dtype=np.float32))
                a = comp[..., 3] > .5
                holes, frags = topo(a)
                if ref is None:
                    ref = (holes, frags)
                    # at rest the rig must reproduce the source silhouette: no pixel of the source matte (2 px in) may drop out
                    pad = (a.shape[0] - base_a.shape[0]) // 2, (a.shape[1] - base_a.shape[1]) // 2
                    inner = cv2.erode(base_a.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    sub = a[pad[0]:pad[0] + base_a.shape[0], pad[1]:pad[1] + base_a.shape[1]]
                    lost = int((inner[:sub.shape[0], :sub.shape[1]] & ~sub).sum()) if sub.shape == base_a.shape else 0
                else: lost = 0
                seams = max(0, holes - ref[0]) + (1 if lost > 20 else 0); extra = max(0, frags - ref[1])
                m.update(new_holes=int(max(0, holes - ref[0])), rest_dropout_px=lost, new_fragments=int(extra))
                m['pass'] = m['dark'] <= LIM['dark'] and m['spill'] <= LIM['spill'] and seams == 0 and extra == 0
                pup['%s %s' % (name, tag)] = m
                if not m['pass']:
                    bad.append('puppet %s %s' % (name, tag))
                    Image.fromarray((np.clip(comp[..., :3] * comp[..., 3:] + .5 * (1 - comp[..., 3:]), 0, 1) * 255).astype(np.uint8)).save(
                        QA + 'sprite_edges/pup_%s_%s.png' % (name, tag.replace('+', 'p').replace('-', 'm')))
                print('puppet %-10s %-10s dark %.4f spill %.4f new_holes %d rest_dropout %d new_frags %d %s' % (name, tag, m['dark'], m['spill'], m['new_holes'], lost, extra, 'ok' if m['pass'] else 'FAIL'), flush=True)
    out = dict(result='FAIL' if bad else 'PASS', limits=LIM, failed=bad, sprites=res, puppets=pup)
    json.dump(out, open(QA + 'sprite_edges.json', 'w'), indent=1)
    if bad: print('::error::CUT-OUT EDGE GATE FAILED: ' + ', '.join(bad)); sys.exit(1)
    print('sprite edge gate PASS (%d sprites)' % len(res))
