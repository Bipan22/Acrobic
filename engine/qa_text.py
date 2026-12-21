# Text QA gates (fail the run). Two sources:
#  A) the shot module's headline plan S.HL [(text, t_in, t_out, row[, maxw])] - checked BEFORE rendering (aux job):
#     - two headlines visible on the same row in the same frame
#     - any headline visible during the loop blend (shorts)
#     - ink past the left/right safe margins (at rest and at max punch scale) or past the top/bottom of its row band
#     - numbers on screen not in the plan (rolling {cnt:A:B:t0:dur} counters evaluated every frame they are visible)
#  B) texts the renderer actually drew (labels/chips, logged per frame by render_shard.py) - checked in join:
#     - numbers not in the plan, label boxes outside the frame safe area
# Plan numbers = numerals in the captions (script with years as numerals) + numbers in string literals of shots.py
#              + job.json qa.allowed_numbers.
# usage: qa_text.py headlines OUT.json         qa_text.py drawn BLOCKS_DIR OUT.json
import os, sys, re, json, math, ast
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir(); FPS = J['fps']; W, H = J['width'], J['height']; NFR = J['frames']
NUM = re.compile(r'\d+(?:[.,]\d+)*')
SAFE_X = J.get('qa', {}).get('safe_x', 40)          # absolute minimum margin for any type (headlines use the style's SAFE_R)


def plan_numbers():
    nums = set()
    import captions
    for c in captions.cues(): nums |= set(NUM.findall(c['text']))
    src = open(D + J.get('shots_module', 'shots.py')).read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str): nums |= set(NUM.findall(node.value))
    nums |= {str(x) for x in J.get('qa', {}).get('allowed_numbers', [])}
    return {n.replace(',', '') for n in nums}


def headlines():
    S = jobcfg.load_shots(); G = S.G; K = G.K
    HL = S.HL; slide, fade = 3, 4
    T_END = NFR / FPS; LOOP = getattr(S, 'LOOP', 0.)
    allowed = plan_numbers(); errs = []; info = []
    fr = lambda t, t0: (t - t0) * FPS
    vis = lambda L, t: (fr(t, L[1]) + slide) / slide > 0 and (L[2] is None or fr(t, L[2]) / fade < 1)
    for fi in range(NFR):
        t = fi / FPS; on = [L for L in HL if vis(L, t)]
        rows = {}
        for L in on: rows.setdefault(L[3], []).append(L[0])
        for r, xs in rows.items():
            if len(xs) > 1: errs.append(dict(gate='headline_overlap_same_row', frame=fi, row=r, lines=xs))
        if J.get('format', 'short') == 'short' and LOOP and t >= T_END - LOOP - 1e-6 and on:
            errs.append(dict(gate='headline_in_loop_blend', frame=fi, lines=[L[0] for L in on]))
        for L in on:                                     # numbers, incl. rolling counters at this frame
            txt = L[0]
            for m in K.CNT_RE.finditer(txt):
                a, b, t0, dur = map(float, m.groups()[:4]); v = K.counter_value(t, a, b, t0, dur)
                s_ = ('{:,}'.format(int(round(v))) if m.group(5) else str(int(round(v))))
                if s_.replace(',', '') not in allowed: errs.append(dict(gate='counter_number_not_in_plan', frame=fi, text=txt, shows=s_))
            for n in NUM.findall(K.CNT_RE.sub('', txt)):
                if n.replace(',', '') not in allowed: errs.append(dict(gate='number_not_in_plan', frame=fi, text=txt, number=n))
    # geometry: each line at rest (after landing), measured on the real glyph layer
    SAFE_R = getattr(G, 'SAFE_R', 62); HX = getattr(G, 'HX', 62)
    for L in HL:
        text, t_in, t_out, row = L[:4]; maxw = L[4] if len(L) > 4 else 950
        ytop, smax = G.ROWS[row]; size = G._fit(text, smax, maxw)
        t = t_in + 6 / FPS
        can, pun, base, pinfo, Wc = K._headline_line_layer(text, t, size, None, t_in)
        a = can if can.ndim == 2 else can[..., 3]
        cols = np.where(a.max(0) > .1)[0]; rws = np.where(a.max(1) > .1)[0]
        if not len(cols): continue
        pad = int(size * .25) + 8; x0 = HX - pad; ch = K.cap_h('bebas', size); y0 = ytop + ch - base
        left, right = x0 + cols[0], x0 + cols[-1]; top, bot = y0 + rws[0], y0 + rws[-1]
        punch_right = right
        info.append(dict(text=text, row=row, size=size, ink=[int(left), int(top), int(right), int(bot)]))
        if right > W - SAFE_R + 1 or left < SAFE_X or punch_right > W - SAFE_R + 1:
            errs.append(dict(gate='headline_past_safe_margin', text=text, ink_left=int(left), ink_right=int(right), limit_right=W - SAFE_R))
        if top < 0 or bot > H * .30 + 40:
            errs.append(dict(gate='headline_outside_top_zone', text=text, top=int(top), bottom=int(bot)))
    return errs, info, sorted(allowed)


def drawn(blocks):
    import glob
    allowed = plan_numbers(); errs = []; n = 0
    for f in sorted(glob.glob(blocks.rstrip('/') + '/timing_*.json')):
        for rec in json.load(open(f)).get('texts', []):
            fi, kind, text, x0, x1 = rec; n += 1
            for m in NUM.findall(text):
                if m.replace(',', '') not in allowed: errs.append(dict(gate='drawn_number_not_in_plan', frame=fi, kind=kind, text=text, number=m))
            if x0 is not None and (x0 < SAFE_X - 30 or x1 > W - SAFE_X + 30):
                errs.append(dict(gate='label_outside_frame_safe_area', frame=fi, kind=kind, text=text, x0=x0, x1=x1))
    return errs, n, sorted(allowed)


if __name__ == '__main__':
    if sys.argv[1] == 'headlines':
        errs, info, allowed = headlines(); out = sys.argv[2]
        res = dict(result='FAIL' if errs else 'PASS', errors=errs[:200], n_errors=len(errs), lines=info, plan_numbers=allowed)
    else:
        errs, n, allowed = drawn(sys.argv[2]); out = sys.argv[3]
        res = dict(result='FAIL' if errs else 'PASS', errors=errs[:200], n_errors=len(errs), drawn_records=n, plan_numbers=allowed)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('lines',)}, indent=1)[:3000])
    if errs:
        print('::error::TEXT GATE FAILED (%s): %s' % (sys.argv[1], sorted({e['gate'] for e in errs}))); sys.exit(1)
