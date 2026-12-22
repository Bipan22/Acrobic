# Gates. Any failure fails the run with a readable report (work/qa/gates_<stage>.json + ::error:: lines).
#  prep:  ocr (no garbled text in footage/stills; our graphics are not in these frames), safe_zone (no text in the top 8 %,
#         bottom 25 % or right 12 %), stamp_overlap, frame0_motion, cadence (a visual change at least every 2.5 s),
#         vo_gaps (sentence gaps 120-250 ms, no gap > 0.6 s, VO inside the picture), readcheck (Lemo reading time)
#  final: video (frames, 1080x1920, 30 fps, H.264 yuv420p, AAC 48 kHz, faststart, A/V length), frame0_motion on the master
# usage: gates.py prep | gates.py final OUT_DIR
import difflib, json, os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

VOWEL = re.compile('[AEIOUY]')


def g_ocr(J, W_):
    from rapidocr_onnxruntime import RapidOCR
    import cv2
    ocr = RapidOCR(); allow = [a.upper() for a in J.get('ocr_allow', [])]
    rows, bad, notes = [], [], []
    for s, f0, f1 in cfg.shot_frames(J):
        n = f1 - f0; picks = sorted(set([0, n - 1] + list(range(0, n, 15))))
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', W_ + 'shots/%s.mp4' % s['id'], '-vf',
                            "select='%s',scale=720:1280" % '+'.join('eq(n\\,%d)' % p for p in picks), '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                           capture_output=True, check=True)
        frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, 1280, 720, 3)
        for p, fr in zip(picks, frames):
            res, _ = ocr(fr)
            for box, text, score in (res or []):
                t = re.sub('[^A-Z0-9]', '', text.upper()); h = (max(q[1] for q in box) - min(q[1] for q in box)) * 1.5
                if len(t) < 3 or h < 18: continue           # tiny print is unreadable on a phone either way
                rest = t
                for a in sorted(allow, key=len, reverse=True):
                    a = re.sub('[^A-Z0-9]', '', a)
                    for v in {a, a.replace('O', '0'), a.replace('I', '1')}: rest = rest.replace(v, '')
                score = float(score)
                near = any(difflib.SequenceMatcher(None, t, re.sub('[^A-Z0-9]', '', a)).ratio() >= 0.7 for a in allow)   # stylised real signage
                garbled = (len(rest) >= 3 and not rest.isdigit() and not near
                           and (score < 0.6 or (not VOWEL.search(rest) and score < 0.85)))
                strict = (s.get('source') in ('flow', 'stock') or J['sources'].get(s.get('src'), {}).get('kind') in ('stock', 'ai')
                          or J.get('ocr_strict', False))
                rows.append(dict(shot=s['id'], source=s.get('source'), frame=p, text=text, score=round(score, 3), height_px=round(h), garbled=garbled, gating=strict))
                if garbled and strict: bad.append('%s f%d %r (%.2f)' % (s['id'], p, text, score))
                elif garbled: notes.append('%s f%d %r (%.2f)' % (s['id'], p, text, score))
    json.dump(rows, open(W_ + 'qa/ocr.json', 'w'), indent=0)
    # real camera footage (archive) and real photos carry real signage that OCR misreads when stylised: listed, not gating.
    # AI clips (flow) and stock clips gate: garbled lettering there is exactly the artefact this check exists for.
    return not bad, dict(detections=len(rows), garbled=bad[:30], advisory_real_footage=notes[:30])


def g_layout(J, W_):
    L = json.load(open(W_ + 'layout.json')); S = J['safe']; tol = 2
    out_safe, overlap, unplaced = {}, {}, set()
    inter = lambda a, b: not (a['x1'] <= b['x0'] or b['x1'] <= a['x0'] or a['y1'] <= b['y0'] or b['y1'] <= a['y0'])
    for fr in L['frames']:
        bx = [b for b in fr['boxes'] if b.get('op', 1) >= 0.5]    # a box still fading/flying in under 50 % opacity is motion, not text
        for b in bx:
            if b['x0'] < S['x0'] - tol or b['y0'] < S['y0'] - tol or b['x1'] > S['x1'] + tol or b['y1'] > S['y1'] + tol:
                out_safe.setdefault(b['id'], dict(frame=fr['f'], box=[round(b[k]) for k in ('x0', 'y0', 'x1', 'y1')]))
            if b['kind'] == 'stamp' and b.get('placed') is False: unplaced.add(b['id'])
        for a in [b for b in bx if b['kind'] == 'stamp']:
            for b in bx:
                if b['id'] != a['id'] and inter(a, b): overlap.setdefault(a['id'] + '/' + b['id'], fr['f'])
    return (dict(safe_zone=(not out_safe, dict(outside=out_safe, safe=S)),
                 stamp_overlap=(not overlap and not unplaced, dict(overlaps=overlap, no_clear_space=sorted(unplaced)))), L)


def g_frame0(J, W_, L):
    s = J['shots'][0]
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', W_ + 'shots/%s.mp4' % s['id'], '-frames:v', '3', '-vf', 'scale=270:480,format=gray',
                        '-f', 'rawvideo', '-'], capture_output=True, check=True)
    f = np.frombuffer(r.stdout, np.uint8).reshape(-1, 480, 270).astype(np.float32)
    d = float(np.abs(f[2] - f[0]).mean())
    gfx0 = [h['id'] for h in L['hits'] if h['t0'] <= 0 < h['t1']]
    ok = d > 1.0 or bool(gfx0)
    return ok, dict(footage_diff_f0_f2=round(d, 2), graphics_moving_at_frame0=gfx0)


def g_cadence(J, L):
    fps = J['fps']; end = cfg.total_frames(J) / fps
    ev = [a / fps for s, a, b in cfg.shot_frames(J)]
    for h in L['hits']:
        ev += [max(0, h['t0']), h['hit'], min(end, h['t1'] - 0.3)] + h['ticks']
    ev = sorted(set(round(min(end, max(0, x)), 3) for x in ev + [end]))
    gaps = [(round(b - a, 2), a, b) for a, b in zip(ev, ev[1:])]
    worst = max(gaps)
    return worst[0] <= 2.5, dict(max_gap_s=worst[0], at=[worst[1], worst[2]], changes=len(ev))


def g_vo(J, W_):
    S = json.load(open(W_ + 'sents.json')); Wd = json.load(open(W_ + 'words.json')); end = cfg.total_frames(J) / J['fps']
    sg = [round(b['start'] - a['end'], 3) for a, b in zip(S, S[1:])]
    wg = [round(b['start'] - a['end'], 3) for a, b in zip(Wd, Wd[1:])]
    probs = []
    if any(g < 0.115 or g > 0.255 for g in sg): probs.append('sentence gap outside 120-250 ms: %s' % sg)
    if wg and max(wg) > 0.6: probs.append('VO gap %.2fs > 0.6 s' % max(wg))
    if S[-1]['end'] > end - 0.1: probs.append('VO ends at %.2fs, picture ends at %.2fs' % (S[-1]['end'], end))
    if S[0]['start'] > 1.0: probs.append('VO starts late (%.2fs)' % S[0]['start'])
    return not probs, dict(sentence_gaps=sg, max_word_gap=max(wg) if wg else 0, vo_end=S[-1]['end'], picture_end=end, problems=probs)


def g_read(J, W_):
    R = dict(cps=15, pad=1.5, min=1.5); R.update(J.get('readcheck', {}))
    film = W_ + 'film/'
    cfg.run(['node', cfg.REPO + '/engine/gfx/frames.mjs', '--data', W_ + 'gfx.json', '--film-only', film])
    r = subprocess.run(['node', cfg.REPO + '/engine/gfx/vendor/lemo/core/render/readcheck.mjs', film, '--size', '1080x1920',
                        '--latin-cps', str(R['cps']), '--pad', str(R['pad']), '--min', str(R['min'])], capture_output=True, text=True, timeout=900)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    return r.returncode == 0, dict(rule=R, lines=lines, stderr=r.stderr[-300:] if r.returncode == 2 else '')


def report(stage, checks, W_):
    os.makedirs(W_ + 'qa', exist_ok=True)
    res = dict(result='PASS' if all(v[0] for v in checks.values()) else 'FAIL', checks={k: dict(ok=v[0], **v[1]) for k, v in checks.items()})
    json.dump(res, open(W_ + 'qa/gates_%s.json' % stage, 'w'), indent=1)
    for k, v in checks.items(): print('%-14s %s  %s' % (k, 'PASS' if v[0] else 'FAIL', json.dumps(v[1])[:300]))
    if res['result'] != 'PASS':
        print('::error::GATES (%s) FAILED: %s' % (stage, ', '.join(k for k, v in checks.items() if not v[0]))); sys.exit(1)


def prep():
    J = cfg.load(); W_ = cfg.work_dir(); os.makedirs(W_ + 'qa', exist_ok=True)
    lay, L = g_layout(J, W_)
    checks = dict(ocr=g_ocr(J, W_), **lay, frame0_motion=g_frame0(J, W_, L), cadence=g_cadence(J, L), vo_gaps=g_vo(J, W_), readcheck=g_read(J, W_))
    report('prep', checks, W_)


def final(out):
    J = cfg.load(); W_ = cfg.work_dir(); out = out.rstrip('/') + '/'; f = out + 'final.mp4'; N = cfg.total_frames(J)
    pr = json.loads(cfg.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries',
                             'stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,sample_rate,channels,duration', '-of', 'json', f]).stdout)['streams']
    v = next(s for s in pr if s['codec_type'] == 'video'); a = next((s for s in pr if s['codec_type'] == 'audio'), {})
    head = open(f, 'rb').read(64 * 1024)
    vd, ad = float(v.get('duration', 0)), float(a.get('duration', 0) or 0)
    ok = dict(frames=int(v['nb_read_frames']) == N, size=(v['width'], v['height']) == (1080, 1920), fps=v['r_frame_rate'] == '30/1',
              h264_yuv420p=v['codec_name'] == 'h264' and v['pix_fmt'] == 'yuv420p', aac_48k=a.get('codec_name') == 'aac' and a.get('sample_rate') == '48000',
              faststart=head.find(b'moov') >= 0 and (head.find(b'mdat') < 0 or head.find(b'moov') < head.find(b'mdat')), av_length=abs(vd - ad) < 0.05)
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-frames:v', '3', '-vf', 'scale=270:480,format=gray', '-f', 'rawvideo', '-'], capture_output=True, check=True)
    fr = np.frombuffer(r.stdout, np.uint8).reshape(-1, 480, 270).astype(np.float32); d0 = float(np.abs(fr[2] - fr[0]).mean())
    checks = dict(video=(all(ok.values()), dict(ok, frames_expected=N, frames_found=int(v['nb_read_frames']), video_s=vd, audio_s=ad)),
                  frame0_motion=(d0 > 1.0, dict(master_diff_f0_f2=round(d0, 2))))
    report('final', checks, W_)


if __name__ == '__main__':
    prep() if sys.argv[1] == 'prep' else final(sys.argv[2])
