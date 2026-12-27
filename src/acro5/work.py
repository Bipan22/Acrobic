"""Render-side commands: plan the matrix, render a frame range into GOP-aligned MP4 segments, assemble.

matrix : time a few real frames on this runner, then R = clamp(ceil(cost / target), 1, max_runners). Each
         runner gets ONE contiguous, GOP-aligned frame range (no single-frame chunks, audit Render #11).
work   : one runner renders its range with N processes (fork AFTER loading the timeline once: audit P2);
         each process writes one MP4 segment (closed GOP, explicit BT.709) and its frame hashes.
assemble: checks every segment's packet count, joins them by stream copy with the mastered audio, verifies.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time

from . import encode as ENC

_TL = None
_R = None


def _init(tl_path, root):
    global _TL, _R
    from .render import Renderer
    _TL = json.load(open(tl_path))
    _R = Renderer(_TL, root)


def _warm(first_frame: int):
    """Build the pure caches ONCE in the parent (font instances, glyph masks, keyed assets, textures) so the
    forked workers inherit them instead of each rebuilding them (measured: ~10 s per process on run 2)."""
    from .prep import load_asset
    for a in _TL['assets'].values():
        load_asset(a, _R.root)
    for s in _TL['shots']:
        for t in s['text']:
            for w in t['words']:
                _R._word_mask(w)
    _R.frame(first_frame)


def gop_ranges(a: int, b: int, parts: int, gop: int):
    """Split [a, b) into <= parts contiguous ranges whose inner boundaries are multiples of gop."""
    blocks = [a] + list(range((a // gop + 1) * gop, b, gop))
    per = max(1, math.ceil(len(blocks) / parts))
    out = []
    for i in range(0, len(blocks), per):
        s = blocks[i]
        e = blocks[i + per] if i + per < len(blocks) else b
        out.append((s, e))
    return out


def matrix(tl_path: str, root: str, max_runners: int, target_s: float, bench: int, procs: int, setup_s: float):
    _init(tl_path, root)
    N = _TL['frames']
    sample = sorted({int(N * (i + 0.5) / bench) for i in range(bench)})
    t0 = time.time()
    for f in sample:
        _R.frame(f)
    per_frame = (time.time() - t0) / len(sample)
    cost = per_frame * N                     # core-seconds
    # wall(R) = setup + cost / (procs * R); choose the smallest R whose render part fits target_s
    R = max(1, min(max_runners, math.ceil(cost / (procs * max(target_s, 1.0)))))
    gop = _TL['gop']
    ranges = gop_ranges(0, N, R, gop)
    inc = [{'runner': i, 'start': s, 'end': e} for i, (s, e) in enumerate(ranges)]
    est = {'frames': N, 'bench_frames': sample, 'sec_per_frame_1core': round(per_frame, 3),
           'core_seconds': round(cost, 1), 'runners': len(inc), 'procs_per_runner': procs,
           'est_render_wall_s': round(cost / (procs * len(inc)), 1), 'setup_s_assumed': setup_s}
    return {'include': inc}, est


def _render_range(args):
    a, b, seg, gop = args
    W, H, fps = _TL['width'], _TL['height'], _TL['fps']
    p = ENC.open_segment(seg, W, H, fps, gop)
    hashes = {}
    t0 = time.time()
    for f in range(a, b):
        fr = _R.frame(f)
        hashes[f] = hashlib.sha256(fr.tobytes()).hexdigest()[:16]
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    err = p.stderr.read().decode()
    if p.wait():
        raise RuntimeError(f'ffmpeg failed on segment {a}-{b}: {err}')
    return a, b, seg, hashes, round(time.time() - t0, 2)


def work(tl_path: str, root: str, start: int, end: int, out_dir: str, procs: int):
    _init(tl_path, root)
    os.makedirs(out_dir, exist_ok=True)
    gop = _TL['gop']
    sub = gop_ranges(start, end, procs, gop)
    jobs = [(s, e, os.path.join(out_dir, f'seg_{s:06d}_{e:06d}.mp4'), gop) for s, e in sub]
    t0 = time.time()
    _warm(start)
    t_warm = round(time.time() - t0, 2)
    with mp.get_context('fork').Pool(len(jobs)) as pool:     # fork after the timeline is loaded once
        res = pool.map(_render_range, jobs)
    rep = {'range': [start, end], 'segments': [], 'wall_s': round(time.time() - t0, 2), 'warm_s': t_warm, 'timeline': _TL['hash']}
    for a, b, seg, hs, dt in res:
        v = ENC.probe_video(seg)
        ok = v['packets'] == b - a
        rep['segments'].append({'file': os.path.basename(seg), 'start': a, 'end': b, 'packets': v['packets'], 'ok': ok,
                                'seconds': dt, 'frame_hashes': hs})
        if not ok:
            raise SystemExit(f'segment {seg}: {v["packets"]} packets, expected {b - a}')
    json.dump(rep, open(os.path.join(out_dir, f'report_{start:06d}.json'), 'w'), indent=1)
    return rep


def assemble(tl_path: str, seg_dir: str, audio: str | None, out: str) -> dict:
    tl = json.load(open(tl_path))
    reps = []
    for root_, _, files in os.walk(seg_dir):
        for fn in files:
            if fn.startswith('report_') and fn.endswith('.json'):
                r = json.load(open(os.path.join(root_, fn)))
                for s in r['segments']:
                    s['path'] = os.path.join(root_, s['file'])
                reps.append(r)
    segs = sorted((s for r in reps for s in r['segments']), key=lambda s: s['start'])
    problems = []
    if any(r['timeline'] != tl['hash'] for r in reps):
        problems.append('a segment was rendered from a different timeline (stale or mixed artifacts)')
    pos = 0
    for s in segs:
        if s['start'] != pos:
            problems.append(f'segment gap/overlap at frame {pos} (next segment starts {s["start"]})')
        pos = s['end']
    if pos != tl['frames']:
        problems.append(f'segments cover {pos} frames, timeline has {tl["frames"]}')
    if problems:
        raise SystemExit('assemble refused: ' + '; '.join(problems))
    ENC.concat([s['path'] for s in segs], out, audio)
    return {'segments': len(segs), 'runners': len(reps), 'runner_wall_s': [r['wall_s'] for r in reps]}


def still_frames(tl: dict, frames: str) -> set:
    """'auto' = the middle of every shot + the moment each text item is fully in; 'peak' = the frame where a hanging
    part swings furthest; numbers = those frames. Combine with commas: '0,auto,peak'."""
    fs = set()
    for tok in [x.strip() for x in frames.split(',') if x.strip()]:
        if tok == 'auto':
            for s in tl['shots']:
                fs.add((s['start'] + s['end']) // 2)
                for t in s['text']:
                    full_in = t['at'] + math.ceil(((len(t['words']) - 1) * t['stagger_s'] + t['enter_s']) * tl['fps']) + 2
                    fs.add(min(full_in, t['until'] - 1 - math.ceil(t['exit_s'] * tl['fps'])))
        elif tok == 'peak':
            best = None
            for s in tl['shots']:
                for e in s['elements']:
                    for arr in e['follow'].values():
                        for k, v in enumerate(arr):
                            f = s['live'][0] + k
                            if s['start'] <= f < s['end'] and (best is None or abs(v) > best[0]):
                                best = (abs(v), f)
            if best:
                fs.add(best[1])
        else:
            fs.add(int(tok))
    return {f for f in fs if 0 <= f < tl['frames']}


def stills(tl_path: str, root: str, frames: str, out_dir: str) -> list:
    """Approval stills: render chosen frames as PNG (no video). 'auto' = the middle of every shot and the moment
    each text item is fully in."""
    _init(tl_path, root)
    os.makedirs(out_dir, exist_ok=True)
    fl = sorted(still_frames(_TL, frames))
    from PIL import Image
    out = []
    for f in fl:
        p = os.path.join(out_dir, f'still_{f:05d}.png')
        Image.fromarray(_R.frame(f)).save(p)
        out.append(p)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    m = sp.add_parser('matrix')
    m.add_argument('--timeline', required=True)
    m.add_argument('--max-runners', type=int, default=8)
    m.add_argument('--min-runners', type=int, default=1)
    m.add_argument('--target-s', type=float, default=60)
    m.add_argument('--bench', type=int, default=3)
    m.add_argument('--procs', type=int, default=4)
    m.add_argument('--setup-s', type=float, default=30)
    m.add_argument('--out', default='matrix.json')
    w = sp.add_parser('work')
    w.add_argument('--timeline', required=True)
    w.add_argument('--start', type=int, required=True)
    w.add_argument('--end', type=int, required=True)
    w.add_argument('--out', required=True)
    w.add_argument('--procs', type=int, default=4)
    st = sp.add_parser('stills')
    st.add_argument('--timeline', required=True)
    st.add_argument('--frames', default='auto')
    st.add_argument('--out', required=True)
    s = sp.add_parser('assemble')
    s.add_argument('--timeline', required=True)
    s.add_argument('--segments', required=True)
    s.add_argument('--audio', default='')
    s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    root = os.environ.get('ACRO5_ROOT', os.getcwd())
    if a.cmd == 'matrix':
        mx, est = matrix(a.timeline, root, max(a.max_runners, 1), a.target_s, a.bench, a.procs, a.setup_s)
        if len(mx['include']) < a.min_runners:                 # e.g. to prove the matrix with >1 runner
            N = est['frames']
            rr = gop_ranges(0, N, a.min_runners, json.load(open(a.timeline))['gop'])
            mx = {'include': [{'runner': i, 'start': x, 'end': y} for i, (x, y) in enumerate(rr)]}
            est['runners'] = len(rr)
            est['note'] = f'raised to min_runners={a.min_runners}'
        json.dump({'matrix': mx, 'estimate': est}, open(a.out, 'w'), indent=1)
        print(json.dumps(est))
        gh = os.environ.get('GITHUB_OUTPUT')
        if gh:
            with open(gh, 'a') as f:
                f.write('matrix=' + json.dumps(mx) + '\n')
                f.write(f"runners={len(mx['include'])}\n")
    elif a.cmd == 'work':
        rep = work(a.timeline, root, a.start, a.end, a.out, a.procs)
        print(json.dumps({k: v for k, v in rep.items() if k != 'segments'} | {'segments': [(s['start'], s['end'], s['seconds']) for s in rep['segments']]}))
    elif a.cmd == 'stills':
        print(json.dumps(stills(a.timeline, root, a.frames, a.out)))
    else:
        r = assemble(a.timeline, a.segments, a.audio or None, a.out)
        print(json.dumps(r))


if __name__ == '__main__':
    sys.exit(main())
