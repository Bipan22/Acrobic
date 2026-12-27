"""QA gate on the FINAL file. Every check is a measurement; failures stop the run (they used to only print).

Structure : packets == timeline frames (ffprobe -count_packets), PTS regular, DTS increasing, first PTS 0,
            no MP4 edit list, faststart, H.264 High yuv420p, all four BT.709 / tv tags.
Colour    : sample frames decoded WITH an explicit BT.709 matrix (as YouTube reads it) vs the renderer's own
            frames: mean CIEDE2000 on an area-downscaled image (removes chroma subsampling) must be < 1.5.
Chroma    : no frame dominated by un-keyed green screen (audit A3).
Audio     : integrated -14 +/- 1 LUFS and true peak <= -1 dBTP measured on the final file; audio length within
            one frame of the video.
Outputs   : qa_report.json, text_report.md (every on-screen string, its word, entrance vs spoken frame, hold,
            rule checks, every sound and the action it belongs to), contact_sheet.png.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np

from . import colour as C
from . import encode as ENC
from .schema import WORD_RE  # noqa: F401  (kept for report symmetry)


def decode_frames(path: str, frames: list[int], W: int, H: int) -> dict:
    sel = '+'.join(f'eq(n\\,{f})' for f in frames)
    raw = subprocess.run([ENC.FF, '-v', 'error', '-i', path, '-vf', f"select='{sel}',{C.DECODE_VF}", '-vsync', '0',
                          '-f', 'rawvideo', '-'], capture_output=True, check=True, timeout=600).stdout
    n = len(raw) // (W * H * 3)
    arr = np.frombuffer(raw[:n * W * H * 3], np.uint8).reshape(n, H, W, 3)
    return {f: arr[i] for i, f in enumerate(sorted(frames)[:n])}


def mean_de(a: np.ndarray, b: np.ndarray) -> float:
    sa = cv2.resize(a, (a.shape[1] // 8, a.shape[0] // 8), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, (b.shape[1] // 8, b.shape[0] // 8), interpolation=cv2.INTER_AREA)
    la, lb = C.srgb8_to_lab(sa.reshape(-1, 3)), C.srgb8_to_lab(sb.reshape(-1, 3))
    idx = np.random.default_rng(0).choice(len(la), size=min(3000, len(la)), replace=False)
    return float(np.mean([C.de2000(la[i], lb[i]) for i in idx]))


def text_report(tl: dict, sound: dict | None) -> tuple[str, list]:
    fps = tl['fps']
    rows, probs = [], []
    for s in tl['shots']:
        for t in s['text']:
            d = t['at'] - t['word_frame']
            hold = (t['until'] - t['at']) / fps
            checks = []
            if t['text'].rstrip().endswith('.'):
                checks.append('FULL STOP')
            if any(c in t['text'] for c in '\u2018\u2019\u201c\u201d'):
                checks.append('CURLY QUOTE')
            if '\u00b7' in t['text']:
                checks.append('MIDDLE DOT')
            for w in t['words']:
                if C.banned_warm(w['color']):
                    checks.append(f'BANNED COLOUR {w["color"]}')
            if d < 0:
                checks.append(f'EARLY by {-d} frames')
            if d / fps > 0.25:
                checks.append(f'LATE by {d / fps:.2f} s')
            if t['role'] == 'label' and t['size'] < 52 * min(tl['width'], tl['height']) / 1080 - 0.01:
                checks.append(f'LABEL {t["size"]:.0f} px < 52')
            probs += [f'{s["id"]}: {t["text"]!r}: {c}' for c in checks]
            rows.append(f'| {s["id"]} | {t["role"]} | {t["text"]} | {t["at"]} ({t["at"] / fps:.2f} s) | {t["word_frame"]} | '
                        f'{d:+d} f | {hold:.2f} s | {t["size"]:.0f} px | {", ".join(sorted({w["color"] for w in t["words"]}))} | '
                        f'{"OK" if not checks else "; ".join(checks)} |')
    md = ['# Text QA report', '', f'Timeline `{tl["hash"][:16]}`, plan `{tl["plan_id"]}` ({tl["kind"]}), {tl["frames"]} frames @ {fps} fps', '',
          'Rules checked per string: no full stop, straight apostrophes, colon not middle dot, no orange/yellow/gold/amber, '
          'enters ON its spoken word (never early, <= 0.25 s late), labels >= 52 px at 1080.', '',
          '| shot | role | text | enters (frame) | word spoken (frame) | delta | on screen | size | colours | result |',
          '|---|---|---|---|---|---|---|---|---|---|'] + rows
    md += ['', '## Sound (measured, not listened to)', '']
    if sound:
        md.append(f'Voice RMS {sound.get("voice_rms_db")} dBFS. Music: none (rule).')
        md.append('')
        md.append('| frame | shot | on-screen action | element | category | recording id | dB under voice |')
        md.append('|---|---|---|---|---|---|---|')
        for c in sound.get('cues', []):
            md.append(f'| {c["frame"]} | {c["shot"]} | {c["action"]} | {c["element"]} | {c["cat"]} | {c["id"]} | {c["level_db_under_voice"]} |')
        if sound.get('ambience'):
            md.append(f'\nAmbience: {sound["ambience"]}')
        ids = [c['id'] for c in sound.get('cues', [])]
        if len(ids) != len(set(ids)):
            probs.append('the same recording is used twice')
        m = sound.get('master', {}).get('final')
        if m:
            md.append(f'\nMaster: I {m["I"]} LUFS, true peak {m["TP"]} dBTP, LRA {m["LRA"]} LU')
    else:
        md.append('No sound log.')
    return '\n'.join(md) + '\n', probs


def contact_sheet(path: str, out: str, frames: int, fps: int):
    every = max(1, frames // 40)
    subprocess.run([ENC.FF, '-v', 'error', '-y', '-i', path, '-vf',
                    f"drawtext=text='%{{n}}':x=20:y=20:fontsize=72:fontcolor=white:box=1:boxcolor=black@0.6,select='not(mod(n\\,{every}))',{C.DECODE_VF},scale=216:-2,tile=8x5",
                    '-frames:v', '1', '-vsync', '0', out], check=False, timeout=600)
    if not os.path.exists(out):   # drawtext needs fontconfig; fall back to plain tiles
        subprocess.run([ENC.FF, '-v', 'error', '-y', '-i', path, '-vf', f"select='not(mod(n\\,{every}))',{C.DECODE_VF},scale=216:-2,tile=8x5",
                        '-frames:v', '1', '-vsync', '0', out], check=True, timeout=600)


def run(tl_path: str, final: str, out_dir: str, root: str, sound_json: str | None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    tl = json.load(open(tl_path))
    N, fps, W, H = tl['frames'], tl['fps'], tl['width'], tl['height']
    rep: dict = {'timeline': tl['hash'], 'plan': tl['plan_id'], 'kind': tl['kind'], 'checks': {}, 'problems': []}
    v = ENC.probe_video(final)
    rep['video'] = v
    chk = rep['checks']
    chk['frame_count_exact'] = v['packets'] == N
    chk['pts_regular'] = v['pts_regular']
    chk['dts_increasing'] = v['dts_increasing']
    chk['first_pts_zero'] = v['first_pts_s'] == 0
    chk['no_edit_list'] = not v['has_edit_list']
    chk['faststart'] = v['faststart']
    chk['h264_high_yuv420p'] = v['codec'] == 'h264' and v['pix_fmt'] == 'yuv420p' and 'High' in (v['profile'] or '')
    chk['bt709_tags_all_four'] = v['tags'] == ['bt709', 'tv', 'bt709', 'bt709']
    chk['size'] = v['size'] == f'{W}x{H}'
    # colour: decode as YouTube would and compare with the renderer's own frames
    from .render import Renderer
    R = Renderer(tl, root)
    sample = sorted({int(N * q) for q in (0.1, 0.35, 0.6, 0.85)})
    dec = decode_frames(final, sample, W, H)
    des = {f: round(mean_de(R.frame(f), dec[f]), 3) for f in sample if f in dec}
    rep['colour_mean_dE2000'] = des
    chk['colour_dE_below_1.5'] = bool(des) and max(des.values()) < 1.5
    # chroma green frames
    every = sorted(set(range(0, N, max(1, N // 24))))
    dec2 = decode_frames(final, every, W, H)
    worst = 0.0
    for f, im in dec2.items():
        g = im.astype(np.int16)
        green = (g[..., 1] > 150) & (g[..., 1] > 1.4 * g[..., 0]) & (g[..., 1] > 1.4 * g[..., 2])
        worst = max(worst, float(green.mean()))
    rep['max_chroma_green_fraction'] = round(worst, 4)
    chk['no_green_screen_frames'] = worst < 0.2
    # similarity gate: the decoded frames must not look like any other video in the repo (perceptual hash)
    from . import lint as LN
    idx = LN.similarity_index(root, os.path.join(root, 'videos', tl['plan_id']))
    alike = {f: LN.similar(LN.phash(im), idx) for f, im in dec2.items()}
    alike = {f: h for f, h in alike.items() if h}
    rep['similar_to_other_videos'] = {str(f): h for f, h in alike.items()}
    rep['similarity_index_size'] = len(idx)
    chk['not_like_other_videos'] = not alike
    # audio
    a = ENC.probe_audio(final)
    rep['audio'] = a
    if a:
        L = ENC.loudness(final)
        rep['loudness'] = L
        chk['loudness_-14_lufs'] = abs(L['I'] + 14) <= 1.0
        chk['true_peak_le_-1_dbtp'] = L['TP'] <= -1.0
        chk['audio_length_matches'] = abs(float(a.get('duration', 0)) - N / fps) <= 1.0 / fps + 0.03
    else:
        chk['has_audio'] = False
    sound = json.load(open(sound_json)) if sound_json and os.path.exists(sound_json) else None
    md, tprobs = text_report(tl, sound)
    open(os.path.join(out_dir, 'text_report.md'), 'w').write(md)
    rep['text_problems'] = tprobs
    chk['text_rules'] = not tprobs
    contact_sheet(final, os.path.join(out_dir, 'contact_sheet.png'), N, fps)
    rep['problems'] = [k for k, ok in chk.items() if not ok] + tprobs
    rep['ok'] = not rep['problems']
    json.dump(rep, open(os.path.join(out_dir, 'qa_report.json'), 'w'), indent=1)
    return rep


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--timeline', required=True)
    ap.add_argument('--final', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sound', default='')
    a = ap.parse_args(argv)
    rep = run(a.timeline, a.final, a.out, os.environ.get('ACRO5_ROOT', os.getcwd()), a.sound or None)
    print(json.dumps({k: rep[k] for k in ('checks', 'colour_mean_dE2000', 'problems')} | {'loudness': rep.get('loudness')}, indent=1))
    if not rep['ok']:
        for p in rep['problems']:
            print(('::error title=QA::' if os.environ.get('GITHUB_ACTIONS') else '') + str(p))
        sys.exit(1)


if __name__ == '__main__':
    main()
