"""Encoding, joining and structural verification. MP4 blocks only (never Matroska: its millisecond clock
lost a frame in Render #11), GOP-aligned contiguous segments, closed GOP, explicit BT.709 matrix, B-frames
without an MP4 edit list, faststart on the final file. Frame counts come from ffprobe's structured output
(-count_packets / packet PTS), never from a regex over ffmpeg's progress text (Render #9)."""
from __future__ import annotations

import json
import os
import subprocess

from . import colour as C

FF = os.environ.get('FFMPEG', 'ffmpeg')
FP = os.environ.get('FFPROBE', 'ffprobe')


def ffmpeg_version() -> str:
    try:
        return subprocess.run([FF, '-version'], capture_output=True, text=True, timeout=30).stdout.splitlines()[0]
    except Exception as ex:   # noqa: BLE001
        return f'unknown ({ex})'


def video_args(fps: int, gop: int, crf: int = 18, preset: str = 'medium') -> list[str]:
    return ['-vf', C.ENCODE_VF,
            '-c:v', 'libx264', '-preset', preset, '-crf', str(crf), '-profile:v', 'high', '-pix_fmt', 'yuv420p',
            '-g', str(gop), '-keyint_min', str(gop), '-sc_threshold', '0', '-bf', '2',
            '-x264-params', 'open-gop=0:scenecut=0:repeat-headers=1',
            '-force_key_frames', 'expr:eq(n,0)',
            *C.TAG_ARGS,
            '-video_track_timescale', str(fps * 512),
            '-use_editlist', '0', '-movflags', '+negative_cts_offsets']


def open_segment(path: str, W: int, H: int, fps: int, gop: int):
    cmd = [FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-framerate', str(fps),
           '-i', '-'] + video_args(fps, gop) + ['-an', path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def concat(segments: list[str], out: str, audio: str | None = None):
    lst = out + '.txt'
    with open(lst, 'w') as f:
        for s in segments:
            f.write(f"file '{os.path.abspath(s)}'\n")
    cmd = [FF, '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst]
    if audio:
        cmd += ['-i', audio, '-map', '0:v:0', '-map', '1:a:0']
    cmd += ['-c', 'copy', '-use_editlist', '0', '-movflags', '+faststart+negative_cts_offsets', out]
    subprocess.run(cmd, check=True, timeout=600)
    os.remove(lst)


def probe_video(path: str) -> dict:
    s = json.loads(subprocess.run([FP, '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                                   'stream=nb_read_packets,pix_fmt,color_range,color_space,color_transfer,color_primaries,r_frame_rate,width,height,codec_name,profile',
                                   '-of', 'json', path], capture_output=True, text=True, check=True, timeout=300).stdout)['streams'][0]
    pk = subprocess.run([FP, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts,dts,flags', '-of', 'csv=p=0', path],
                        capture_output=True, text=True, check=True, timeout=300).stdout.split()
    rows = [r.split(',') for r in pk if r]
    pts = sorted(int(r[0]) for r in rows if r[0] not in ('', 'N/A'))
    dts = [int(r[1]) for r in rows if r[1] not in ('', 'N/A')]
    tb = json.loads(subprocess.run([FP, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=time_base,start_time', '-of', 'json', path],
                                   capture_output=True, text=True, check=True).stdout)['streams'][0]
    num, den = (int(x) for x in tb['time_base'].split('/'))
    fn, fd = (int(x) for x in s['r_frame_rate'].split('/'))
    step = den * fd / (num * fn)               # ticks per frame
    gaps = [b - a for a, b in zip(pts, pts[1:])]
    keyframes = [i for i, r in enumerate(sorted(rows, key=lambda r: int(r[0]) if r[0] not in ('', 'N/A') else 0)) if 'K' in r[2]]
    with open(path, 'rb') as fh:
        head = fh.read(min(os.path.getsize(path), 64 << 20))
    return {
        'packets': int(s['nb_read_packets']), 'pix_fmt': s.get('pix_fmt'), 'size': f"{s['width']}x{s['height']}",
        'codec': s.get('codec_name'), 'profile': s.get('profile'), 'fps': f'{fn}/{fd}',
        'tags': [s.get('color_space'), s.get('color_range'), s.get('color_primaries'), s.get('color_transfer')],
        'pts_regular': bool(gaps) and all(abs(g - step) < 0.5 for g in gaps),
        'dts_increasing': all(b > a for a, b in zip(dts, dts[1:])),
        'first_pts_s': pts[0] * num / den if pts else None,
        'has_edit_list': b'elst' in head,
        'faststart': head.find(b'moov') != -1 and (head.find(b'mdat') == -1 or head.find(b'moov') < head.find(b'mdat')),
        'keyframes': len(keyframes),
    }


def probe_audio(path: str) -> dict:
    s = json.loads(subprocess.run([FP, '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=codec_name,sample_rate,channels,duration',
                                   '-of', 'json', path], capture_output=True, text=True, check=True).stdout)['streams']
    return s[0] if s else {}


def loudness(path: str, stream: str = '0:a:0') -> dict:
    """Integrated loudness, LRA and TRUE peak, read from loudnorm's JSON report (structured output, not a log line)."""
    r = subprocess.run([FF, '-hide_banner', '-nostats', '-i', path, '-map', stream,
                        '-af', 'loudnorm=I=-14:TP=-1:LRA=11:print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True, timeout=600).stderr
    try:
        js = json.loads(r[r.rindex('{'):r.rindex('}') + 1])
        return {'I': float(js['input_i']), 'TP': float(js['input_tp']), 'LRA': float(js['input_lra']),
                'thresh': float(js['input_thresh'])}
    except (ValueError, KeyError) as ex:
        raise RuntimeError(f'loudness measurement failed for {path}: {ex}') from ex
