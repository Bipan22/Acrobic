"""Frame counting and joins: GOP-aligned contiguous ranges, MP4 segments joined by stream copy keep every
frame (Render #11 lost one with Matroska), structured packet counts (Render #9 parsed log text)."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from acro5 import encode as ENC
from acro5 import numwords as NW
from acro5.work import gop_ranges


@pytest.mark.parametrize('a,b,parts,gop', [(0, 192, 2, 30), (0, 1200, 8, 30), (120, 192, 4, 30), (0, 31, 4, 30), (0, 300, 20, 15)])
def test_gop_ranges_contiguous_and_aligned(a, b, parts, gop):
    r = gop_ranges(a, b, parts, gop)
    assert r[0][0] == a and r[-1][1] == b and len(r) <= parts
    assert all(x[1] == y[0] for x, y in zip(r, r[1:]))
    assert all(x[0] % gop == 0 for x in r[1:])
    assert all(x[1] > x[0] for x in r)


HAVE_FF = shutil.which(ENC.FF) is not None and shutil.which(ENC.FP) is not None


@pytest.mark.skipif(not HAVE_FF, reason='ffmpeg/ffprobe not available')
def test_segments_join_frame_exact(tmp_path):
    W, H, fps, N = 128, 96, 30, 97
    segs = []
    for a, b in gop_ranges(0, N, 4, 30):
        path = str(tmp_path / f'seg_{a}.mp4')
        p = ENC.open_segment(path, W, H, fps, 30)
        for f in range(a, b):
            img = np.full((H, W, 3), f % 255, np.uint8)
            p.stdin.write(img.tobytes())
        p.stdin.close()
        assert p.wait() == 0, p.stderr.read()
        assert ENC.probe_video(path)['packets'] == b - a
        segs.append(path)
    out = str(tmp_path / 'final.mp4')
    ENC.concat(segs, out)
    v = ENC.probe_video(out)
    assert v['packets'] == N
    assert v['pts_regular'] and v['dts_increasing']
    assert v['first_pts_s'] == 0
    assert not v['has_edit_list']
    assert v['tags'] == ['bt709', 'tv', 'bt709', 'bt709']


def test_number_spellings_match_narration():
    assert NW.match_at(['2,000', 'm'], ['two', 'thousand', 'm'], 0) == 3
    assert NW.match_at(['1893'], ['eighteen', 'ninety-three'], 0) == 2
    assert NW.match_at(['188'], ['one', 'hundred', 'and', 'eighty-eight'], 0) == 4
    assert NW.match_at(['188'], ['188'], 0) == 1
    assert NW.match_at(['5'], ['four'], 0) == 0
