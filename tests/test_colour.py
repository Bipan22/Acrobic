"""Colour: linear-light maths, the house colour rule, and a real ffmpeg encode -> decode-as-YouTube round trip
with the exact filter strings the renderer uses (audit C1/C2)."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from acro5 import colour as C

FF = os.environ.get('FFMPEG', shutil.which('ffmpeg') or 'ffmpeg')


def test_srgb_linear_roundtrip():
    x = np.linspace(0, 1, 256, dtype=np.float32)
    assert np.abs(C.linear_to_srgb(C.srgb_to_linear(x)) - x).max() < 1e-5
    assert np.allclose(C.srgb8_to_linear(np.arange(256, dtype=np.uint8)), C.srgb_to_linear(x), atol=1e-6)


def test_linear_mix_is_brighter_than_gamma_mix():
    a, b = C.hex_linear('#FF2D55'), C.hex_linear('#0A3554')
    lin = C.linear_to_srgb(0.5 * a + 0.5 * b) * 255
    gam = 0.5 * np.array(C.hex_rgb('#FF2D55')) + 0.5 * np.array(C.hex_rgb('#0A3554'))
    assert lin[0] > gam[0] + 40                # the style-system measurement: 188 vs 132


@pytest.mark.parametrize('hx,banned', [('#FFA23A', True), ('#FFC14D', True), ('#FFE15C', True), ('#FF8C00', True),
                                       ('#F4EEE3', False), ('#FF2D55', False), ('#FF5A4E', False), ('#3FE0FF', False),
                                       ('#2EE59D', False), ('#FFFFFF', False), ('#3A2E24', False)])
def test_banned_warm(hx, banned):
    assert C.banned_warm(hx) is banned


def test_contrast_ratio():
    assert abs(C.contrast_ratio(C.rel_lum('#FFFFFF'), C.rel_lum('#000000')) - 21) < 1e-6
    assert C.contrast_ratio(C.rel_lum('#F4EEE3'), C.rel_lum('#0A3554')) > 10


def test_de2000_reference_pair():
    # Sharma et al. 2005 test data, pair 1: dE00 = 2.0425
    assert abs(C.de2000((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485)) - 2.0425) < 1e-3


@pytest.mark.skipif(shutil.which(FF) is None and not os.path.exists(FF), reason='ffmpeg not available')
def test_encode_decode_bt709_roundtrip(tmp_path):
    patches = ['#C8281E', '#FF2D55', '#2EE59D', '#3FE0FF', '#041826', '#F4EEE3', '#808080', '#1C6FA3']
    W, H = 256, 128
    img = np.zeros((H, W, 3), np.uint8)
    for i, p in enumerate(patches):
        img[:, i * 32:(i + 1) * 32] = C.hex_rgb(p)
    src = tmp_path / 'card.rgb'
    src.write_bytes(np.repeat(img[None], 4, 0).tobytes())
    mp4 = tmp_path / 'card.mp4'
    from acro5.encode import video_args
    subprocess.run([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-framerate', '30',
                    '-i', str(src)] + video_args(30, 30, crf=10) + [str(mp4)], check=True)
    raw = subprocess.run([FF, '-v', 'error', '-i', str(mp4), '-frames:v', '1', '-vf', C.DECODE_VF, '-f', 'rawvideo', '-'],
                         capture_output=True, check=True).stdout
    dec = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
    worst = 0
    for i, p in enumerate(patches):
        got = np.median(dec[16:-16, i * 32 + 8:(i + 1) * 32 - 8].reshape(-1, 3), 0)
        worst = max(worst, C.de2000(C.srgb8_to_lab(np.array(C.hex_rgb(p))), C.srgb8_to_lab(got)))
    assert worst < 1.0, worst                  # tags-only encodes on ffmpeg 7.0.2 measured up to 6.6
