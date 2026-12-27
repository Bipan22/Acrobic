"""Asset prep (runs in the tools/assetprep env): un-mixing removes the flat-background halo, the model rescues
object pixels that look like the background, specks are dropped, and both real models run on CPU."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import prep_assets as PA  # noqa: E402

TEAL = np.array([0.18, 0.55, 0.55], np.float32)
RED = np.array([0.75, 0.15, 0.2], np.float32)


def disc_over_teal(n=240, r=80, highlight=False):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(xx - n / 2, yy - n / 2)
    a = np.clip(r - d + 0.5, 0, 1)                            # anti-aliased edge = background mixed into it
    obj = np.ones((n, n, 3), np.float32) * RED
    if highlight:
        obj[(np.abs(xx - n / 2) < 12) & (np.abs(yy - n / 2) < 12)] = TEAL   # object pixels the colour of the background
    img = obj * a[..., None] + TEAL * (1 - a[..., None])
    return (img * 255 + 0.5).astype(np.uint8), a


def test_unmix_removes_the_background_fringe():
    rgb8, a_true = disc_over_teal()
    rgba, info = PA.matte(rgb8, {'mode': 'flat', 'bg': 'auto', 'choke_px': 0, 'feather_px': 0.0})
    edge = (a_true > 0.2) & (a_true < 0.8)
    err = np.abs(rgba[..., :3][edge] - RED).mean()
    assert err < 0.06, err                                     # edge pixels are the OBJECT colour again
    assert info['halo_after'] < info['halo_before']


def test_model_rescues_object_pixels_that_match_the_background(monkeypatch):
    rgb8, a_true = disc_over_teal(highlight=True)
    monkeypatch.setattr(PA, 'model_alpha', lambda img, model: (a_true > 0.5).astype(np.float32))
    flat, _ = PA.matte(rgb8, {'mode': 'flat', 'choke_px': 0, 'feather_px': 0})
    both, info = PA.matte(rgb8, {'mode': 'flat+model', 'choke_px': 0, 'feather_px': 0})
    c = slice(110, 130)
    assert flat[c, c, 3].mean() < 0.3                         # the colour key alone punches a hole
    assert both[c, c, 3].mean() > 0.95                        # the model keeps the object whole
    assert info['model_rescued_px'] > 100


def test_specks_are_removed():
    rgb8, _ = disc_over_teal()
    rgb8[5:9, 5:9] = (200, 30, 40)                            # a tiny stray blob in the corner
    rgba, _ = PA.matte(rgb8, {'mode': 'flat', 'choke_px': 0, 'feather_px': 0})
    assert rgba[5:9, 5:9, 3].max() < 0.05


@pytest.mark.skipif(not os.environ.get('ACRO5_MODEL_TESTS'), reason='real models: run in the assets CI job (downloads, cached)')
def test_real_matting_model_runs_on_cpu():
    rgb8, a_true = disc_over_teal()
    m = PA.model_alpha(rgb8, os.environ.get('ACRO5_TEST_MODEL', 'u2net'))
    assert m.shape == a_true.shape
    inside, outside = m[a_true > 0.99].mean(), m[a_true < 0.01].mean()
    assert inside > outside + 0.4, (inside, outside)


@pytest.mark.skipif(not os.environ.get('ACRO5_MODEL_TESTS'), reason='real models: run in the assets CI job (downloads, cached)')
def test_depth_anything_v2_small_runs_on_cpu():
    h, w = 300, 400
    img = np.zeros((h, w, 3), np.uint8)
    img[:150] = (150, 190, 235)                               # sky (far)
    for y in range(150, h):                                    # ground getting nearer toward the bottom, textured
        img[y] = (60 + (y - 150) // 3, 110 + (y - 150) // 4, 50)
    img[150:] = cv2.add(img[150:], (np.random.default_rng(0).integers(0, 25, (h - 150, w, 3))).astype(np.uint8))
    d = PA.depth_map(img)
    assert d.shape == (h, w) and 0 <= d.min() and d.max() <= 1
    assert d[260:].mean() > d[:100].mean()                     # the ground at the bottom is nearer than the sky


def test_fill_holes_despill_and_edge_from_interior():
    """Step 2b: a key-coloured slit inside an object is filled (no see-through, no green), key light bounced into
    the object is despilled, and a dark fringe baked into the source is replaced by the interior colour."""
    n = 240
    GREEN = np.array([0.05, 0.92, 0.05], np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(xx - n / 2, yy - n / 2)
    a = np.clip(80 - d + 0.5, 0, 1)
    obj = np.ones((n, n, 3), np.float32) * RED
    obj[(d > 74) & (d <= 80)] = RED * 0.25                     # dark fringe baked into the 'generated' image
    img = obj * a[..., None] + GREEN * (1 - a[..., None])
    img[118:121, 100:140] = GREEN * 0.8                        # a thin key-coloured slit inside the object
    rgb8 = (img * 255 + 0.5).astype(np.uint8)
    base, info0 = PA.matte(rgb8, {'mode': 'flat', 'choke_px': 0, 'feather_px': 0, 'edge_px': 0})
    assert (base[118:121, 100:140, 3] < 0.5).any() or (base[118:121, 100:140, 1] > base[118:121, 100:140, 0]).any()
    rgba, info = PA.matte(rgb8, {'mode': 'flat', 'choke_px': 1, 'feather_px': 1.0, 'edge_px': 6, 'fill_holes': 4})
    slit = rgba[118:121, 100:140]
    assert (slit[..., 3] > 0.95).all()                         # filled
    assert (slit[..., 1] <= slit[..., 0] + 0.02).all()         # and not green
    assert info['edge_dark_after'] < info['edge_dark_before'] - 0.2


def test_tighten_makes_a_soft_generated_edge_crisp():
    n = 200
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    a = np.clip((60 - np.hypot(xx - n / 2, yy - n / 2)) / 6.0 + 0.5, 0, 1)    # a 6 px soft edge
    assert PA.edge_ramp(PA.tighten(a, 2.5)) < 0.6 * PA.edge_ramp(a)
    assert abs(float((PA.tighten(a, 2.5) >= 0.5).sum()) - float((a >= 0.5).sum())) < 0.02 * float((a >= 0.5).sum())   # same size
