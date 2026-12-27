"""Step 2 pieces: rigs made of separate images held by ropes drawn every frame (and the validator refusing loose
pieces), relight / light wrap / contact shadow, stepped animation, depth parallax, prepared-file handling, the
still-lint measurements and the similarity gate. Synthetic pictures only (no content)."""
import json
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from acro5 import lint as LN
from acro5 import prep as PR
from acro5 import validate as V
from acro5.compile import CompileError, Compiler
from acro5.render import Renderer
from conftest import ROOT, fake_words

TEAL = (46, 139, 139)


def images(tmp_path):
    rng = np.random.default_rng(5)
    sky = np.zeros((1400, 900, 3), np.float32)
    sky[:] = np.linspace(0.75, 0.35, 1400)[:, None, None] * np.array([0.55, 0.7, 1.0])
    sky[800:] = np.array([0.07, 0.09, 0.06]) + rng.random((600, 900, 3)) * 0.04    # dark ground for type
    sp = tmp_path / 'sky.png'
    Image.fromarray((sky * 255).astype(np.uint8)).save(sp)
    env = np.zeros((500, 400, 3), np.uint8) + np.array(TEAL, np.uint8)
    cv2.ellipse(env, (200, 210), (170, 200), 0, 0, 360, (190, 40, 70), -1)                # envelope body
    cv2.rectangle(env, (160, 380), (240, 470), (170, 35, 60), -1)                         # its narrow mouth
    ep = tmp_path / 'env.png'
    Image.fromarray(env).save(ep)
    bas = np.zeros((220, 300, 3), np.uint8) + np.array(TEAL, np.uint8)
    cv2.rectangle(bas, (40, 50), (260, 190), (110, 80, 50), -1)                           # basket
    bp = tmp_path / 'basket.png'
    Image.fromarray(bas).save(bp)
    return str(sp), str(ep), str(bp)


def balloon_plan(sp, ep, bp, **over):
    rope = lambda i, xa, xb: {'id': f'rope-{i}', 'kind': 'rope', 'asset': 'balloon',
                              'a': {'part': 'envelope', 'at': [xa, 0.98], 'snap': 'bottom'},
                              'b': {'part': 'basket', 'at': [xb, 0.02], 'snap': 'top'},
                              'method': 'drawn_per_frame', 'how': 'drawn every frame from the envelope mouth to the basket rim'}
    d = {
        'schema': 'acrobic.plan/5', 'id': 'test-rig', 'kind': 'test', 'seed': 11,
        'pipeline_test': 'rig + ropes + look + lint on synthetic pictures',
        'voice': {'lines': ['This test lifts a red balloon over the plain.', 'The basket swings and the ropes hold in the test.']},
        'assets': [
            {'id': 'sky', 'kind': 'plate', 'file': sp, 'sha256': V.file_sha(sp), 'source': 'own', 'licence': 'synthetic', 'light': 'upper-left warm'},
            {'id': 'env', 'kind': 'cutout', 'file': ep, 'sha256': V.file_sha(ep), 'source': 'own', 'licence': 'synthetic',
             'light': 'upper-left warm', 'key': {'mode': 'flat'}},
            {'id': 'bas', 'kind': 'cutout', 'file': bp, 'sha256': V.file_sha(bp), 'source': 'own', 'licence': 'synthetic',
             'light': 'upper-left warm', 'key': {'mode': 'flat'}},
            {'id': 'balloon', 'kind': 'rig', 'canvas': [600, 1000], 'source': 'own', 'licence': 'built from env + bas', 'light': 'upper-left warm',
             'parts': [{'id': 'envelope', 'src': 'env', 'rect': [0.05, 0.0, 0.95, 0.62], 'align': 'bottom'},
                       {'id': 'basket', 'src': 'bas', 'rect': [0.33, 0.8, 0.67, 1.0], 'parent': 'envelope', 'pivot': [0.5, 0.62], 'align': 'top'}]}],
        'connections': {'checked_by': 'test', 'items': [rope(1, 0.1, 0.0), rope(2, 0.9, 1.0)]},
        'shots': [{'id': 'a', 'purpose': 'balloon over the plain', 'start': '0f', 'end': 'end',
                   'layers': [{'kind': 'plate', 'asset': 'sky', 'depth': 0.3, 'overscan': 1.25}],
                   'elements': [{'id': 'b', 'asset': 'balloon', 'at': [0.5, 0.36], 'height': 0.42, 'keep_clear': True,
                                 'motion': [{'kind': 'move', 'at': 'w:2', 'to': [0.44, 0.33], 'dur_s': 0.6}],
                                 'follow': [{'part': 'basket', 'max_deg': 8}]}],
                   'camera': {'keys': [{'at': '0f', 'zoom': 1.0}]},
                   'text': [{'role': 'headline', 'text': 'a red BALLOON', 'keyword': 'BALLOON', 'at': 'w:3', 'zone': [0.1, 0.70, 0.9, 0.78]}]}]}
    d.update(over)
    return d


def compile_(d, write_plan):
    w, dur = fake_words(d)
    return Compiler(write_plan(d), w, dur, root=ROOT).compile()


@pytest.fixture
def plan(tmp_path):
    return balloon_plan(*images(tmp_path))


def test_rig_validates_and_ropes_stay_on_both_objects_while_the_basket_swings(plan, write_plan):
    _, probs, _ = V.validate(write_plan(plan), root=ROOT, stills_only=True)
    assert probs == [], probs
    tl = compile_(plan, write_plan)
    R = Renderer(tl, ROOT)
    s = tl['shots'][0]
    swing = np.abs(np.array(s['elements'][0]['follow']['basket']))
    assert 0.5 < swing.max() <= 8.0 + 1e-6                  # it swings, never past the cap
    worst = 0.0
    for f in range(0, tl['frames'], 3):
        for g in R.rope_gaps(s, f):
            worst = max(worst, g['gap_a_px'], g['gap_b_px'])
    assert worst <= LN.ROPE_TOL_PX, worst                    # measured in screen pixels, every 3rd frame


def test_rope_anchor_snaps_to_the_real_edge(plan, write_plan):
    tl = compile_(plan, write_plan)
    rope = tl['shots'][0]['ropes'][0]
    A = PR.load_asset(tl['assets']['balloon'], ROOT)
    img, (ox, oy) = A['parts']['envelope']
    x, y = rope['a']['px']
    assert img[int(y - oy), int(x - ox), 3] > 0.5            # starts ON the envelope, not in the air beside it


def test_validator_refuses_loose_pieces(plan, write_plan, deep):
    d = deep(plan)
    d['assets'][3]['parts'][1].pop('parent')
    d['assets'][3]['parts'][1].pop('pivot')
    d['connections']['items'] = []
    d['connections']['none_reason'] = 'none'
    _, probs, _ = V.validate(write_plan(d), root=ROOT, stills_only=True)
    assert any('loose top parts' in p for p in probs) and any('split off with no declared connection' in p for p in probs), probs
    d = deep(plan)
    d['connections']['items'] = d['connections']['items'][:1]
    _, probs, _ = V.validate(write_plan(d), root=ROOT, stills_only=True)
    assert any('by 1 rope' in p for p in probs), probs        # one rope lets the basket spin
    d = deep(plan)
    d['connections']['items'][0]['method'] = 'not_split'
    _, probs, _ = V.validate(write_plan(d), root=ROOT, stills_only=True)
    assert any('drawn every frame' in p for p in probs), probs


def test_pipeline_test_is_stills_only_until_approved(plan, write_plan):
    _, probs, _ = V.validate(write_plan(plan), root=ROOT)
    assert any(p.startswith('V01') and 'stills only' in p for p in probs), probs


def test_look_lights_the_cutout_into_the_plate(plan, write_plan, deep):
    d = deep(plan)
    d['shots'][0]['elements'][0]['look'] = {'match': 0.0, 'key': None, 'wrap': 0.0}
    plain = Renderer(compile_(d, write_plan), ROOT)
    d['shots'][0]['elements'][0]['look'] = {'match': 1.0, 'wrap': 1.0, 'wrap_px': 12,
                                            'key': {'dir_deg': -135, 'strength': 0.5, 'rim': 1.0},
                                            'shadow': {'opacity': 0.6, 'offset_px': 30, 'height_px': 30}}
    lit = Renderer(compile_(d, write_plan), ROOT)
    s0, s1 = plain.tl['shots'][0], lit.tl['shots'][0]
    _, al = plain.element_layer(s0, s0['elements'][0], 0)
    a0, a1 = plain.frame(0).astype(float), lit.frame(0).astype(float)
    edge = (al > 0.5) & (cv2.erode((al > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    assert np.abs(a1 - a0)[edge].mean() > 4                  # edges pick up the plate light (wrap + rim)
    ys, xs = np.nonzero(al > 0.5)
    below = (slice(ys.max() + 10, ys.max() + 40), slice(int(xs.mean()) - 20, int(xs.mean()) + 20))
    assert a1[below].mean() < a0[below].mean() - 3          # contact shadow under it


def test_stepped_animation_holds_poses(plan, write_plan, deep):
    d = deep(plan)
    d['shots'][0]['elements'][0]['step_fps'] = 12
    R = Renderer(compile_(d, write_plan), ROOT)
    ks = [R.step_k(k, 12) for k in range(30)]
    assert len(set(ks)) == 12 and all(b >= a for a, b in zip(ks, ks[1:]))   # 12 poses a second, never backwards
    assert R.step_k(17, None) == 17


def test_depth_parallax_moves_near_pixels_more(plan, write_plan, deep, tmp_path, monkeypatch):
    monkeypatch.setenv('ACRO5_PREPARED', str(tmp_path / 'prep'))
    os.makedirs(tmp_path / 'prep')
    d = deep(plan)
    sky = d['assets'][0]
    L = d['shots'][0]['layers'][0]
    L['parallax'] = {'near': 0.8}
    d['shots'][0]['camera'] = {'keys': [{'at': '0f', 'zoom': 1.0, 'pan': [0, 0]}, {'at': 'w:6', 'zoom': 1.0, 'pan': [0.06, 0]}], 'drift': {'amp_px': 0}}
    d['shots'][0]['elements'] = []
    d['shots'][0]['text'] = []
    with pytest.raises(CompileError, match='C13'):
        compile_(d, write_plan)                               # no depth map: loud error, never a silent flat plate
    h, w = 1400, 900
    depth = np.zeros((h, w), np.uint16)
    depth[800:] = 65535                                      # the ground is near, the sky far
    cv2.imwrite(PR.depth_path(sky, ROOT), depth)
    R = Renderer(compile_(d, write_plan), ROOT)
    last = R.tl['frames'] - 1
    s = R.tl['shots'][0]

    def shift(row):
        a = R.shot_linear(s, 0)[row].mean(-1)
        b = R.shot_linear(s, last)[row].mean(-1)
        best, arg = 1e9, 0
        for dx in range(-300, 301, 2):
            e = np.abs(np.roll(a, dx)[320:-320] - b[320:-320]).mean()
            if e < best:
                best, arg = e, dx
        return abs(arg)
    assert shift(1800) > shift(300) + 10                     # ground (near) slides further than the sky (far)


def test_prepared_cutout_missing_is_an_error(plan, write_plan, deep, tmp_path, monkeypatch):
    monkeypatch.setenv('ACRO5_PREPARED', str(tmp_path / 'none'))
    d = deep(plan)
    d['assets'][1]['key'] = {'mode': 'flat+model'}
    with pytest.raises(CompileError, match='C13'):
        compile_(d, write_plan)


def test_lint_helpers():
    a = np.zeros((60, 200, 3), np.float32)
    fp = np.zeros((60, 200), np.float32)
    fp[25:35, 50:150] = 1
    clean = a.copy()
    clean[fp > 0] = 0.9
    glow = cv2.GaussianBlur(clean, (0, 0), 6) * 0.8
    glow = np.maximum(glow, clean)
    assert LN.halo_score(clean, a, fp) < LN.HALO_TOL
    assert LN.halo_score(glow, a, fp) > LN.HALO_TOL           # a glow / shadow is caught in pixels
    rgb = np.zeros((10, 10, 3), np.float32)
    al = np.ones((10, 10), np.float32)
    rgb[:] = C_lin('#FFA23A')
    assert LN.warm_fraction(rgb, al)[0] > 0.9                 # amber is caught
    rgb[:] = C_lin('#F4EEE3')
    assert LN.warm_fraction(rgb, al)[0] == 0                  # ivory passes
    e = np.zeros((20, 20), np.float32)
    e[5:15, 5:15] = 1
    assert not LN.touches_edge(e)
    e[0, 8] = 1
    assert LN.touches_edge(e)


def C_lin(h):
    from acro5 import colour as C
    return C.hex_linear(h)


def test_similarity_gate(tmp_path):
    rng = np.random.default_rng(1)
    img = (rng.random((90, 160, 3)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 4)
    h1 = LN.phash(img)
    h2 = LN.phash(cv2.resize(img, (320, 180)))                 # same picture, other size
    h3 = LN.phash(np.ascontiguousarray(img[:, ::-1]))         # a different picture
    assert LN.hamming(h1, h2) <= LN.PHASH_TOL
    assert LN.hamming(h1, h3) > LN.PHASH_TOL
    assert LN.similar(h1, {'videos/old/a.png': h2})
    assert not LN.similar(h1, {'videos/old/b.png': h3})


def test_lint_end_to_end_writes_a_short_report(plan, write_plan, tmp_path):
    tl = compile_(plan, write_plan)
    tp = tmp_path / 'tl.json'
    tp.write_text(json.dumps(tl))
    R = Renderer(tl, ROOT)
    st = tmp_path / 'stills'
    st.mkdir()
    f = tl['shots'][0]['text'][0]['at'] + 16
    Image.fromarray(R.frame(f)).save(st / f'still_{f:05d}.png')
    rep = LN.run(str(tp), str(st), str(tmp_path / 'lint'), ROOT, plan_path=str(tmp_path / 'plan.json'))
    codes = {r['code'] for r in rep['checks']}
    assert {'L02', 'L03', 'L04', 'L05', 'L06', 'L07', 'L08', 'L09', 'L10'} <= codes, codes
    assert rep['fails'] == 0, [r for r in rep['checks'] if r['status'] == 'FAIL']
    assert (tmp_path / 'lint' / 'lint.md').read_text().startswith('## Still-lint')
    assert (tmp_path / 'lint' / 'contact.png').exists()


def test_still_frame_tokens(plan, write_plan):
    from acro5.work import still_frames
    tl = compile_(plan, write_plan)
    fs = still_frames(tl, '0,auto,peak')
    assert 0 in fs and len(fs) >= 3
    arr = np.abs(np.array(tl['shots'][0]['elements'][0]['follow']['basket']))
    assert int(np.argmax(arr)) + tl['shots'][0]['live'][0] in fs


def test_rig_part_tone_matches_separately_generated_parts(plan, write_plan, deep):
    tl0 = compile_(plan, write_plan)
    d = deep(plan)
    d['assets'][3]['parts'][1]['exposure'] = -1.0
    d['assets'][3]['parts'][1]['saturation'] = 0.5
    tl1 = compile_(d, write_plan)
    b0 = PR.load_asset(tl0['assets']['balloon'], ROOT)['parts']['basket'][0]
    b1 = PR.load_asset(tl1['assets']['balloon'], ROOT)['parts']['basket'][0]
    e0 = PR.load_asset(tl0['assets']['balloon'], ROOT)['parts']['envelope'][0]
    e1 = PR.load_asset(tl1['assets']['balloon'], ROOT)['parts']['envelope'][0]
    assert b1[..., :3].sum() < 0.6 * b0[..., :3].sum()        # the basket alone is darker
    assert np.allclose(e0, e1)                                 # the envelope is untouched


# ---------------------------------------------------------------- step 2b (critic-fresh fixes, 28 Dec 2026)
def test_each_rig_part_gets_its_own_shading_ramp(plan, write_plan, deep):
    """Per-part look: the basket's own box gets a warm lit side, a cooler darker far side and a darker underside."""
    d = deep(plan)
    flat = {'match': 0.0, 'key': {'dir_deg': 180, 'strength': 0.0, 'rim': 0.0}, 'shade': None, 'wrap': 0.0,
            'edge_glow': 0.0, 'soften_px': 0.0, 'grain_match': False}
    d['shots'][0]['elements'][0]['look'] = flat
    plain = Renderer(compile_(d, write_plan), ROOT)
    d2 = deep(d)
    d2['assets'][3]['parts'][1]['look'] = dict(flat, shade={'lit': 0.3, 'dark': 0.5, 'under': 0.4, 'cool': 1.0, 'dark_color': '#4060A0'})
    lit = Renderer(compile_(d2, write_plan), ROOT)
    s = plain.tl['shots'][0]
    e = s['elements'][0]
    _, al = plain.element_layer(s, e, 0, ('part', 'basket'))
    ys, xs = np.nonzero(al > 0.99)
    a0, a1 = plain.frame(0).astype(float), lit.frame(0).astype(float)
    xl, xr = np.percentile(xs, 10), np.percentile(xs, 90)
    L = (al > 0.99) & (np.arange(al.shape[1])[None, :] <= xl)
    Rr = (al > 0.99) & (np.arange(al.shape[1])[None, :] >= xr)
    assert a1[L].mean() > a0[L].mean() + 2                    # light comes from the left (dir 180): left brighter
    assert a1[Rr].mean() < a0[Rr].mean() - 10                 # far side darker
    ratio0 = a0[Rr][:, 2].mean() / max(a0[Rr][:, 0].mean(), 1)
    ratio1 = a1[Rr][:, 2].mean() / max(a1[Rr][:, 0].mean(), 1)
    assert ratio1 > ratio0 + 0.05                             # and cooler (blue / red up)
    _, ale = plain.element_layer(s, e, 0, ('part', 'envelope'))
    env = ale > 0.99
    assert np.abs(a1[env] - a0[env]).mean() < 1.5             # the envelope keeps its own (element) look


def test_rope_shade_side_is_darker(plan, write_plan, deep):
    d = deep(plan)
    for c in d['connections']['items']:
        c['style'] = {'width_px': 6.0, 'color': '#909090', 'slack': 0.0}
    a = Renderer(compile_(d, write_plan), ROOT).frame(0).astype(float)
    for c in d['connections']['items']:
        c['style']['shade_color'] = '#303030'
    b = Renderer(compile_(d, write_plan), ROOT).frame(0).astype(float)
    diff = (a - b).mean(-1)
    assert diff.max() > 20 and (diff < -2).sum() == 0          # only darkens, only on the ropes


def test_shorts_ui_zone_and_dark_rim_helpers():
    W, H = 1080, 1920
    assert LN.shorts_ui_hits([150, 1390, 880, 1480], W, H) == []
    assert any('bottom' in h for h in LN.shorts_ui_hits([150, 1520, 930, 1590], W, H))
    assert any('right' in h for h in LN.shorts_ui_hits([150, 1380, 930, 1460], W, H))
    # a grey disc on a light plate: clean edge passes, a pipeline-made dark 2 px rim fails, a dark rim that is in
    # the object itself (a trim) is not counted
    yy, xx = np.mgrid[0:300, 0:300]
    d = np.hypot(xx - 150, yy - 150)
    al = np.clip(80 - d + 0.5, 0, 1).astype(np.float32)
    obj = np.full((300, 300, 3), 0.3, np.float32)
    plate = np.full((300, 300, 3), 0.6, np.float32)
    clean = obj * al[..., None] + plate * (1 - al[..., None])
    assert LN.dark_rim(clean, al, obj * al[..., None])[3] is False
    rim = clean.copy()
    rim[(d > 77) & (d <= 80)] = 0.03
    assert LN.dark_rim(rim, al, obj * al[..., None])[3] is True
    trim = obj.copy()
    trim[(d > 77) & (d <= 80)] = 0.03
    assert LN.dark_rim(rim, al, trim * al[..., None])[3] is False


def test_lint_reports_shorts_ui_and_dark_rim(plan, write_plan, tmp_path):
    tl = compile_(plan, write_plan)
    tp = tmp_path / 'tl.json'
    json.dump(tl, open(tp, 'w'))
    from acro5 import work as WK
    st = tmp_path / 'st'
    WK.stills(str(tp), ROOT, '0', str(st))
    rep = LN.run(str(tp), str(st), str(tmp_path / 'lint'), ROOT)
    codes = {r['code'] for r in rep['checks']}
    assert 'L12' in codes
