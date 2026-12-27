"""The photoreal lane on synthetic pictures (generated noise and shapes, not content): a plate layer, a cut-out
generated on a flat teal background keyed by prep, a split part held by per-frame ropes, plus dissolve and
flash transitions, pointer and letter/pop entrances. Proves those code paths before the first real video."""
import json

import numpy as np
from PIL import Image

from acro5 import validate as V
from acro5.compile import Compiler
from acro5.render import Renderer
from conftest import ROOT, fake_words

TEAL = (46, 139, 139)


def make_images(tmp_path):
    rng = np.random.default_rng(3)
    base = rng.random((60, 34, 3))
    base[..., 1] = np.minimum(base[..., 0], base[..., 2]) * 0.6     # no teal anywhere in the plate, so any teal left is the key
    plate = np.clip(np.kron(base, np.ones((40, 40, 1))) * 0.5 + 0.1, 0, 1)   # 2400x1360
    plate[int(plate.shape[0] * 0.55):] *= 0.18                                  # a calm dark ground for type
    plate = (plate * 255).astype(np.uint8)
    pp = tmp_path / 'plate.png'
    Image.fromarray(plate).save(pp)
    cut = np.zeros((600, 400, 3), np.uint8) + np.array(TEAL, np.uint8)
    cut[40:300, 60:340] = (180, 40, 60)       # upper body
    cut[420:560, 120:280] = (90, 70, 50)      # hanging part
    cp = tmp_path / 'cut.png'
    Image.fromarray(cut).save(cp)
    return str(pp), str(cp)


def plan(pp, cp):
    return {
        'schema': 'acrobic.plan/5', 'id': 'image-lane', 'kind': 'video', 'seed': 7,
        'voice': {'lines': ['A red block hangs over the plain.', 'The wind moves it and the ropes hold.', 'Then the light changes.']},
        'assets': [
            {'id': 'plain', 'kind': 'plate', 'file': pp, 'sha256': V.file_sha(pp), 'source': 'own', 'licence': 'synthetic test image', 'light': 'top'},
            {'id': 'block', 'kind': 'cutout', 'file': cp, 'sha256': V.file_sha(cp), 'source': 'own', 'licence': 'synthetic test image',
             'light': 'top', 'key': {'mode': 'flat'},
             'parts': [{'id': 'top', 'rect': [0, 0, 1, 0.55]}, {'id': 'low', 'rect': [0.25, 0.65, 0.75, 1.0], 'parent': 'top', 'pivot': [0.5, 0.5]}]}],
        'connections': {'checked_by': 'test', 'items': [
            {'id': 'r1', 'kind': 'rope', 'asset': 'block', 'a': {'part': 'top', 'at': [0.2, 0.5]}, 'b': {'part': 'low', 'at': [0.32, 0.7]},
             'method': 'drawn_per_frame', 'how': 'drawn every frame from the upper corner to the lower part'},
            {'id': 'r2', 'kind': 'rope', 'asset': 'block', 'a': {'part': 'top', 'at': [0.8, 0.5]}, 'b': {'part': 'low', 'at': [0.68, 0.7]},
             'method': 'drawn_per_frame', 'how': 'drawn every frame from the upper corner to the lower part'}]},
        'shots': [
            {'id': 'a', 'purpose': 'block over the plain', 'start': '0f', 'end': 'w:7',
             'layers': [{'kind': 'plate', 'asset': 'plain', 'depth': 0.4, 'overscan': 1.2}],
             'elements': [{'id': 'b1', 'asset': 'block', 'at': [0.5, 0.35], 'height': 0.25,
                           'motion': [{'kind': 'enter', 'at': '0f', 'from': [0.72, 0.35]}], 'follow': [{'part': 'low'}]}],
             'camera': {'keys': [{'at': '0f', 'zoom': 1.0}, {'at': 'w:6', 'zoom': 1.06, 'spring': {'zeta': 0.8, 'freq_hz': 1.0}}]},
             'text': [{'role': 'label', 'text': 'RED BLOCK', 'at': 'w:1', 'zone': [0.1, 0.72, 0.9, 0.8], 'entrance': 'letters',
                       'pointer': {'element': 'b1', 'at': [0.5, 0.9]}}]},
            {'id': 'b', 'purpose': 'the wind moves it', 'start': 'prev.end', 'end': 'w:15',
             'transition_in': {'kind': 'dissolve', 'frames': 10, 'cause': 'the plain fades as the wind rises'},
             'layers': [{'kind': 'plate', 'asset': 'plain', 'depth': 0.4, 'overscan': 1.2, 'offset': [0.02, 0.0]}],
             'elements': [{'id': 'b2', 'asset': 'block', 'at': [0.5, 0.35], 'height': 0.25,
                           'motion': [{'kind': 'move', 'at': 'w:9', 'to': [0.42, 0.35], 'dur_s': 0.8}], 'follow': [{'part': 'low'}]}],
             'camera': {'keys': [{'at': 'prev.end', 'zoom': 1.03}]},
             'text': [{'role': 'headline', 'text': 'and the ropes HOLD', 'keyword': 'HOLD', 'at': 'w:11', 'until': 'w:14.end', 'zone': [0.1, 0.7, 0.9, 0.82], 'entrance': 'pop'}]},
            {'id': 'c', 'purpose': 'the light changes', 'start': 'prev.end', 'end': 'end',
             'transition_in': {'kind': 'flash', 'frames': 8, 'cause': 'a burst of light on the word Then'},
             'layers': [{'kind': 'gradient', 'stops': [[0, '#0A1A2A'], [1, '#02060A']]}],
             'camera': {'keys': [{'at': 'prev.end', 'zoom': 1.0}]}}]}


def test_image_lane_compiles_and_renders(tmp_path, write_plan):
    pp, cp = make_images(tmp_path)
    d = plan(pp, cp)
    _, probs, _ = V.validate(write_plan(d), root=ROOT)
    assert [p for p in probs if not p.startswith(('V01', 'V02'))] == [], probs     # only the approval lock remains
    w, dur = fake_words(d)
    tl = Compiler(write_plan(d), w, dur, root=ROOT).compile()
    R = Renderer(tl, ROOT)
    s_a, s_b, s_c = tl['shots']
    mid_a = (s_a['start'] + s_a['end']) // 2
    img = R.frame(mid_a).astype(int)
    teal = (np.abs(img - np.array(TEAL)).sum(-1) < 40).mean()
    assert teal < 0.002, f'key left {teal:.4f} of the frame teal'       # no flat-background flash/halo
    # the hanging part and the ropes are drawn: rope colour pixels exist between the parts
    rope = (np.abs(img - np.array([58, 46, 36])).sum(-1) < 40)
    assert rope.sum() > 50
    # dissolve frames mix two shots; flash frames are brighter than the shot they come from
    cut_b, cut_c = s_b['start'], s_c['start']
    assert len(R.shots_at(cut_b)) == 2
    before = R.frame(cut_c - 6).mean()
    peak = R.frame(cut_c - 1).mean()
    assert peak > before + 20
    # text entrance kinds and pointer render without error at their entrance frames
    for s in (s_a, s_b):
        t = s['text'][0]
        R.frame(t['at'])
        R.frame(t['at'] + 3)
