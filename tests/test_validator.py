"""The approval lock and the rule gate: the smoke plan passes; every known bad input is rejected with a
readable message (the 22 classes from research/style-system.md section 7.3, plus lolly's locked rules)."""
import json
import os

import pytest

from acro5 import validate as V
from acro5.compile import CompileError, Compiler
from conftest import ROOT, fake_words


def problems(write_plan, d):
    _, probs, _ = V.validate(write_plan(d), root=ROOT)
    return probs


def has(probs, code, text=''):
    return any(p.startswith(code) and text in p for p in probs), probs


def compile_err(write_plan, d, words=None):
    p = write_plan(d)
    w, dur = fake_words(d) if words is None else (words, None)
    with pytest.raises(CompileError) as ei:
        Compiler(p, w, dur, root=ROOT).compile()
    return str(ei.value)


def test_smoke_plan_passes(write_plan, smoke):
    probs = problems(write_plan, smoke)
    assert probs == []


def test_smoke_plan_compiles(write_plan, smoke):
    w, dur = fake_words(smoke)
    tl = Compiler(write_plan(smoke), w, dur, root=ROOT).compile()
    assert tl['frames'] > 60 and len(tl['shots']) == 2
    assert tl['shots'][0]['start'] == 0 and tl['shots'][-1]['end'] == tl['frames']


# ---------------------------------------------------------------- the 22 classes (style-system 7.3)
def text0(d):
    return d['shots'][0]['text'][0]


def test_01_full_stop(write_plan, smoke):
    text0(smoke)['text'] = 'This is a TEST.'
    assert has(problems(write_plan, smoke), 'V19', 'no full stop')[0]


def test_02_curly_apostrophe(write_plan, smoke):
    text0(smoke)['text'] = 'This is a TEST\u2019s'
    assert has(problems(write_plan, smoke), 'V19', 'straight apostrophe')[0]


def test_03_paraphrase(write_plan, smoke):
    text0(smoke)['text'] = 'This is a big TEST'
    assert has(problems(write_plan, smoke), 'V07', "narrator's exact words")[0]


def test_04_keyword_not_caps(write_plan, smoke):
    text0(smoke)['text'] = 'This is a test'
    text0(smoke)['keyword'] = 'test'
    assert has(problems(write_plan, smoke), 'V19', 'ALL CAPS')[0]


def test_05_three_text_items(write_plan, smoke):
    t = text0(smoke)
    smoke['shots'][0]['text'] = [t, t, t]
    assert has(problems(write_plan, smoke), 'V19', 'at most 2')[0]


def test_06_overlapping_words(write_plan, smoke):
    w, _ = fake_words(smoke)
    w[2]['s'] = w[1]['s'] + 0.01
    assert 'C01' in compile_err(write_plan, smoke, w)


def test_07_gap_between_shots(write_plan, smoke):
    smoke['shots'][1]['start'] = 'w:9'
    assert has(problems(write_plan, smoke), 'V14', 'prev.end')[0]


def test_08_transition_longer_than_half_a_shot(write_plan, smoke):
    smoke['shots'][0]['end'] = 'w:5'
    smoke['shots'][1]['text'][0]['at'] = 'w:8'
    smoke['shots'][1]['transition_in']['frames'] = 40
    assert 'C03' in compile_err(write_plan, smoke)


def test_09_text_not_on_its_word(write_plan, smoke):
    text0(smoke)['at'] = 'w:2'
    assert has(problems(write_plan, smoke), 'V08', 'spoken at w:0')[0]


def test_09b_text_anchored_in_seconds_is_refused(write_plan, smoke):
    text0(smoke)['at'] = '0.4s'
    assert has(problems(write_plan, smoke), 'V19', 'spoken word')[0]


def test_10_reading_time(write_plan, smoke):
    t = smoke['shots'][1]['text'][0]
    t['until'] = 'w:9'
    assert 'C05' in compile_err(write_plan, smoke)


def test_11_unknown_asset(write_plan, smoke):
    smoke['shots'][0]['elements'][0]['asset'] = 'moon-base'
    assert has(problems(write_plan, smoke), 'V13', 'unknown asset')[0]


def test_12_unknown_field_typo(write_plan, smoke):
    smoke['shots'][0]['camra'] = {}
    assert has(problems(write_plan, smoke), 'V19', 'unknown field')[0]


def test_13_bad_anchor(write_plan, smoke):
    smoke['shots'][0]['end'] = 'word8'
    assert has(problems(write_plan, smoke), 'V19', 'bad time anchor')[0]


def test_14_alias_to_missing_token(write_plan, smoke):
    smoke['theme'] = {'overrides': {'color': {'text': {'keyword': {'$value': '{color.prim.rubyy}'}}}}}
    assert has(problems(write_plan, smoke), 'V15', 'does not exist')[0]


def test_15_circular_alias(write_plan, smoke):
    smoke['theme'] = {'overrides': {'color': {'prim': {'ruby': {'$value': '{color.text.keyword}'}}}}}
    assert has(problems(write_plan, smoke), 'V15', 'circular')[0]


def test_16_wrong_token_type(write_plan, smoke):
    smoke['theme'] = {'overrides': {'color': {'prim': {'ruby': {'$value': 'red'}}}}}
    assert has(problems(write_plan, smoke), 'V15', '#RRGGBB')[0]


def test_17_number_font_without_tnum(write_plan, smoke):
    smoke['theme'] = {'overrides': {'fontFamily': {'numeric': {'$value': {'file': 'assets/fonts/Oswald[wght].ttf'}}}}}
    assert has(problems(write_plan, smoke), 'V16', "'tnum'")[0]


def test_18_weight_outside_font_range(write_plan, smoke):
    smoke['theme'] = {'overrides': {'type': {'headline': {'$value': {'fontFamily': '{fontFamily.display}', 'fontWeight': 1000, 'fontSize': '{size.headline}'}}}}}
    assert has(problems(write_plan, smoke), 'V16', 'outside the font range')[0]


def test_19_missing_glyph(write_plan, smoke):
    # Barlow Semi Condensed has no arrow glyph: the font check must catch it before any pixel is drawn
    smoke['voice']['lines'][0] = 'This is \u2192 test of the render system.'
    text0(smoke)['text'] = 'This is \u2192 TEST'
    smoke['theme'] = {'overrides': {'fontFamily': {'display': {'$value': {'file': 'fonts/barlowsemicondensed/BarlowSemiCondensed-SemiBold.ttf'}}}}}
    probs = problems(write_plan, smoke)
    assert has(probs, 'V16', 'no glyph')[0], probs


def test_20_legibility_contrast(write_plan, smoke):
    smoke['theme'] = {'overrides': {'color': {'text': {'primary': {'$value': '#2A303B'}}}}}
    assert 'C09' in compile_err(write_plan, smoke)


def test_21_font_file_missing(write_plan, smoke):
    smoke['theme'] = {'overrides': {'fontFamily': {'display': {'$value': {'file': 'fonts/nope/NoSuch.ttf'}}}}}
    assert has(problems(write_plan, smoke), 'V16', 'not found')[0]


def test_22_font_hash_mismatch(write_plan, smoke):
    smoke['theme'] = {'overrides': {'fontFamily': {'display': {'$value': {'file': 'fonts/montserrat/Montserrat[wght].ttf', 'sha256': '0' * 64}}}}}
    assert has(problems(write_plan, smoke), 'V16', 'sha256 mismatch')[0]


# ---------------------------------------------------------------- lolly's locks
def as_video(d):
    d['kind'] = 'video'
    d['id'] = 'some-video'
    return d


def test_lock_video_without_approval(write_plan, smoke):
    assert has(problems(write_plan, as_video(smoke)), 'V01', 'approval')[0]


def test_lock_stale_approval(write_plan, smoke, tmp_path):
    d = as_video(smoke)
    still = tmp_path / 'still.png'
    still.write_bytes(b'x')
    d['approval'] = {'approved_by': 'lolly', 'approved_at': '2026-12-28T10:00', 'still': str(still), 'still_sha256': V.file_sha(str(still)),
                     'plan_sha256': '0' * 64, 'critic': 'SHIP', 'critic_report': str(still), 'her_words': 'yes'}
    probs = problems(write_plan, d)
    assert has(probs, 'V02', 'changed after lolly approved')[0], probs


def test_lock_valid_approval_passes_the_lock(write_plan, smoke, tmp_path):
    d = as_video(smoke)
    still = tmp_path / 'still.png'
    still.write_bytes(b'x')
    body = {k: v for k, v in d.items() if k != 'approval'}
    d['approval'] = {'approved_by': 'lolly', 'approved_at': '2026-12-28T10:00', 'still': str(still), 'still_sha256': V.file_sha(str(still)),
                     'plan_sha256': V.canonical_sha(body), 'critic': 'SHIP', 'critic_report': str(still), 'her_words': 'yes go'}
    probs = problems(write_plan, d)
    assert not [p for p in probs if p[:3] in ('V01', 'V02')], probs
    assert [p for p in probs if p.startswith('V18')]      # but test cards are not allowed in a real video


def test_lock_not_lolly(write_plan, smoke):
    d = as_video(smoke)
    d['approval'] = {'approved_by': 'hark', 'approved_at': '2026-12-28T10:00', 'still': 'x', 'still_sha256': '0' * 64,
                     'plan_sha256': '0' * 64, 'critic': 'SHIP', 'critic_report': 'x', 'her_words': 'ok'}
    assert has(problems(write_plan, d), 'V19', 'lolly')[0]


def test_connections_checklist_missing(write_plan, smoke):
    del smoke['connections']
    assert has(problems(write_plan, smoke), 'V19', 'connections')[0]


def test_connections_empty_without_reason(write_plan, smoke):
    smoke['connections'] = {'checked_by': 'hark', 'items': []}
    probs = problems(write_plan, smoke)
    assert has(probs, 'V03', 'checklist is empty')[0] and has(probs, 'V03', 'cut into parts')[0]


def test_rope_must_be_drawn_per_frame(write_plan, smoke):
    for c in smoke['connections']['items']:
        c['method'] = 'not_split'
    probs = problems(write_plan, smoke)
    assert has(probs, 'V03', 'drawn every frame')[0] and has(probs, 'V03', 'hangs from')[0]


def test_rope_end_floating(write_plan, smoke):
    smoke['connections']['items'][0]['a']['at'] = [0.5, 0.95]
    assert has(problems(write_plan, smoke), 'V03', 'float in the air')[0]


def test_hair_cannot_be_split(write_plan, smoke):
    c = dict(smoke['connections']['items'][0])
    c.update(id='hair', kind='hair', method='drawn_per_frame')
    smoke['connections']['items'].append(c)
    assert has(problems(write_plan, smoke), 'V03', 'cloth and hair')[0]


def test_middle_dot(write_plan, smoke):
    text0(smoke)['text'] = 'This \u00b7 is a TEST'
    assert has(problems(write_plan, smoke), 'V19', 'middle dot')[0]


def test_banned_colour_text(write_plan, smoke):
    smoke['theme'] = {'overrides': {'color': {'text': {'keyword': {'$value': '#FFA23A'}}}}}
    assert has(problems(write_plan, smoke), 'V05', 'orange')[0]


def test_banned_colour_graphic(write_plan, smoke):
    smoke['assets'][0]['draw']['colors'][0] = '#FFC14D'
    assert has(problems(write_plan, smoke), 'V05', 'graphic colour')[0]


def test_shadow_on_headline(write_plan, smoke):
    text0(smoke)['shadow'] = {'blur': 8}
    assert has(problems(write_plan, smoke), 'V06', 'no shadow')[0]


def test_glow_token(write_plan, smoke):
    smoke['theme'] = {'overrides': {'color': {'glow': {'$value': '#FFFFFF'}}}}
    assert has(problems(write_plan, smoke), 'V06', 'glow')[0]


def test_music_refused(write_plan, smoke):
    smoke['music'] = {'file': 'bed.mp3'}
    assert has(problems(write_plan, smoke), 'V10', 'no music')[0]


def test_sfx_not_tied_to_an_on_screen_element(write_plan, smoke):
    smoke['shots'][1]['sfx'][0]['element'] = 'ghost'
    assert has(problems(write_plan, smoke), 'V11', 'on-screen action')[0]


def test_circle_refused(write_plan, smoke):
    smoke['shots'][0]['text'][0]['pointer'] = {'element': 'rig1', 'at': [0.5, 0.5], 'end_marker': 'circle'}
    assert has(problems(write_plan, smoke), 'V17', 'no circles')[0]


def test_text_over_subject(write_plan, smoke):
    smoke['shots'][1]['text'][0]['zone'] = [0.08, 0.30, 0.92, 0.40]
    assert 'C11' in compile_err(write_plan, smoke)


def test_text_early_is_refused_at_compile(write_plan, smoke):
    w, dur = fake_words(smoke)
    p = write_plan(smoke)
    c = Compiler(p, w, dur, root=ROOT)
    tl = c.compile()
    assert all(t['at'] >= t['word_frame'] for s in tl['shots'] for t in s['text'])
    # shift word 0 later than the text anchor resolution can follow: anchor +0f is exact, so craft an early one
    smoke['shots'][0]['text'][0]['at'] = 'w:0+20f'
    assert 'C04' in compile_err(write_plan, smoke)


def test_body_never_cropped(write_plan, smoke):
    smoke['assets'][0]['body'] = True
    smoke['shots'][0]['camera']['keys'][1]['zoom'] = 3.0
    assert 'C07' in compile_err(write_plan, smoke)


def test_test_plan_cannot_use_images(write_plan, smoke):
    smoke['assets'].append({'id': 'pic', 'kind': 'plate', 'file': 'x.png', 'sha256': '0' * 64, 'source': 'own', 'licence': 'own', 'light': 'top'})
    assert has(problems(write_plan, smoke), 'V18', 'TEST plan uses image asset')[0]


def test_unkeyed_green_cutout(write_plan, smoke, tmp_path):
    import numpy as np
    from PIL import Image
    img = np.zeros((64, 64, 3), np.uint8)
    img[...] = (0, 255, 0)
    img[20:40, 20:40] = (200, 50, 50)
    pth = tmp_path / 'hand.png'
    Image.fromarray(img).save(pth)
    d = as_video(smoke)
    d['assets'].append({'id': 'hand', 'kind': 'cutout', 'file': str(pth), 'sha256': V.file_sha(str(pth)), 'source': 'own',
                        'licence': 'own', 'light': 'top-left'})
    assert has(problems(write_plan, d), 'V12', 'audit A3')[0]


def test_stills_mode_skips_only_the_approval_lock(write_plan, smoke):
    d = as_video(smoke)
    _, probs, info = V.validate(write_plan(d), root=ROOT, stills_only=True)
    assert not [p for p in probs if p[:3] in ('V01', 'V02')]
    assert info['approval_skipped_for_stills']
    assert [p for p in probs if p.startswith('V18')]     # every other rule still applies


def test_render_is_a_pure_function_of_timeline_and_frame(write_plan, smoke):
    import hashlib
    from acro5.render import Renderer
    w, dur = fake_words(smoke)
    tl = Compiler(write_plan(smoke), w, dur, root=ROOT).compile()
    f = tl['transitions'][1]['cut'] - 2             # inside the whip (motion blur + offsets)
    a = Renderer(tl, ROOT).frame(f)
    r2 = Renderer(tl, ROOT)
    r2.frame(5)                                     # different history must not change the result
    b = r2.frame(f)
    assert a.shape == (1920, 1080, 3)
    assert hashlib.sha256(a.tobytes()).digest() == hashlib.sha256(b.tobytes()).digest()
