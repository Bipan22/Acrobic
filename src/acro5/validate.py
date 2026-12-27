"""The hard approval lock and rule gate. Runs FIRST in the render workflow; any error stops the run.

Static checks (no voice needed). Timing checks that need the real word timestamps run again in compile.
Every message says what is wrong, where, and which rule it breaks, in plain words.

Codes
  V01 approval missing / not lolly's        V02 approval stale (plan or still changed after her yes)
  V03 physical connections checklist        V04 on-screen text punctuation rules
  V05 banned colours in text / graphics     V06 shadow / glow / outline on text
  V07 text is not the narrator's words      V08 text not anchored on its spoken word
  V09 key word rules                        V10 music (not allowed)
  V11 sound effect not tied to an action    V12 assets (missing, changed, licence, un-keyed green)
  V13 references (unknown asset/part/element)  V14 shot timeline anchors
  V15 tokens (theme)                        V16 fonts (file, hash, weight, glyphs, features)
  V17 circles / rings / pointer markers     V18 TEST plan limits
  V19 schema (unknown field, bad value, bad anchor)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

from pydantic import ValidationError

from . import colour as C
from . import numwords as NW
from . import tokens as T
from .fonts import FontError, Registry, REPO
from .schema import WORD_ANCHOR, Plan

PUNCT = '.,!?;:"()[]{}'


class Problems(list):
    def add(self, code, msg):
        self.append(f'{code} {msg}')


def canonical_sha(raw: dict) -> str:
    """sha256 of the plan without its approval block: what lolly's yes is bound to."""
    body = {k: v for k, v in raw.items() if k != 'approval'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def clean_word(w: str) -> str:
    return w.strip(PUNCT).lower().replace('\u2019', "'")


def spoken_words(plan: Plan) -> list[str]:
    return [clean_word(w) for w in plan.voice.words()]


def text_spoken_tokens(text: str) -> list[str]:
    body = text.split(':', 1)[1] if ':' in text else text     # 'DEPTH: 2,000 M' -> category + spoken words
    return [clean_word(w) for w in body.split() if clean_word(w)]


# ------------------------------------------------------------------ raw scans (before pydantic)
BANNED_TEXT_KEYS = {'shadow', 'drop_shadow', 'glow', 'outline', 'stroke', 'text_shadow', 'bloom'}
CIRCLE_WORDS = ('circle', 'ring', 'ellipse', 'ping', 'end_marker', 'tick')


def _walk(node, path=''):
    if isinstance(node, dict):
        for k, v in node.items():
            yield f'{path}.{k}' if path else k, k, v
            yield from _walk(v, f'{path}.{k}' if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f'{path}[{i}]')


def raw_scan(raw: dict, P: Problems):
    for path, k, v in _walk(raw):
        kl = k.lower()
        if kl == 'music' or (isinstance(v, str) and kl == 'cat' and 'music' in v.lower()):
            P.add('V10', f'{path}: no music, ever (lolly rule): voice + action sound effects + quiet ambience only')
        if '.text[' in path and kl in BANNED_TEXT_KEYS:
            P.add('V06', f'{path}: no {k} on text (lolly rule: no text shadow, no glow on headlines); legibility comes from placing text on a calm darker part of the picture')
        if kl in CIRCLE_WORDS or (kl == 'kind' and isinstance(v, str) and any(c in v.lower() for c in CIRCLE_WORDS[:4])):
            P.add('V17', f'{path}: no circles, rings, pings or end ticks on anything (pointer = thin line + label only)')
    for path, k, v in _walk(raw.get('theme', {})):
        if any(b in k.lower() for b in ('shadow', 'glow')):
            P.add('V06', f'theme.{path}: shadow/glow tokens are not allowed (no text shadow, no headline glow)')


def schema_errors(e: ValidationError, P: Problems):
    for er in e.errors():
        loc = '.'.join(str(x) for x in er['loc'])
        msg = er['msg']
        if er['type'] == 'extra_forbidden':
            msg = 'unknown field (typo?): it would be silently ignored, so it is an error'
        P.add('V19', f'{loc}: {msg}')


# ------------------------------------------------------------------ main entry
def validate(plan_path: str, root: str = REPO, check_files: bool = True, stills_only: bool = False) -> tuple[Plan | None, list[str], dict]:
    P = Problems()
    info: dict = {}
    try:
        raw = json.load(open(plan_path))
    except Exception as ex:
        P.add('V19', f'{plan_path}: not valid JSON ({ex})')
        return None, P, info
    raw_scan(raw, P)
    try:
        plan = Plan.model_validate(raw)
    except ValidationError as e:
        schema_errors(e, P)
        _approval_raw(raw, P, root)
        return None, P, info
    info['plan_sha256'] = canonical_sha(raw)
    _approval(plan, raw, P, root, check_files)
    _test_limits(plan, P)
    _connections(plan, P)
    _refs(plan, P)
    _timeline(plan, P)
    words = spoken_words(plan)
    _text(plan, words, P)
    _sound(plan, P)
    resolved = _theme(plan, P, root)
    if resolved is not None:
        _colours(plan, resolved, P)
        _fonts(plan, resolved, P, root)
    if check_files:
        _assets(plan, P, root)
    info['words'] = len(words)
    if stills_only:                       # approval stills are what lolly approves: the lock is checked on video renders
        info['approval_skipped_for_stills'] = [p for p in P if p[:3] in ('V01', 'V02')]
        P = Problems(p for p in P if p[:3] not in ('V01', 'V02'))
    return plan, P, info


def _approval_raw(raw, P, root):
    if raw.get('kind') == 'video' and not raw.get('approval'):
        P.add('V01', 'this is a content video and has no approval block: lolly must say yes to a still first (STOP GATE). No render.')


def _approval(plan: Plan, raw: dict, P: Problems, root: str, check_files: bool):
    if plan.kind == 'test' and not plan.pipeline_test:
        if plan.approval is not None:
            P.add('V18', 'a TEST plan cannot carry an approval (approvals belong to real videos)')
        return
    a = plan.approval
    if a is None and plan.pipeline_test:
        P.add('V01', 'real-image pipeline TEST: stills only until lolly says yes to the still (STOP GATE). No video render.')
        return
    if a is None:
        P.add('V01', 'content video without lolly\'s approval: show her the still, get her yes, then add the approval block. No render.')
        return
    want = canonical_sha(raw)
    if a.plan_sha256 != want:
        P.add('V02', f'the plan changed after lolly approved it (approved {a.plan_sha256[:12]}, now {want[:12]}): show her the change and get a new yes')
    if check_files:
        sp = os.path.join(root, a.still)
        if not os.path.exists(sp):
            P.add('V01', f'approved still {a.still} is not in the repo')
        elif file_sha(sp) != a.still_sha256:
            P.add('V02', f'approved still {a.still} changed after her yes (sha256 differs)')
        if not os.path.exists(os.path.join(root, a.critic_report)):
            P.add('V01', f'critic report {a.critic_report} is not in the repo (human-viewer-critic must SHIP before lolly sees it)')


def _test_limits(plan: Plan, P: Problems):
    if plan.kind != 'test':
        return
    if not plan.id.startswith('test-'):
        P.add('V18', f'TEST plan id must start with test- (got {plan.id})')
    for a in plan.assets:
        if a.kind != 'procedural' and not plan.pipeline_test:
            P.add('V18', f'TEST plan uses image asset {a.id}: tests are shapes/test cards only (no content); a real-image pipeline TEST must say pipeline_test')
    for s in plan.shots:
        for L in s.layers:
            if L.kind == 'plate' and not plan.pipeline_test:
                P.add('V18', f'{s.id}: TEST plans cannot use plates (unless pipeline_test)')
    for i, ln in enumerate(plan.voice.lines):
        if 'test' not in ln.lower():
            P.add('V18', f'voice line {i} of a TEST plan must say "test" (clearly labelled TEST): {ln!r}')
    if not plan.pipeline_test and not any('TEST' in t.text for s in plan.shots for t in s.text):
        P.add('V18', 'a TEST plan must show the word TEST on screen')


def _connections(plan: Plan, P: Problems):
    con = plan.connections
    assets = {a.id: a for a in plan.assets}
    split = {a.id: a for a in plan.assets if any(p.parent for p in a.parts)}
    if not con.items and not con.none_reason:
        P.add('V03', 'physical connections checklist is empty and gives no reason: list every rope, chain, joint, strap, cloth and hair, and how it stays attached when parts move (or say why there are none)')
    if split and not con.items:
        for aid in split:
            P.add('V03', f'asset {aid} is cut into parts but no connection says how the parts stay attached')
    for c in con.items:
        a = assets.get(c.asset)
        if a is None:
            P.add('V03', f'connection {c.id}: unknown asset {c.asset}')
            continue
        parts = {p.id: p for p in a.parts}
        for end, at in (('a', c.a), ('b', c.b)):
            if at.part not in parts:
                P.add('V03', f'connection {c.id}: end {end} names unknown part {at.part} of {c.asset}')
            elif a.kind == 'rig':
                if not (-0.02 <= at.at[0] <= 1.02 and -0.02 <= at.at[1] <= 1.02):
                    P.add('V03', f'connection {c.id}: end {end} at {at.at} is outside part {at.part} (rig anchors are fractions of the part\'s own box, 0..1): it would float in the air')
            else:
                x0, y0, x1, y1 = parts[at.part].rect
                tol = 0.02
                if not (x0 - tol <= at.at[0] <= x1 + tol and y0 - tol <= at.at[1] <= y1 + tol):
                    P.add('V03', f'connection {c.id}: end {end} at {at.at} is not on part {at.part} (rect {parts[at.part].rect}): it would float in the air')
        if c.kind in ('rope', 'chain', 'strap', 'cable') and c.method != 'drawn_per_frame':
            P.add('V03', f'connection {c.id}: a {c.kind} between moving parts must be drawn every frame from anchor to anchor (method drawn_per_frame), or it breaks at the cut (the balloon mistake)')
        if c.kind == 'joint' and c.method not in ('pivot_joint', 'same_part', 'not_split'):
            P.add('V03', f'connection {c.id}: a joint is a pivot_joint (child rotates about a point inside both parts) or stays in one part')
        if c.kind in ('cloth', 'hair') and c.method not in ('same_part', 'not_split'):
            P.add('V03', f'connection {c.id}: cloth and hair are not simulated, so they must stay in one part (same_part / not_split); never cut them')
        if c.method == 'same_part' and c.a.part != c.b.part:
            P.add('V03', f'connection {c.id}: method same_part but the ends are on different parts')
        if c.method == 'pivot_joint' and c.b.part in parts:
            ch = parts[c.b.part]
            if ch.pivot is None:
                P.add('V03', f'connection {c.id}: child part {ch.id} has no pivot')
            elif c.a.part in parts:
                for pp in (parts[c.a.part], ch):
                    x0, y0, x1, y1 = pp.rect
                    if not (x0 - 0.02 <= ch.pivot[0] <= x1 + 0.02 and y0 - 0.02 <= ch.pivot[1] <= y1 + 0.02):
                        P.add('V03', f'connection {c.id}: pivot {ch.pivot} is not inside part {pp.id}: the joint would visibly open')
    for a in plan.assets:
        if a.kind != 'rig':
            continue
        roots = [p.id for p in a.parts if not p.parent]
        if len(roots) != 1:
            P.add('V03', f'rig {a.id}: {len(roots)} loose top parts {roots}: a rig has ONE top part and every other part hangs from it (parent), or the pieces float apart')
        for p in a.parts:
            src = assets.get(p.src)
            if src is None:
                P.add('V13', f'rig {a.id}: part {p.id} uses unknown cut-out {p.src}')
            elif src.kind != 'cutout':
                P.add('V13', f'rig {a.id}: part {p.id} src {p.src} is a {src.kind}; rig parts are cut-outs')
            if p.parent:
                held = [c for c in con.items if c.asset == a.id and {c.a.part, c.b.part} == {p.parent, p.id}]
                ropes = [c for c in held if c.method == 'drawn_per_frame']
                joints = [c for c in held if c.method == 'pivot_joint']
                if not joints and len(ropes) < 2:
                    P.add('V03', f'rig {a.id}: part {p.id} hangs from {p.parent} by {len(ropes)} rope(s): a hanging part needs 2+ ropes/chains (one lets it spin) or a pivot joint')
        # every piece of a rig must be tied into one object through declared connections
        adj = {p.id: set() for p in a.parts}
        for c in con.items:
            if c.asset == a.id and c.method in ('drawn_per_frame', 'pivot_joint') and c.a.part in adj and c.b.part in adj:
                adj[c.a.part].add(c.b.part)
                adj[c.b.part].add(c.a.part)
        seen, todo = set(), [a.parts[0].id]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += list(adj[n])
        loose = [p.id for p in a.parts if p.id not in seen]
        if loose:
            P.add('V03', f'rig {a.id}: parts {loose} are split off with no declared connection to the rest: list the ropes/chains/joints that hold them (refused: it would look like separate pieces)')
    for aid, a in split.items():
        if a.kind == 'rig':
            continue
        for p in a.parts:
            if not p.parent:
                continue
            ok = [c for c in con.items if c.asset == aid and {c.a.part, c.b.part} == {p.parent, p.id}
                  and c.method in ('drawn_per_frame', 'pivot_joint')]
            if not ok:
                P.add('V03', f'asset {aid}: part {p.id} hangs from {p.parent} but no rope/chain/joint connection keeps them attached')


def _refs(plan: Plan, P: Problems):
    assets = {a.id: a for a in plan.assets}
    for s in plan.shots:
        els = {e.id: e for e in s.elements}
        if len(els) != len(s.elements):
            P.add('V13', f'{s.id}: duplicate element ids')
        for L in s.layers:
            if L.kind == 'plate':
                if L.asset not in assets:
                    P.add('V13', f'{s.id}: plate asset {L.asset} is not in assets')
                elif assets[L.asset].kind != 'plate':
                    P.add('V13', f'{s.id}: {L.asset} is used as a plate but is a {assets[L.asset].kind}')
            if L.kind == 'testcard' and plan.kind != 'test':
                P.add('V18', f'{s.id}: test cards are only allowed in TEST plans')
        for e in s.elements:
            a = assets.get(e.asset)
            if a is None:
                P.add('V13', f'{s.id}/{e.id}: unknown asset {e.asset}')
                continue
            if a.kind == 'plate':
                P.add('V13', f'{s.id}/{e.id}: {e.asset} is a plate; elements are cut-outs or procedural')
            pids = {p.id: p for p in a.parts}
            for f in e.follow:
                if f.part not in pids:
                    P.add('V13', f'{s.id}/{e.id}: follow-through part {f.part} is not a part of {a.id}')
                elif not pids[f.part].parent:
                    P.add('V13', f'{s.id}/{e.id}: part {f.part} has no parent to swing from')
        for t in s.text:
            if t.pointer and t.pointer.element not in els:
                P.add('V13', f'{s.id}: pointer of {t.text!r} points at unknown element {t.pointer.element}')
        for x in s.sfx:
            if x.element not in els:
                P.add('V11', f'{s.id}: sound {x.cat!r} at {x.at} is tied to element {x.element!r}, which is not in this shot (every sound must belong to an on-screen action)')


def _timeline(plan: Plan, P: Problems):
    for i, s in enumerate(plan.shots):
        if i == 0 and s.start != '0f':
            P.add('V14', f'{s.id}: the first shot must start at 0f (the first frame is the hook; no silent intro)')
        if i > 0 and s.start != 'prev.end':
            P.add('V14', f'{s.id}: start must be prev.end so shots touch (a gap or overlap otherwise)')
        if i == 0 and s.transition_in.kind != 'cut':
            P.add('V14', f'{s.id}: the first shot cannot transition in')
    if plan.shots[-1].end != 'end':
        P.add('V14', f'{plan.shots[-1].id}: the last shot must end at end')


def _text(plan: Plan, words: list[str], P: Problems):
    for s in plan.shots:
        for t in s.text:
            m = WORD_ANCHOR.match(t.at)
            wi = int(m['wi'])
            toks = text_spoken_tokens(t.text)
            if not toks:
                P.add('V07', f'{s.id}: {t.text!r} has no spoken words')
                continue
            if wi >= len(words):
                P.add('V08', f'{s.id}: {t.text!r} anchored at {t.at} but the narration has only {len(words)} words')
                continue
            if NW.match_at(toks, words, wi):
                continue
            where = [i for i in range(len(words)) if NW.match_at(toks, words, i)]
            if where:
                P.add('V08', f'{s.id}: {t.text!r} is anchored at {t.at} ({words[wi]!r}) but its words are spoken at '
                      + ', '.join(f'w:{i}' for i in where) + ' (text must land ON its spoken word)')
            else:
                P.add('V07', f'{s.id}: on-screen text {t.text!r} is not the narrator\'s exact words (no paraphrase; a "CATEGORY:" prefix is allowed)')


def _sound(plan: Plan, P: Problems):
    for s in plan.shots:
        if len(s.sfx) != len({(x.at, x.cat) for x in s.sfx}):
            P.add('V11', f'{s.id}: the same sound category twice on one anchor')


def _theme(plan: Plan, P: Problems, root: str):
    try:
        base = os.path.join(root, plan.theme.base)
        resolved, _ = T.build([base], plan.theme.overrides or None)
        return resolved
    except FileNotFoundError:
        P.add('V15', f'theme base {plan.theme.base} not found')
    except T.TokenError as e:
        P.add('V15', str(e).replace('\n', ' '))
    return None


def _colours(plan: Plan, resolved: dict, P: Problems):
    for name, (typ, val) in resolved.items():
        if typ != 'color':
            continue
        graphic = name.startswith('color.text.') or name in ('color.pointer',) or name.startswith('color.graphic.')
        if graphic and C.banned_warm(val):
            P.add('V05', f'{name} = {val}: no orange, yellow, gold or amber in text or graphics (lolly rule, 13 Nov)')
    danger = resolved.get('color.danger', (None, None))[1]
    for name in ('color.text.keyword', 'color.text.number', 'color.text.primary', 'color.text.label'):
        if name in resolved and danger and resolved[name][1].upper() == danger.upper():
            P.add('V05', f'{name} uses the danger coral: coral is for danger only')
    for a in plan.assets:
        if a.kind == 'procedural' and a.draw:
            for col in [a.draw.color] + list(a.draw.colors):
                if C.banned_warm(col):
                    P.add('V05', f'asset {a.id}: graphic colour {col} is orange/yellow/gold/amber (not allowed)')


def _fonts(plan: Plan, resolved: dict, P: Problems, root: str):
    reg = Registry(root)
    roles = {'headline': 'type.headline', 'label': 'type.label', 'number': 'type.number'}
    for role, tok in list(roles.items()) + [('keyword', 'type.keyword')]:
        if tok not in resolved:
            P.add('V15', f'theme has no {tok}')
            continue
        ty = resolved[tok][1]
        try:
            inst = reg.instance(ty['fontFamily'], ty['fontWeight'], 80)
        except FontError as e:
            P.add('V16', f'{tok}: {e}')
            continue
        for f, on in (ty.get('features') or {}).items():
            if on and f not in ('kern', 'liga') and f not in inst.features:
                P.add('V16', f'{tok}: {ty["fontFamily"]["file"]} has no {f!r} feature, which this role requires')
        # every string this role will draw
        for s in plan.shots:
            for t in s.text:
                if role == 'keyword':
                    if t.keyword is None:
                        continue
                    strings = [t.keyword]
                elif t.role != role:
                    continue
                else:
                    strings = [w for w in t.text.split() if w != t.keyword]
                for w in strings:
                    txt = w.upper() if ty.get('case') == 'upper' else w
                    miss = inst.missing(txt)
                    if miss:
                        P.add('V16', f'{s.id}: {ty["fontFamily"]["file"]} has no glyph for {miss} in {txt!r}')
                    else:
                        try:
                            inst.shape(txt, 80)
                        except FontError as e:
                            P.add('V16', f'{s.id}: {e}')


def _assets(plan: Plan, P: Problems, root: str):
    import numpy as np
    from PIL import Image
    for a in plan.assets:
        if a.kind in ('procedural', 'rig'):
            continue
        p = os.path.join(root, a.file)
        if not os.path.exists(p):
            P.add('V12', f'asset {a.id}: file {a.file} is missing')
            continue
        if file_sha(p) != a.sha256:
            P.add('V12', f'asset {a.id}: {a.file} changed (sha256 differs from the plan)')
        try:
            im = Image.open(p)
            im.load()
        except Exception as ex:
            P.add('V12', f'asset {a.id}: cannot open image ({ex})')
            continue
        arr = np.asarray(im.convert('RGBA'), np.float32)
        rgb, al = arr[..., :3], arr[..., 3]
        green = (rgb[..., 1] > 150) & (rgb[..., 1] > 1.4 * rgb[..., 0]) & (rgb[..., 1] > 1.4 * rgb[..., 2])
        if a.kind == 'cutout':
            border = np.concatenate([al[:4].ravel(), al[-4:].ravel(), al[:, :4].ravel(), al[:, -4:].ravel()])
            transparent_border = (border < 10).mean()
            if a.key is None and transparent_border < 0.9:
                P.add('V12', f'asset {a.id}: cut-out has no transparent background and no key step: it would flash its background on screen (audit A3, the 38.8 s green flash)')
            if a.key is None:
                opaque = al > 200
                if opaque.any() and (green & opaque).mean() / max(opaque.mean(), 1e-9) > 0.2:
                    P.add('V12', f'asset {a.id}: over 20 % of its opaque pixels are chroma green: un-keyed green screen (audit A3)')
        else:
            if green.mean() > 0.2:
                P.add('V12', f'asset {a.id}: plate is dominated by chroma green')


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='validate a plan (the approval lock)')
    ap.add_argument('plan')
    ap.add_argument('--no-files', action='store_true')
    ap.add_argument('--json', default='')
    ap.add_argument('--stills-only', action='store_true', help='approval stills: everything except the approval lock')
    a = ap.parse_args(argv)
    plan, probs, info = validate(a.plan, check_files=not a.no_files, stills_only=a.stills_only)
    rep = {'plan': a.plan, 'ok': not probs, 'problems': list(probs), **info}
    if a.json:
        json.dump(rep, open(a.json, 'w'), indent=1)
    if probs:
        print(f'PLAN REJECTED: {len(probs)} problem(s) in {a.plan}')
        for p in probs:
            print('  - ' + p)
            if os.environ.get('GITHUB_ACTIONS'):
                print(f'::error title=plan rejected::{p}')
        sys.exit(1)
    print(f'plan OK: {a.plan} ({plan.kind}, {len(plan.shots)} shots, {info.get("words")} narration words)')


if __name__ == '__main__':
    main()
