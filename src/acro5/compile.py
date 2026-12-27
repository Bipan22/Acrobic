"""Compile ONCE: plan + word timestamps (+ audio length) -> frozen timeline.json that every render runner reads.

After this nothing is looked up again: every time is an integer frame (half-up, once), every motion is a
per-frame array (camera, elements, follow-through), every glyph is (font file, weight, size, glyph id, x, y),
every random number is drawn from the plan seed. Render = pure function of (timeline, frame).

Compile-time checks (they need the real voice timing, so they cannot all run in validate):
  C01 narration word times ordered / non-overlapping     C02 shot ranges contiguous and non-empty
  C03 transition longer than half a neighbouring shot    C04 text not ON its spoken word (never early, <= 0.25 s late)
  C05 reading time (>= 1 s and 0.3 s per word)           C06 more than 2 text items on screen
  C07 a body (person/creature) cropped by the frame       C08 camera move shows a plate edge
  C09 text contrast against the actual picture under it  C10 text does not fit its zone / label below 52 px
  C11 text overlapping a subject (element)            C12 empty opening (the hero is not on screen from frame 0)
  C13 a prepared cut-out / depth map from the GitHub assets job is missing
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys

import numpy as np

from . import easing as E
from . import geom as G
from . import motion as M
from . import tokens as T
from .fonts import REPO, Registry
from .schema import ANCHOR, PROFILES, Plan
from .validate import text_spoken_tokens, spoken_words

CODE_FILES = ['schema.py', 'validate.py', 'compile.py', 'render.py', 'motion.py', 'geom.py', 'easing.py',
              'colour.py', 'fonts.py', 'prep.py', 'tokens.py', 'encode.py', 'numwords.py']


class CompileError(ValueError):
    pass


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=True, default=_np).encode()


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def code_hash() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for f in CODE_FILES:
        b = open(os.path.join(here, f), 'rb').read()
        h.update(len(b).to_bytes(8, 'big'))
        h.update(b)
    return h.hexdigest()


def ms(d):
    return d['value'] / (1000.0 if d['unit'] == 'ms' else 1.0)


class Compiler:
    def __init__(self, plan_path: str, words: list[dict], audio_s: float | None = None, root: str = REPO,
                 ffmpeg_version: str = ''):
        raw = json.load(open(plan_path))
        self.raw = raw
        self.plan = Plan.model_validate(raw)
        self.root = root
        self.P = PROFILES[self.plan.format]
        self.fps = self.P.fps
        self.W, self.H = self.P.width, self.P.height
        self.ss = min(self.W, self.H) / 100.0
        self.words = words
        self.audio_s = audio_s
        self.ffv = ffmpeg_version
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.tok, _ = T.build([os.path.join(root, self.plan.theme.base)], self.plan.theme.overrides or None)
        self.fonts = Registry(root)

    def tv(self, name):
        if name not in self.tok:
            raise CompileError(f'theme has no token {name}')
        return self.tok[name][1]

    # ------------------------------------------------------------------ time
    def frame_of(self, anchor: str, prev_end, total) -> int:
        m = ANCHOR.match(anchor)
        if m['f'] is not None:
            f = int(m['f'])
        elif m['s'] is not None:
            f = E.to_frame(float(m['s']), self.fps)
        elif m['wi'] is not None:
            i = int(m['wi'])
            if i >= len(self.words):
                raise CompileError(f'anchor {anchor}: the narration has only {len(self.words)} words')
            w = self.words[i]
            f = E.to_frame(w['e'] if m['edge'] == 'end' else w['s'], self.fps)
        elif anchor.startswith('prev.end'):
            if prev_end is None:
                raise CompileError('prev.end used on the first shot')
            f = prev_end
        else:
            f = total
        if m['sign']:
            f += int(m['off']) * (1 if m['sign'] == '+' else -1)
        return f

    # ------------------------------------------------------------------ main
    def compile(self) -> dict:
        plan, fps, W, H = self.plan, self.fps, self.W, self.H
        self._check_words()
        end_s = self.audio_s if self.audio_s else (self.words[-1]['e'] + plan.voice.tail_s)
        total = E.to_frame(end_s, fps)
        # shot ranges
        ranges, prev = [], None
        for i, s in enumerate(plan.shots):
            a = self.frame_of(s.start, prev, total)
            b = self.frame_of(s.end, prev, total)
            if prev is not None and a != prev:
                self.errors.append(f'C02 {s.id}: starts at frame {a}, previous ends at {prev} (gap or overlap)')
            if b <= a:
                self.errors.append(f'C02 {s.id}: empty or negative range [{a}, {b})')
            ranges.append((a, b))
            prev = b
        if ranges and ranges[0][0] != 0:
            self.errors.append('C02 the first shot must start at frame 0')
        if prev != total:
            self.errors.append(f'C02 the last shot ends at {prev}, the voice-over is {total} frames')
        if self.errors:
            raise CompileError('\n'.join(self.errors))
        # transitions: frames before / after each cut
        trans = []
        for i, s in enumerate(plan.shots):
            tr = s.transition_in
            F = tr.frames
            fin, fout = F // 2, F - F // 2
            if i > 0 and F:
                la = ranges[i - 1][1] - ranges[i - 1][0]
                lb = ranges[i][1] - ranges[i][0]
                if F > la // 2 or F > lb // 2:
                    self.errors.append(f'C03 {s.id}: {F}-frame {tr.kind} is longer than half of a neighbouring shot ({la} / {lb} frames)')
            trans.append({'kind': tr.kind, 'frames': F, 'in': fin, 'out': fout, 'dir': tr.dir, 'peak_px': tr.peak_px,
                          'shutter': tr.shutter, 'cut': ranges[i][0], 'cause': tr.cause})
        assets = self._bake_assets()
        shots = []
        for i, s in enumerate(plan.shots):
            a, b = ranges[i]
            pre = trans[i]['in'] if trans[i]['kind'] == 'dissolve' else 0
            post = trans[i + 1]['out'] if i + 1 < len(trans) and trans[i + 1]['kind'] == 'dissolve' else 0
            shots.append(self._bake_shot(i, s, a, b, a - pre, b + post, trans, assets, total))
        tl = {
            'schema': 'acrobic.timeline/5', 'plan_id': plan.id, 'kind': plan.kind, 'frames': total, 'fps': fps,
            'width': W, 'height': H, 'safe': list(self.P.safe), 'gop': self.P.gop, 'seed': plan.seed, 'grain': plan.grain,
            'finish': {k: self.tv(f'finish.{k}') for k in ('exposure', 'contrast', 'saturation', 'vignette')},
            'assets': assets, 'shots': shots, 'transitions': trans,
            'words': [{**w, 'frame': E.to_frame(w['s'], fps)} for w in self.words],
            'ambience': plan.ambience.model_dump() if plan.ambience else None,
            'audio_s': end_s,
        }
        self._check_text_overlap(tl)
        self._check_opening(tl)
        self._check_body_and_plates(tl)
        self._check_text_over_subjects(tl)
        if not self.errors:
            self._check_contrast(tl)
        tl['meta'] = {'code': code_hash(), 'fonts': self.fonts.used, 'ffmpeg': self.ffv,
                      'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                   'opencv': __import__('cv2').__version__, 'machine': platform.machine()},
                      'plan_sha256': hashlib.sha256(canon({k: v for k, v in self.raw.items() if k != 'approval'})).hexdigest(),
                      'warnings': self.warnings}
        tl['hash'] = hashlib.sha256(canon({k: v for k, v in tl.items() if k != 'hash'})).hexdigest()
        if self.errors:
            raise CompileError('plan rejected at compile:\n  ' + '\n  '.join(self.errors))
        return tl

    # ------------------------------------------------------------------ checks
    def _check_words(self):
        want = self.plan.voice.words()
        if len(self.words) != len(want):
            raise CompileError(f'C01 word timestamps: {len(self.words)} timed words, the script has {len(want)}')
        for a, b in zip(self.words, self.words[1:]):
            if b['s'] < a['e'] - 1e-6:
                self.errors.append(f"C01 narration words overlap: {a['w']!r} ends {a['e']:.3f}, {b['w']!r} starts {b['s']:.3f}")
        for w in self.words:
            if w['e'] <= w['s']:
                self.errors.append(f"C01 word {w['w']!r} ends before it starts")

    def _bake_assets(self) -> dict:
        from PIL import Image
        from . import prep as PR
        from .validate import file_sha
        out = {}
        parallax = {L.asset for s in self.plan.shots for L in s.layers if L.kind == 'plate' and L.parallax}
        order = [a for a in self.plan.assets if a.kind != 'rig'] + [a for a in self.plan.assets if a.kind == 'rig']
        for a in order:
            d = a.model_dump()
            try:
                if a.kind == 'procedural':
                    d['size'] = [a.draw.w, a.draw.h]
                elif a.kind == 'rig':
                    d['size'] = list(a.canvas)
                    d['src_assets'] = {p.id: out[p.src] for p in a.parts}
                else:
                    with Image.open(os.path.join(self.root, a.file)) as im:
                        d['size'] = list(im.size)
                    if a.key and a.key.mode != 'flat':
                        pp = PR.prepared_path(d, self.root)
                        d['prepared_sha256'] = file_sha(pp) if os.path.exists(pp) else None
                    if a.id in parallax:
                        dp = PR.depth_path(d, self.root)
                        if not os.path.exists(dp):
                            raise PR.PreparedMissing(f'plate {a.id}: depth map {os.path.basename(dp)} missing (GitHub assets job)')
                        d['depth_sha256'] = file_sha(dp)
                if a.kind != 'plate':
                    A = PR.load_asset(d, self.root)
                    al = A['full'][..., 3]
                    ys, xs = np.nonzero(al > 0.05)
                    d['opaque_bbox'] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else [0, 0, 1, 1]
                    if a.kind == 'rig':
                        d['placed'] = A['placed']
            except PR.PreparedMissing as ex:
                raise CompileError(f'C13 {ex}')
            out[a.id] = d
        # rope anchors -> asset pixels, snapped to the real silhouette edge (resolved ONCE, here)
        self.anchor_px = {}
        for c in self.plan.connections.items:
            d = out.get(c.asset)
            if d is None or d['kind'] == 'plate':
                continue
            A = PR.load_asset(d, self.root)
            if c.a.part in A['parts'] and c.b.part in A['parts']:
                self.anchor_px[c.id] = (PR.resolve_anchor(A, d, c.a.model_dump()), PR.resolve_anchor(A, d, c.b.model_dump()))
        return {a.id: out[a.id] for a in self.plan.assets}

    def _bake_shot(self, idx, s, a, b, la, lb, trans, assets, total) -> dict:
        fps, W, H = self.fps, self.W, self.H
        frames = np.arange(la, lb, dtype=np.float64)
        fo = lambda anc: self.frame_of(anc, a, total)
        prev_end = a
        cam_keys = []
        for k in s.camera.keys:
            cam_keys.append({'frame': self.frame_of(k.at, prev_end, total), 'zoom': k.zoom, 'pan': list(k.pan),
                             'roll_deg': k.roll_deg, 'curve': k.curve, 'spring': k.spring.model_dump() if k.spring else None})
        cam_keys.sort(key=lambda k: k['frame'])
        shakes = [{'frame': fo(x.at), 'amp_px': x.amp_px, 'hz': x.hz, 'decay_s': x.decay_s} for x in s.camera.shake]
        cam = M.camera_tracks(cam_keys, frames, fps, s.camera.drift.model_dump(), shakes, self.plan.seed + idx)
        # transition offsets (whip) and exposure (flash) on this shot's frames
        n = len(frames)
        cam['whipx'] = np.zeros(n)
        cam['whipy'] = np.zeros(n)
        cam['blur'] = np.zeros(n)
        cam['flash'] = np.zeros(n)
        for side, tr in (('in', trans[idx]), ('out', trans[idx + 1] if idx + 1 < len(trans) else None)):
            if not tr or tr['kind'] not in ('whip', 'flash') or not tr['frames']:
                continue
            fin, fout, cut = tr['in'], tr['out'], tr['cut']
            if tr['kind'] == 'whip':
                oin, vin, oout, vout = M.whip_profile(fin, fout, tr['peak_px'])
                dx, dy = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}[tr['dir']]
                if side == 'out':
                    for j in range(fin):
                        k = cut - fin + j - la
                        if 0 <= k < n:
                            cam['whipx'][k] = dx * oin[j]
                            cam['whipy'][k] = dy * oin[j]
                            cam['blur'][k] = vin[j] * tr['shutter']
                else:
                    for j in range(fout):
                        k = cut + j - la
                        if 0 <= k < n:
                            cam['whipx'][k] = dx * oout[j]
                            cam['whipy'][k] = dy * oout[j]
                            cam['blur'][k] = vout[j] * tr['shutter']
            else:  # flash: exposure rises to the cut (accelerating), decays after; the cut hides at the peak
                if side == 'out':
                    for j in range(fin):
                        k = cut - fin + j - la
                        if 0 <= k < n:
                            cam['flash'][k] = ((j + 1) / fin) ** 2
                else:
                    for j in range(fout):
                        k = cut + j - la
                        if 0 <= k < n:
                            cam['flash'][k] = (1 - j / fout) ** 1.5
        cam['whipdir'] = trans[idx]['dir'] if trans[idx]['kind'] == 'whip' else (trans[idx + 1]['dir'] if idx + 1 < len(trans) and trans[idx + 1]['kind'] == 'whip' else 'left')
        # light events
        lights, flash_ev = [], []
        for L in s.light:
            if L.kind == 'pool':
                lights.append(L.model_dump())
            else:
                f0 = fo(L.at)
                t = frames / fps
                t0 = f0 / fps
                up = np.clip((t - (t0 - L.rise_s)) / L.rise_s, 0, 1) ** 2
                down = np.exp(-np.clip(t - t0, 0, None) / (L.decay_s / 3))
                cam['flash'] = np.maximum(cam['flash'], np.where(t < t0, up, down) * L.strength)
        # layers (random choices drawn here, once)
        layers = []
        for li, L in enumerate(s.layers):
            d = L.model_dump()
            if L.kind == 'particles':
                rng = np.random.default_rng([self.plan.seed, idx, li])
                c = L.count
                d['p'] = {'x': rng.random(c).tolist(), 'y': rng.random(c).tolist(),
                          'size': rng.uniform(*L.size_px, c).tolist(), 'alpha': rng.uniform(*L.opacity, c).tolist(),
                          'depth': rng.uniform(*L.depth, c).tolist(), 'phase': (rng.random(c) * 6.2832).tolist()}
            layers.append(d)
        # elements
        els = []
        for e in s.elements:
            asset = assets[e.asset]
            sw, sh = asset['size']
            base_s = e.height * H / sh
            ed = e.model_dump(by_alias=True)
            rng = np.random.default_rng([self.plan.seed, idx, 1000 + len(els)])
            ed['phase'] = float(rng.random() * 6.2832)
            for m in ed['motion']:
                if 'at' in m:
                    m['frame'] = fo(m['at'])
            tr = M.element_tracks(ed, frames, fps, W, H)
            tr['scale'] = tr['scale'] * base_s
            follows = {}
            parts = {p['id']: p for p in asset['parts']}
            for f in e.follow:
                p = parts[f.part]
                piv = (p['pivot'][0] * sw, p['pivot'][1] * sh)
                cxp = ((p['rect'][0] + p['rect'][2]) / 2 * sw, (p['rect'][1] + p['rect'][3]) / 2 * sh)
                Lpx = math.hypot(cxp[0] - piv[0], cxp[1] - piv[1]) * base_s
                pvx, pvy = [], []
                for k in range(n):
                    Mx = G.element_matrix(tr['x'][k], tr['y'][k], tr['scale'][k], tr['rot'][k], e.flip, sw, sh)
                    q = G.apply(Mx, [piv])[0]
                    pvx.append(q[0])
                    pvy.append(q[1])
                follows[f.part] = M.pendulum(np.array(pvx), np.array(pvy), fps, Lpx, f.freq_hz, f.zeta, f.max_deg, f.gain).tolist()
            look = e.look
            if look is None and asset['kind'] in ('cutout', 'rig'):
                from .schema import Look
                look = Look()
            els.append({'id': e.id, 'asset': e.asset, 'depth': e.depth, 'z': e.z, 'flip': e.flip, 'body': asset['body'],
                        'track': {k: np.round(v, 4).tolist() for k, v in tr.items()}, 'follow': follows,
                        'look': look.model_dump() if look else None, 'keep_clear': e.keep_clear, 'step_fps': e.step_fps})
        els.sort(key=lambda x: x['z'])
        ropes = []
        for c in self.plan.connections.items:
            if c.method == 'drawn_per_frame' and any(x['asset'] == c.asset for x in els):
                rd = c.model_dump()
                if c.id in self.anchor_px:
                    rd['a']['px'], rd['b']['px'] = self.anchor_px[c.id]
                ropes.append(rd)
        # text
        texts = [self._bake_text(t, s.id, a, b, total) for t in s.text]
        sfx = [{'frame': fo(x.at), 'action': x.action, 'element': x.element, 'cat': x.cat, 'strength': x.strength}
               for x in s.sfx]
        return {'id': s.id, 'purpose': s.purpose, 'start': a, 'end': b, 'live': [la, lb], 'layers': layers,
                'elements': els, 'ropes': ropes, 'lights': lights,
                'camera': {k: (np.round(v, 5).tolist() if isinstance(v, np.ndarray) else v) for k, v in cam.items()},
                'text': texts, 'sfx': sfx}

    # ------------------------------------------------------------------ text
    def _bake_text(self, t, shot_id, s0, s1, total) -> dict:
        fps, W, H = self.fps, self.W, self.H
        at = self.frame_of(t.at, s0, total)
        m = ANCHOR.match(t.at)
        wi = int(m['wi'])
        word_frame = E.to_frame(self.words[wi]['s'], fps)
        lead = int(self.tv('rule.text_lead_frames'))
        late = E.to_frame(self.tv('rule.text_late_s'), fps)
        if not (word_frame - lead <= at <= word_frame + late):
            self.errors.append(f'C04 {shot_id}: {t.text!r} enters at frame {at}, its word {self.words[wi]["w"]!r} is spoken at frame {word_frame} (allowed {-lead}..+{late} frames: on the word, never before)')
        if not (s0 <= at < s1):
            self.errors.append(f'C04 {shot_id}: {t.text!r} enters at frame {at}, outside its shot [{s0}, {s1})')
        until = self.frame_of(t.until, s0, total) if t.until else s1
        until = min(until, s1)
        hold = (until - at) / fps
        nw = len(t.text.split())
        need = max(self.tv('rule.reading_min_hold_s'), self.tv('rule.reading_s_per_word') * nw)
        if hold + 1e-9 < need:
            self.errors.append(f'C05 {shot_id}: {t.text!r} is on screen {hold:.2f} s, needs {need:.2f} s to be read')
        # layout inside zone ∩ safe area
        zx0, zy0, zx1, zy1 = t.zone
        sx0, sy0, sx1, sy1 = self.P.safe
        box = [max(zx0, sx0) * W, max(zy0, sy0) * H, min(zx1, sx1) * W, min(zy1, sy1) * H]
        if box[2] - box[0] < 0.3 * W or box[3] - box[1] < 0.03 * H:
            self.errors.append(f'C10 {shot_id}: {t.text!r}: zone {t.zone} hardly overlaps the safe area {self.P.safe}')
        role_tok = {'headline': 'type.headline', 'label': 'type.label', 'number': 'type.number'}[t.role]
        ty = self.tv(role_tok)
        runs = []
        for w in t.text.split():
            if t.role == 'headline' and w == t.keyword:
                tyw, col, kind = self.tv('type.keyword'), self.tv('color.text.keyword'), 'keyword'
            elif t.role == 'headline':
                tyw, col, kind = ty, self.tv('color.text.primary'), 'text'
            elif t.role == 'number':
                tyw = ty
                col = self.tv('color.text.number') if any(c.isdigit() for c in w) else self.tv('color.text.unit')
                kind = 'number'
            else:
                tyw, col, kind = ty, self.tv('color.text.label'), 'label'
            runs.append((w, tyw, col, kind))
        size = self._px(ty['fontSize'])
        min_size = self._px(ty.get('minSize', ty['fontSize']))
        laid = None
        while True:
            laid = self._layout(runs, size, box, ty)
            if laid is not None or size <= min_size + 1e-6:
                break
            size = max(min_size, size * 0.94)
        if laid is None:
            self.errors.append(f'C10 {shot_id}: {t.text!r} does not fit its zone even at the minimum size')
            laid = {'words': [], 'lines': 0, 'bbox': box}
        if t.role == 'label' and size < self.tv('rule.label_min_px_1080') * min(W, H) / 1080 - 0.01:
            self.errors.append(f'C10 {shot_id}: label {t.text!r} would be {size:.0f} px; labels must be >= 52 px at 1080 (phone-readable)')
        pointer = None
        if t.pointer:
            pointer = {'element': t.pointer.element, 'at': list(t.pointer.at), 'color': self.tv('color.pointer'),
                       'width': self._px(self.tv('size.pointer_stroke'))}
        return {'role': t.role, 'text': t.text, 'at': at, 'word_frame': word_frame, 'until': until, 'size': round(size, 3),
                'entrance': t.entrance, 'enter_s': ms(self.tv('duration.text_enter')), 'exit_s': ms(self.tv('duration.text_exit')),
                'stagger_s': ms(self.tv('duration.word_stagger')), 'letter_s': ms(self.tv('duration.letter_step')),
                'curve': self.tv('curve.enter'), 'blur_px': self.tv('motion.text_blur_ss') * self.ss,
                'rise_px': self.tv('motion.text_rise_ss') * self.ss, 'box': laid['bbox'], 'words': laid['words'],
                'pointer': pointer, 'shot': shot_id}

    def _px(self, dim):
        return dim['value'] * self.ss if dim['unit'] == 'ss' else dim['value']

    def _layout(self, runs, size, box, ty):
        maxw = box[2] - box[0]
        shaped = []
        for w, tyw, col, kind in runs:
            inst = self.fonts.instance(tyw['fontFamily'], tyw['fontWeight'], size)
            txt = w.upper() if tyw.get('case') == 'upper' else w
            feats = {f: bool(v) for f, v in (tyw.get('features') or {'kern': True}).items()}
            glyphs, adv = inst.shape(txt, size, feats, tyw.get('letterSpacing', 0.0))
            space = inst.shape(' ', size)[1]
            asc, desc = inst.metrics(size)
            shaped.append({'text': txt, 'family': tyw['fontFamily'], 'weight': tyw['fontWeight'], 'color': col, 'kind': kind,
                           'glyphs': [[int(g), round(x, 3), round(y, 3)] for g, x, y in glyphs], 'adv': adv, 'space': space,
                           'asc': asc, 'desc': desc})
        lines, cur, curw = [], [], 0.0
        for sh in shaped:
            add = sh['adv'] if not cur else curw + cur[-1]['space'] + sh['adv']
            if cur and add > maxw:
                lines.append(cur)
                cur, curw = [sh], sh['adv']
            else:
                curw = add
                cur.append(sh)
        if cur:
            lines.append(cur)
        widths = [sum(x['adv'] for x in L) + sum(x['space'] for x in L[:-1]) for L in lines]
        if any(w > maxw for w in widths):
            return None
        lh = size * ty.get('lineHeight', 1.1)
        block_h = lh * len(lines)
        if block_h > box[3] - box[1]:
            return None
        asc = max(x['asc'] for x in shaped)
        y = box[1] + (box[3] - box[1] - block_h) / 2 + asc * 0.92
        out, idx = [], 0
        bx0, by0, bx1, by1 = 1e9, 1e9, -1e9, -1e9
        for L, wdt in zip(lines, widths):
            x = box[0] + (maxw - wdt) / 2           # centred lines
            for sh in L:
                out.append({k: sh[k] for k in ('text', 'family', 'weight', 'color', 'kind', 'glyphs')} |
                           {'x': round(x, 3), 'y': round(y, 3), 'size': size, 'i': idx})
                bx0, bx1 = min(bx0, x), max(bx1, x + sh['adv'])
                by0, by1 = min(by0, y - sh['asc']), max(by1, y + sh['desc'])
                x += sh['adv'] + sh['space']
                idx += 1
            y += lh
        return {'words': out, 'lines': len(lines), 'bbox': [bx0, by0, bx1, by1]}

    def _check_text_overlap(self, tl):
        cap = int(self.tv('rule.text_max_items'))
        cnt = np.zeros(tl['frames'] + 1, int)
        for s in tl['shots']:
            for t in s['text']:
                cnt[t['at']:t['until']] += 1
        bad = np.nonzero(cnt > cap)[0]
        if len(bad):
            self.errors.append(f'C06 more than {cap} text items on screen at frames {int(bad[0])}..{int(bad[-1])}')

    def _check_opening(self, tl):
        """C12: the first frame is the hook. If the first shot has elements, one of them must be at least half on
        screen from frame 0 (prototype flaw: 0.8 s of empty sky before the balloon flew in)."""
        W, H = self.W, self.H
        s = tl['shots'][0]
        if not s['elements']:
            return
        cam = s['camera']
        first = None
        for k in range(min(len(cam['zoom']), s['end'] - s['live'][0])):
            for e in s['elements']:
                a = tl['assets'][e['asset']]
                tr = e['track']
                Mx = G.camera_matrix(cam, k, e['depth'], W, H, (cam['whipx'][k], cam['whipy'][k])) @ \
                    G.element_matrix(tr['x'][k], tr['y'][k], tr['scale'][k], tr['rot'][k], e['flip'], *a['size'])
                pts = G.apply(Mx, G.rect_corners(*a['opaque_bbox']))
                x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
                area = max((x1 - x0) * (y1 - y0), 1e-6)
                vis = max(0, min(x1, W) - max(x0, 0)) * max(0, min(y1, H) - max(y0, 0)) / area
                if vis >= 0.5:
                    first = k
                    break
            if first is not None:
                break
        if first is None or first > 2:
            self.errors.append(f'C12 {s["id"]}: empty opening: no subject is on screen until frame {first if first is not None else "never"} (the first frame is the hook)')

    def _check_body_and_plates(self, tl):
        W, H = self.W, self.H
        for s in tl['shots']:
            cam = s['camera']
            la = s['live'][0]
            moving = np.array(cam['blur']) > 0
            for e in s['elements']:
                if not e['body']:
                    continue
                a = tl['assets'][e['asset']]
                sw, sh = a['size']
                tr = e['track']
                worst = None
                for k in range(len(tr['x'])):
                    f = la + k
                    if not (s['start'] <= f < s['end']) or moving[k]:
                        continue
                    Mx = G.camera_matrix(cam, k, e['depth'], W, H, (cam['whipx'][k], cam['whipy'][k])) @ \
                        G.element_matrix(tr['x'][k], tr['y'][k], tr['scale'][k], tr['rot'][k], e['flip'], sw, sh)
                    pts = G.apply(Mx, G.rect_corners(*a['opaque_bbox']))   # the opaque body, not the image margins
                    if pts[:, 0].min() < -1 or pts[:, 1].min() < -1 or pts[:, 0].max() > W + 1 or pts[:, 1].max() > H + 1:
                        worst = f
                        break
                if worst is not None:
                    self.errors.append(f'C07 {s["id"]}/{e["id"]}: the body is cropped by the frame at frame {worst} (head to feet must stay in frame)')
            for L in s['layers']:
                if L['kind'] != 'plate':
                    continue
                pw, ph = tl['assets'][L['asset']]['size']
                cover = max(W / pw, H / ph) * L['overscan']
                rect = (W / 2 - pw * cover / 2 + L['offset'][0] * W, H / 2 - ph * cover / 2 + L['offset'][1] * H)
                rect = (rect[0], rect[1], rect[0] + pw * cover, rect[1] + ph * cover)
                deps = [L['depth']] + ([L['depth'] + L['parallax']['near']] if L.get('parallax') else [])
                bad = None
                for k in range(len(cam['zoom'])):
                    if moving[k] or bad is not None:
                        continue
                    for dep in deps:
                        Mc = G.camera_matrix(cam, k, dep, W, H)
                        inv = np.linalg.inv(Mc)
                        pts = G.apply(inv, G.rect_corners(0, 0, W, H))
                        if pts[:, 0].min() < rect[0] - 0.5 or pts[:, 1].min() < rect[1] - 0.5 or pts[:, 0].max() > rect[2] + 0.5 or pts[:, 1].max() > rect[3] + 0.5:
                            bad = la + k
                            break
                if bad is not None:
                    self.errors.append(f'C08 {s["id"]}: camera shows the edge of plate {L["asset"]} at frame {bad} (raise overscan or calm the move)')

    def _check_text_over_subjects(self, tl):
        """C11: on-screen text never sits on a subject (lolly rule 37: never over faces); checked every 3rd frame."""
        W, H = self.W, self.H
        for s in tl['shots']:
            cam, la = s['camera'], s['live'][0]
            for t in s['text']:
                if not t['words']:
                    continue
                bx0, by0, bx1, by1 = t['box']
                hit = None
                for f in range(t['at'], t['until'], 3):
                    k = f - la
                    for e in s['elements']:
                        a = tl['assets'][e['asset']]
                        tr = e['track']
                        Mx = G.camera_matrix(cam, k, e['depth'], W, H, (cam['whipx'][k], cam['whipy'][k])) @ \
                            G.element_matrix(tr['x'][k], tr['y'][k], tr['scale'][k], tr['rot'][k], e['flip'], *a['size'])
                        pts = G.apply(Mx, G.rect_corners(*a['opaque_bbox']))
                        ex0, ey0, ex1, ey1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
                        if ex0 < bx1 and ex1 > bx0 and ey0 < by1 and ey1 > by0:
                            hit = (f, e['id'])
                            break
                    if hit:
                        break
                if hit:
                    self.errors.append(f'C11 {s["id"]}: {t["text"]!r} overlaps {hit[1]} at frame {hit[0]}: text must sit on a calm empty part of the picture, never on a subject')

    def _check_contrast(self, tl):
        from . import colour as C
        from .render import Renderer
        R = Renderer(tl, self.root)
        for s in tl['shots']:
            for t in s['text']:
                if not t['words']:
                    continue
                f = min(t['at'] + E.to_frame(t['enter_s'], self.fps), t['until'] - 1)
                img = R.world_linear(f)                       # graded picture without type
                x0, y0, x1, y1 = (int(max(0, v)) for v in t['box'])
                x1, y1 = min(x1, self.W), min(y1, self.H)
                patch = img[y0:y1, x0:x1].reshape(-1, 3)
                if patch.size == 0:
                    continue
                lum = patch @ np.array([0.2126, 0.7152, 0.0722], np.float32)
                bg = float(np.percentile(lum, 90))
                need = self.tv('rule.contrast_min_label') if t['role'] == 'label' else self.tv('rule.contrast_min_large')
                for w in t['words']:
                    c = C.contrast_ratio(C.rel_lum(w['color']), bg)
                    if c < need:
                        self.errors.append(f'C09 {s["id"]}: {w["text"]!r} ({w["color"]}) on the picture under it has contrast {c:.2f} < {need} at frame {f}: move the text to a calmer, darker part of the plate (no shadows)')
                        break


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('--words', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ffmpeg-version', default='')
    a = ap.parse_args(argv)
    wj = json.load(open(a.words))
    try:
        tl = Compiler(a.plan, wj['words'], wj.get('duration_s'), ffmpeg_version=a.ffmpeg_version).compile()
    except CompileError as e:
        print(str(e))
        if os.environ.get('GITHUB_ACTIONS'):
            for ln in str(e).splitlines():
                if ln.strip():
                    print(f'::error title=compile rejected::{ln.strip()}')
        sys.exit(1)
    json.dump(tl, open(a.out, 'w'), separators=(',', ':'), default=_np)
    print(f"timeline {tl['hash'][:16]}: {tl['frames']} frames, {len(tl['shots'])} shots, warnings {len(tl['meta']['warnings'])}")


if __name__ == '__main__':
    main()
