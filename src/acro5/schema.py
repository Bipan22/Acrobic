"""Plan schema `acrobic.plan/5` (pydantic v2, extra='forbid', frozen).

One plan = one video. Hark writes it fresh for every video from that video's script and voice-over:
nothing in it is a template. It says WHAT happens and WHEN (word anchors), WHICH new images are used, and
HOW the world moves; the theme says how type looks; the format says the canvas.

A typo'd key is an error (extra='forbid'), never silently ignored.
"""
from __future__ import annotations

import re
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ANCHOR = re.compile(r'^(?:(?P<f>\d+)f|(?P<s>\d+(?:\.\d+)?)s|w:(?P<wi>\d+)(?:\.(?P<edge>start|end))?|prev\.end|end)'
                    r'(?:(?P<sign>[+-])(?P<off>\d+)f)?$')
WORD_ANCHOR = re.compile(r'^w:(?P<wi>\d+)(?:\+(?P<off>\d+)f)?$')     # text may only use these (never early)
WORD_RE = re.compile(r"[A-Za-z0-9']+(?:[.,][0-9]+)*")
HEXC = re.compile(r'^#[0-9A-Fa-f]{6}$')
SHA = re.compile(r'^[0-9a-f]{64}$')
Frac = Annotated[float, Field(ge=-2.0, le=3.0)]
XY = tuple[Frac, Frac]


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


def _anchor(v: str) -> str:
    if not ANCHOR.match(v):
        raise ValueError(f'bad time anchor {v!r}: use 12f, 1.5s, w:3, w:3.end, prev.end, end, optionally +2f/-3f')
    return v


def _hex(v: str) -> str:
    if not HEXC.match(v):
        raise ValueError(f'colour must be #RRGGBB, got {v!r}')
    return v.upper()


def tokens_of(text: str) -> list[str]:
    """Spoken-word tokens used for matching on-screen text to narration (case-insensitive)."""
    return [t.lower().strip("'") for t in WORD_RE.findall(text.replace('\u2019', "'"))]


# ---------------------------------------------------------------- approval (the hard lock)
class Approval(Strict):
    approved_by: Literal['lolly']
    approved_at: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}')
    still: str                       # repo path of the still lolly said yes to
    still_sha256: str = Field(pattern=SHA.pattern)
    plan_sha256: str = Field(pattern=SHA.pattern)   # canonical hash of this plan without the approval block
    critic: Literal['SHIP']          # human-viewer-critic verdict on the same still and plan
    critic_report: str               # repo path of the critic's written report
    her_words: str = Field(min_length=2)            # what she said, quoted


# ---------------------------------------------------------------- voice
class Voice(Strict):
    engine: Literal['edge-tts'] = 'edge-tts'
    voice: str = 'en-US-AndrewNeural'
    rate: str = Field('+4%', pattern=r'^[+-]\d{1,2}%$')
    lines: list[str] = Field(min_length=1)
    lead_s: float = Field(0.0, ge=0, le=2)
    gap_s: Union[float, list[float]] = 0.35
    tail_s: float = Field(0.6, ge=0.2, le=3)

    @field_validator('lines')
    @classmethod
    def _lines(cls, v):
        for ln in v:
            if not ln.strip():
                raise ValueError('empty voice line')
            if any(c in ln for c in '\u2018\u2019\u201c\u201d'):
                raise ValueError(f'voice line {ln!r}: use straight quotes/apostrophes')
        return v

    def words(self) -> list[str]:
        """The narration as written words (whitespace split), the index space of w:N anchors."""
        return [w for ln in self.lines for w in ln.split()]


class ThemeRef(Strict):
    base: str = 'themes/base.tokens.json'
    overrides: dict = Field(default_factory=dict)


# ---------------------------------------------------------------- assets (fresh per video)
class KeySpec(Strict):
    mode: Literal['flat']            # generated on a flat plain background, keyed in prep
    bg: str = 'auto'                 # '#RRGGBB' or 'auto' (border median)
    choke_px: int = Field(1, ge=0, le=4)
    feather_px: float = Field(1.0, ge=0, le=3)


class Part(Strict):
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9_-]*$')
    rect: tuple[float, float, float, float]      # fractions of the asset image: x0, y0, x1, y1
    parent: Optional[str] = None
    pivot: Optional[tuple[float, float]] = None  # fractions of the asset image; where the child hangs/rotates

    @model_validator(mode='after')
    def _r(self):
        x0, y0, x1, y1 = self.rect
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f'part {self.id}: rect must be inside 0..1 with x0<x1, y0<y1')
        if self.parent and self.pivot is None:
            raise ValueError(f'part {self.id}: a child part needs a pivot (where it hangs from its parent)')
        return self


class ProcDraw(Strict):
    """Vector drawing for data/UI graphics and TEST cards only (photoreal props must be images)."""
    kind: Literal['rect', 'bars']
    w: int = Field(gt=0, le=4000)
    h: int = Field(gt=0, le=4000)
    color: str = '#808080'
    colors: list[str] = Field(default_factory=list)
    _c = field_validator('color')(classmethod(lambda cls, v: _hex(v)))


class Asset(Strict):
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9_-]*$')
    kind: Literal['plate', 'cutout', 'procedural']
    file: Optional[str] = None
    sha256: Optional[str] = None
    draw: Optional[ProcDraw] = None
    source: Literal['hark-generate_image', 'public-domain', 'own', 'procedural']
    licence: str = Field(min_length=3)
    prompt: Optional[str] = None
    key: Optional[KeySpec] = None
    light: Optional[str] = None      # planned key light, e.g. 'upper-left warm'; every image of a shot shares it
    facing: Optional[Literal['left', 'right', 'front', 'back', 'three-quarter-left', 'three-quarter-right', 'none']] = None
    body: bool = False               # a person or creature: never cropped (whole body in frame every frame)
    parts: list[Part] = Field(default_factory=list)

    @model_validator(mode='after')
    def _k(self):
        if self.kind == 'procedural':
            if self.draw is None or self.file:
                raise ValueError(f'asset {self.id}: procedural assets have draw and no file')
        else:
            if not self.file or not self.sha256:
                raise ValueError(f'asset {self.id}: image assets need file and sha256')
            if not SHA.match(self.sha256):
                raise ValueError(f'asset {self.id}: sha256 must be 64 lowercase hex')
            if not self.light:
                raise ValueError(f'asset {self.id}: say the planned light (direction, colour) so cut-outs match plates')
            if self.source == 'hark-generate_image' and not self.prompt:
                raise ValueError(f'asset {self.id}: generated images must keep their prompt')
        ids = [p.id for p in self.parts]
        if len(set(ids)) != len(ids):
            raise ValueError(f'asset {self.id}: duplicate part ids')
        for p in self.parts:
            if p.parent and p.parent not in ids:
                raise ValueError(f'asset {self.id}: part {p.id} has unknown parent {p.parent}')
        return self


# ---------------------------------------------------------------- physical connections checklist
class Attach(Strict):
    part: str
    at: tuple[float, float]          # fractions of the asset image


class RopeStyle(Strict):
    width_px: float = Field(3.0, gt=0.5, le=20)
    color: str = '#3A2E24'           # a real object's colour (ropes are physical, not graphics)
    slack: float = Field(0.04, ge=0.0, le=0.3)   # extra length vs rest distance, as a fraction
    _c = field_validator('color')(classmethod(lambda cls, v: _hex(v)))


class Connection(Strict):
    id: str
    kind: Literal['rope', 'chain', 'strap', 'cable', 'joint', 'cloth', 'hair']
    asset: str
    a: Attach                        # on the parent part
    b: Attach                        # on the child part
    method: Literal['drawn_per_frame', 'pivot_joint', 'same_part', 'not_split']
    how: str = Field(min_length=12)  # plain words: how it stays attached when the parts move
    style: Optional[RopeStyle] = None


class Connections(Strict):
    checked_by: str = Field(min_length=2)
    items: list[Connection] = Field(default_factory=list)
    none_reason: Optional[str] = None


# ---------------------------------------------------------------- world layers
class GradientLayer(Strict):
    kind: Literal['gradient']
    depth: float = Field(0.1, ge=0, le=2)
    stops: list[tuple[float, str]] = Field(min_length=2)


class PlateLayer(Strict):
    kind: Literal['plate']
    asset: str
    depth: float = Field(0.3, ge=0, le=2)
    overscan: float = Field(1.15, ge=1.0, le=2.0)   # plates are bigger than the frame so moves never show an edge
    offset: XY = (0.0, 0.0)


class HazeLayer(Strict):
    kind: Literal['haze']
    depth: float = Field(0.5, ge=0, le=2)
    y: float
    height: float = Field(gt=0, le=1.5)
    color: str
    opacity: float = Field(gt=0, le=1)
    _c = field_validator('color')(classmethod(lambda cls, v: _hex(v)))


class ParticleLayer(Strict):
    kind: Literal['particles']
    count: int = Field(ge=0, le=800)
    color: str
    size_px: tuple[float, float] = (1.5, 4.0)
    opacity: tuple[float, float] = (0.15, 0.5)
    depth: tuple[float, float] = (0.4, 1.6)
    drift_px_s: tuple[float, float] = (0.0, -12.0)
    _c = field_validator('color')(classmethod(lambda cls, v: _hex(v)))


class TestCardLayer(Strict):
    kind: Literal['testcard']
    depth: float = Field(0.2, ge=0, le=2)


Layer = Annotated[Union[GradientLayer, PlateLayer, HazeLayer, ParticleLayer, TestCardLayer], Field(discriminator='kind')]


# ---------------------------------------------------------------- element motion
class Enter(Strict):
    kind: Literal['enter']
    at: str
    frm: XY = Field(alias='from')
    anticipation: float = Field(0.12, ge=0, le=0.3)   # fraction of the travel it leans back first
    ant_s: float = Field(0.18, ge=0.05, le=0.6)
    zeta: float = Field(0.7, ge=0.4, le=2.0)          # 0.4-0.7 = directed overshoot; >=1 none
    freq_hz: float = Field(0.8, gt=0.1, le=6)
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))
    model_config = ConfigDict(extra='forbid', frozen=True, populate_by_name=True)


class Move(Strict):
    kind: Literal['move', 'exit']
    at: str
    to: XY
    dur_s: float = Field(gt=0, le=10)
    curve: Literal['enter', 'exit', 'move', 'settle', 'in', 'linear'] = 'move'
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Scale(Strict):
    kind: Literal['scale']
    at: str
    to: float = Field(gt=0.05, le=10)
    dur_s: float = Field(gt=0, le=10)
    curve: Literal['enter', 'exit', 'move', 'settle', 'in', 'linear'] = 'move'
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Rotate(Strict):
    kind: Literal['rotate']
    at: str
    to_deg: float = Field(ge=-720, le=720)
    dur_s: float = Field(gt=0, le=10)
    curve: Literal['enter', 'exit', 'move', 'settle', 'in', 'linear'] = 'move'
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Bob(Strict):
    kind: Literal['bob']
    amp: XY = (0.0, 0.004)
    hz: float = Field(0.3, gt=0, le=5)


Motion = Annotated[Union[Enter, Move, Scale, Rotate, Bob], Field(discriminator='kind')]


class Follow(Strict):
    """Follow-through: a child part swings as a damped pendulum driven by its parent's acceleration."""
    part: str
    kind: Literal['pendulum'] = 'pendulum'
    freq_hz: float = Field(1.0, gt=0.1, le=4)      # lower than the primary motion reads as 'loose, hanging'
    zeta: float = Field(0.25, ge=0.05, le=1.5)
    max_deg: float = Field(8.0, gt=0, le=15)       # proto's 34 deg read as fake; real baskets swing a few degrees
    gain: float = Field(1.0, gt=0, le=3)


class Element(Strict):
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9_-]*$')
    asset: str
    at: XY                                # centre, fractions of the frame
    height: float = Field(gt=0.005, le=3.0)   # fraction of frame height
    depth: float = Field(1.0, ge=0, le=2.5)
    rot_deg: float = 0.0
    flip: bool = False
    z: int = 0
    motion: list[Motion] = Field(default_factory=list)
    follow: list[Follow] = Field(default_factory=list)


# ---------------------------------------------------------------- camera, light, transitions
class Spring(Strict):
    zeta: float = Field(0.8, ge=0.4, le=2)
    freq_hz: float = Field(1.2, gt=0.1, le=6)


class CameraKey(Strict):
    at: str
    zoom: float = Field(1.0, gt=0.2, le=8)
    pan: XY = (0.0, 0.0)                  # fractions of the frame (world shift at depth 1)
    roll_deg: float = Field(0.0, ge=-30, le=30)
    curve: Literal['enter', 'exit', 'move', 'settle', 'in', 'linear'] = 'enter'
    spring: Optional[Spring] = None       # overshoot + settle into this key instead of a bezier
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Shake(Strict):
    at: str
    amp_px: float = Field(18, gt=0, le=60)
    hz: float = Field(11, gt=1, le=30)
    decay_s: float = Field(0.4, gt=0.05, le=2)
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Drift(Strict):
    amp_px: float = Field(5.0, ge=0, le=20)
    hz: float = Field(0.35, ge=0, le=2)


class Camera(Strict):
    keys: list[CameraKey] = Field(min_length=1)
    drift: Drift = Drift()
    shake: list[Shake] = Field(default_factory=list)


class Flash(Strict):
    kind: Literal['flash']
    at: str
    rise_s: float = Field(0.2, ge=0.03, le=1)
    decay_s: float = Field(0.4, ge=0.05, le=2)
    strength: float = Field(0.9, gt=0, le=3)     # linear-light exposure added at the peak
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Pool(Strict):
    kind: Literal['pool']
    center: XY = (0.5, 0.42)
    radius: tuple[float, float] = (0.7, 0.55)
    strength: float = Field(0.35, ge=0, le=0.9)  # how much the edges fall off


LightEvent = Annotated[Union[Flash, Pool], Field(discriminator='kind')]


class Transition(Strict):
    kind: Literal['cut', 'whip', 'flash', 'dissolve']
    frames: int = Field(0, ge=0, le=40)
    dir: Literal['left', 'right', 'up', 'down'] = 'left'
    peak_px: float = Field(260.0, ge=60, le=900)     # whip peak speed px/frame (>=150 hides the cut)
    shutter: float = Field(0.75, gt=0, le=1.0)        # fraction of a frame the motion blur integrates
    cause: str = ''                                   # the object / word that motivates it

    @model_validator(mode='after')
    def _f(self):
        if self.kind == 'cut' and self.frames:
            raise ValueError('a cut has 0 frames')
        if self.kind != 'cut' and self.frames < 2:
            raise ValueError(f'{self.kind} needs >= 2 frames')
        if self.kind != 'cut' and len(self.cause.strip()) < 3:
            raise ValueError(f'{self.kind}: say what on screen causes this transition (cause)')
        return self


# ---------------------------------------------------------------- text, sfx
class Pointer(Strict):
    element: str
    at: tuple[float, float]               # fractions of that element's asset image
    # deliberately no end marker field: pointers are a thin line + label only, never a circle/ring/tick


class TextItem(Strict):
    role: Literal['headline', 'label', 'number']
    text: str = Field(min_length=1, max_length=60)
    at: str
    until: Optional[str] = None
    keyword: Optional[str] = None
    zone: tuple[float, float, float, float]       # fractions of the frame; text is laid out inside it
    entrance: Literal['blur_rise', 'pop', 'letters'] = 'blur_rise'
    pointer: Optional[Pointer] = None

    @field_validator('at')
    @classmethod
    def _at(cls, v):
        if not WORD_ANCHOR.match(v):
            raise ValueError(f'text anchor {v!r}: on-screen text must anchor to its spoken word (w:N or w:N+Kf), never seconds or frames')
        return v

    _u = field_validator('until')(classmethod(lambda cls, v: v if v is None else _anchor(v)))

    @field_validator('text')
    @classmethod
    def _house_rules(cls, v):
        if v.rstrip().endswith('.'):
            raise ValueError(f'{v!r}: no full stop at the end of on-screen text')
        if any(c in v for c in '\u2018\u2019\u201c\u201d\u02bc'):
            raise ValueError(f'{v!r}: straight apostrophe/quotes only, never curly')
        if '\u00b7' in v or '\u2022' in v:
            raise ValueError(f'{v!r}: use a colon ("DEPTH: 2,000 M"), never a middle dot')
        if v != v.strip() or '  ' in v:
            raise ValueError(f'{v!r}: stray spaces')
        return v

    @model_validator(mode='after')
    def _kw(self):
        if self.keyword is not None:
            if self.role != 'headline':
                raise ValueError('only headlines carry a key word')
            if self.keyword not in self.text.split():
                raise ValueError(f'key word {self.keyword!r} is not a word of {self.text!r}')
            if self.keyword != self.keyword.upper():
                raise ValueError(f'key word {self.keyword!r} must be written ALL CAPS in the text')
        x0, y0, x1, y1 = self.zone
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f'{self.text!r}: zone must be inside the frame (0..1)')
        return self


class Sfx(Strict):
    at: str
    action: str = Field(min_length=3)    # the on-screen action this sound belongs to
    element: str                         # the element doing it
    cat: str
    strength: float = Field(0.6, ge=0, le=1)
    _a = field_validator('at')(classmethod(lambda cls, v: _anchor(v)))


class Shot(Strict):
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9-]*$')
    purpose: str = Field(min_length=8)   # what the viewer sees, in plain words
    start: str
    end: str
    layers: list[Layer] = Field(min_length=1)
    elements: list[Element] = Field(default_factory=list)
    camera: Camera
    light: list[LightEvent] = Field(default_factory=list)
    text: list[TextItem] = Field(default_factory=list, max_length=2)
    transition_in: Transition = Transition(kind='cut')
    sfx: list[Sfx] = Field(default_factory=list)
    _se = field_validator('start', 'end')(classmethod(lambda cls, v: _anchor(v)))


class Ambience(Strict):
    cat: str = 'room_amb'
    under_voice_db: float = Field(24, ge=12, le=40)


class Plan(Strict):
    schema_: Literal['acrobic.plan/5'] = Field(alias='schema')
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9-]*$')
    kind: Literal['video', 'test']
    format: Literal['shorts', 'landscape'] = 'shorts'
    seed: int = Field(ge=0, lt=2 ** 32)
    approval: Optional[Approval] = None
    voice: Voice
    theme: ThemeRef = ThemeRef()
    assets: list[Asset] = Field(default_factory=list)
    connections: Connections
    ambience: Optional[Ambience] = None
    grain: float = Field(0.012, ge=0, le=0.05)
    shots: list[Shot] = Field(min_length=1)
    model_config = ConfigDict(extra='forbid', frozen=True, populate_by_name=True)


class Profile(Strict):
    id: str
    width: int = Field(gt=0, multiple_of=2)
    height: int = Field(gt=0, multiple_of=2)
    fps: Literal[24, 25, 30, 60] = 30
    safe: tuple[float, float, float, float]   # fractions: title-safe box for text
    gop: int = 30


PROFILES = {
    # safe box: Blueprint's x 60-660 / y 120-1080 of 720x1280 (captions out of the bottom 15 % Shorts UI)
    'shorts': Profile(id='shorts', width=1080, height=1920, fps=30, safe=(0.083, 0.094, 0.917, 0.844), gop=30),
    'landscape': Profile(id='landscape', width=1920, height=1080, fps=30, safe=(0.05, 0.05, 0.95, 0.95), gop=30),
}
