# Plan schema `acrobic.plan/5`

Source of truth: `src/acro5/schema.py` (pydantic v2, `extra='forbid'`). JSON Schema export:
`docs/plan.schema.json`. Example: `videos/test-smoke/plan.json`.

One plan = one video, written fresh by Hark from that video's script and voice-over.

## Top level

| Field | Meaning |
|---|---|
| `schema` | `"acrobic.plan/5"` |
| `id` | slug; TEST plans must start with `test-` |
| `kind` | `video` (content; needs approval) or `test` (shapes/test cards only, says TEST) |
| `format` | `shorts` (1080x1920, 30 fps, title-safe x 8.3-91.7 %, y 9.4-84.4 %) or `landscape` |
| `seed` | every random choice (particles, drift phase) comes from it |
| `approval` | the hard lock (below) |
| `voice` | `edge-tts`, `en-US-AndrewNeural`, rate (default `+4%`), `lines` (her script word for word), `lead_s`, `gap_s`, `tail_s` |
| `theme` | `base` token file + `overrides` (DTCG tokens; e.g. a key-word colour, a headline font) |
| `assets` | this video's own images (`plate`, `cutout`, `procedural`) with sha256, licence, prompt, planned light, facing, `body`, `parts` |
| `connections` | the physical-connections checklist (below) |
| `ambience` | optional world bed from the sound library, dB under the voice |
| `grain` | 0-0.05 (fine grain, new every frame) |
| `shots` | the shot list |

## approval (content videos)

```json
"approval": {"approved_by": "lolly", "approved_at": "2026-12-28T10:05",
  "still": "videos/<id>/approval/still.png", "still_sha256": "<sha256 of that file>",
  "plan_sha256": "<python -m acro5.cli plan-hash videos/<id>/plan.json>",
  "critic": "SHIP", "critic_report": "videos/<id>/approval/critic.md", "her_words": "yes, go"}
```
`plan_sha256` is the sha256 of the canonical plan **without** the approval block. Change anything after her
yes and validation fails (V02) until she approves again.

## connections (always required)

Every rope, chain, strap, cable, joint, cloth and hair, and how it stays attached when parts move:
```json
{"id": "rope-left", "kind": "rope", "asset": "balloon",
 "a": {"part": "envelope", "at": [0.31, 0.71]}, "b": {"part": "basket", "at": [0.36, 0.82]},
 "method": "drawn_per_frame", "how": "drawn every frame from the envelope's skirt ring to the basket rim...",
 "style": {"width_px": 3, "color": "#3A2E24", "slack": 0.03}}
```
Rules: ropes/chains/straps/cables between parts = `drawn_per_frame`; joints = `pivot_joint` (pivot inside
both parts); cloth and hair are never split (`same_part` / `not_split`); every child part needs a rope or
joint to its parent; an empty list needs `none_reason`. Anchor points must lie on their parts.

## assets

`parts` cut one image into pieces by rects (fractions of the image); a child part names its `parent` and the
`pivot` it hangs from. Cut-outs generated on a flat plain background declare `key: {"mode": "flat"}`; a
cut-out without transparency or key is refused (the 38.8 s green flash). `light` (e.g. `"upper-left warm"`)
is required for every image so plates and cut-outs share one light.

## shots

| Field | Meaning |
|---|---|
| `id`, `purpose` | what the viewer sees, plain words |
| `start`, `end` | anchors: first shot `0f`, then `prev.end`; last ends `end` |
| `layers` | `gradient`, `plate` (asset, depth, overscan >= 1.0, offset), `haze`, `particles`, `testcard` (TEST only) |
| `elements` | cut-outs placed by centre `at` (frame fractions) and `height`; `depth` (parallax), `z`, `flip`, `motion` (`enter` with anticipation + spring, `move`/`exit` on a curve, `scale`, `rotate`, `bob`), `follow` (pendulum follow-through per child part) |
| `camera` | `keys` (anchor, zoom, pan, roll, curve or spring), `drift`, `shake` |
| `light` | `pool` (light falloff), `flash` (exposure event) |
| `text` | max 2; `role` headline/label/number, `text` (narrator's exact words; `CATEGORY:` prefix allowed), `at` = `w:N` (its first spoken word), `until`, `keyword` (ALL CAPS, headline only), `zone` (frame fractions), `entrance` blur_rise/pop/letters, optional `pointer` (line + label, nothing else) |
| `transition_in` | `cut`, `whip` (frames, dir, peak px/frame, shutter), `flash`, `dissolve`; every non-cut names its on-screen `cause` |
| `sfx` | `at`, `action` (what happens on screen), `element` (who does it), `cat` (library category), `strength` |

Anchors: `12f`, `1.5s`, `w:3`, `w:3.end`, `prev.end`, `end`, each optionally `+2f`/`-3f`. Word index N counts
the whitespace-separated words of `voice.lines` from 0. Text may only use `w:N` or `w:N+Kf` (never early).

## Tokens (themes/base.tokens.json)

Colour roles (`color.text.primary|keyword|label|number|unit`, `color.pointer`, `color.danger`), font
families (files), type roles (`type.headline|keyword|label|number`), sizes in `ss` (% of the short side),
curves, durations, and the house rules as numbers (`rule.text_lead_frames` 0, `rule.text_late_s` 0.25,
`rule.reading_s_per_word` 0.3, `rule.reading_min_hold_s` 1, `rule.text_max_items` 2, contrast 3 / 4.5,
`rule.label_min_px_1080` 52). There are no shadow or glow tokens.
Defaults where lolly has not picked yet: headline Montserrat SemiBold, key word Montserrat ExtraBold ruby
`#FF2D55` (recommended, not confirmed), labels Inter Tight SemiBold caps, numbers Barlow Semi Condensed
SemiBold. A plan overrides them per video.
