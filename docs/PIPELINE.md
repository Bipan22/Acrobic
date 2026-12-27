# v5 pipeline

Workflow: `.github/workflows/v5-render.yml` ("v5 Render") on branch `v5`. Start it by committing one
render request `render-requests/<name>.json` (`plan`, `mode` video|stills, `min_runners`, `max_runners` (cap 19),
`target_s`, `stills`). GitHub only dispatches workflows that exist on the default branch, and `main` stays
untouched until v5 is proven, so the committed request is the trigger (it is also an audit trail).
`workflow_dispatch` with the same inputs is kept for after the merge.
Unit tests and plan validation: `.github/workflows/v5-ci.yml` on every push to `v5`.

## Jobs

| # | Job | What it does | Fails when |
|---|---|---|---|
| 1 | validate | `acro5.validate`: schema (unknown fields are errors), approval lock, connections checklist, text rules, colour rule, fonts/tokens, assets (sha256, licence, un-keyed green), references, timeline anchors, TEST limits | any problem; the message names the rule |
| 2 | prepare | exact Python 3.12 from `setup-python`; `.venv` built from `uv.lock` (`uv sync --frozen`) and cached by `hash(uv.lock, pyproject)`; pinned static ffmpeg 8.1 downloaded with timeout/retries, sha256-checked, cached by its sha | download/sha mismatch; every hit/miss is printed as a notice/warning annotation |
| 3 | compile | restores venv+ffmpeg with `fail-on-cache-miss`; edge-tts voice line by line; word times from the synthesiser, cross-checked by faster-whisper `small.en` (coverage >= 85 %, median offset <= 0.12 s); compiles `timeline.json` ONCE; benchmarks 3 real frames and chooses the runner count; mixes and masters the sound | voice/timing check, any compile check (C01-C11), missing sound library when the plan needs sound, loudness gate |
| 4 | render (matrix) | each runner downloads the frozen timeline (no scene rebuild), renders its contiguous GOP-aligned range with 4 forked processes, each process encodes one MP4 segment; verifies each segment's packet count | wrong packet count, ffmpeg error. `fail-fast: false` |
| 5 | assemble | joins segments in frame order by stream copy, muxes the mastered AAC; refuses gaps, overlaps, or segments from a different timeline hash | coverage or hash mismatch |
| 6 | qa | measures the final file (see below), writes `qa_report.json`, `text_report.md`, `contact_sheet.png`, `timings.json` and a step summary | any gate |

Artifacts: `compiled` (timeline, matrix, audio, words), `seg-N` (segments), `<label>-final` (the mp4;
label is `TEST-<id>` for test plans), `<label>-qa` (reports + contact sheet), timing files.

## Engine (src/acro5)

| Area | Module | How |
|---|---|---|
| Compositor | `render.py` | float32 **linear light**, premultiplied "over"; plates/gradients warped with one affine per layer; parts warped into their bbox only; INTER_AREA mip pre-shrink below 0.75x; grade (exposure, contrast in log, saturation, vignette); **type after the grade**; grain from `rng([seed, frame])`, fine and luma-weighted; dither before 8 bit |
| Colour | `colour.py`, `encode.py` | `scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams=...` + all four tags; QA decodes with `in_color_matrix=bt709` (never OpenCV) |
| Type | `fonts.py`, `compile.py` | font files pinned by sha256, static instance per weight (fontTools instancer), HarfBuzz shaping (GPOS kerning, ligatures; `.notdef` fails), FreeType raster from the same instance, no hinting, subpixel origin, glyphs united with "over" (no seams), lines laid out once at compile, shrink-to-min then fail |
| Camera | `motion.camera_tracks`, `geom.camera_matrix` | keys on word anchors; zoom interpolated in **log space**; bezier curves or a **spring** key (overshoot + settle); depth parallax (`zoom**depth`, `pan*depth`); roll, drift, decaying shake; whip and shake move every depth equally (rotation) |
| Motion | `easing.py`, `motion.element_tracks` | anticipation (lean back 0-30 % of the travel) then a damped spring (zeta 0.4-0.7 directed overshoot, >= 1 none); moves on named cubic-beziers; scale in log space; bob |
| Follow-through | `motion.pendulum` | child part = damped pendulum about its pivot, driven by the parent's acceleration, integrated once at compile (8 sub-steps/frame), soft-capped (default 8 deg, max 15) |
| Rigs | `render._draw_ropes` | every `drawn_per_frame` connection is drawn EVERY FRAME from the parent's anchor to the child's anchor (after the parent, before the child), with gravity sag only perpendicular to the rope: split parts can never detach |
| Transitions | `motion.whip_profile`, `compile._bake_shot` | whip: cubic-in velocity to the peak at the cut, cubic-out after, directional box blur = velocity x shutter on the whole world (cut hidden at peak blur); flash: exposure rises to the cut, decays after; dissolve: linear-light mix on the `move` curve |
| Motion blur | `render._draw_element` | elements faster than 4 px/frame are sampled across a 180-degree shutter (up to 16 samples) |
| Word timing | `voice.py` | edge-tts `en-US-AndrewNeural` WordBoundary events mapped onto the written words (every word must get a time; no interpolation fallback) + faster-whisper check with number normalisation (`numwords.py`) |
| Sound | `sound.py` | no music; SFX per plan cue (each names its on-screen element + action), never the same recording twice, low/soft recordings preferred, ~16 dB under the voice, ducked -7 dB under speech; ambience bed under the voice; length = frames/fps exactly; loudnorm to -14 LUFS, limiter, AAC 256k, **true peak measured on the AAC** and corrected (max 4 passes) |
| Encoder | `encode.py` | H.264 High, CRF 18, GOP 30 closed, `-bf 2`, no scene-cut keys, timescale fps*512, `-use_editlist 0 -movflags +negative_cts_offsets`, `+faststart` on the final; MP4 only |
| QA | `qa.py` | packets == frames, regular PTS, increasing DTS, first PTS 0, no `elst`, faststart, all four BT.709/tv tags; mean CIEDE2000 between rendered and decoded frames < 1.5; no chroma-green frames; -14 +/- 1 LUFS, TP <= -1 dBTP, audio length within a frame; text report per string; contact sheet |

## Runner count and timing

`work matrix` renders 3 real frames on the compile runner, multiplies by the frame count and picks
`R = clamp(ceil(core_seconds / (4 x target_s)), min_runners, max_runners)`. Each runner is one job; jobs in
flight stay <= 19 so the 20-job account limit is never queued against (audit P1). Every job writes
`setup_s` (job start -> environment ready) and `render_s`; QA collects them into `timings.json` and the step
summary.

## Caches

| Cache | Key | Built by | On a miss |
|---|---|---|---|
| venv | `venv-ubuntu-24.04-py<exact>-hash(uv.lock, pyproject)` | prepare | prepare: warning + rebuild; every later job: **fails** |
| ffmpeg | `ffmpeg-<sha256 of the pinned tarball>` | prepare / CI | same |
| whisper model | `whisper-small.en-faster-whisper-1.2.1` | compile | warning + download once |
| sound library | `sfxlib-v1-*` (from `main`, Sonniss licence: cache only) | Sound library workflow | **fails** if the plan has sound |

There is no rendered-block cache in v5: masters render once from a frozen timeline, so stale-pixel reuse
(audit R1/K1) cannot happen.
