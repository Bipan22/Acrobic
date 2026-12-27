# Every error from the repo audit, and where v5 fixes it

Source: `research/repo-audit.md` (40 workflow runs + code read, 26 Dec 2026). "Test" = the unit test that
proves the fix (all in `tests/`, run by `v5 CI`). "Gate" = the job that fails the run.

## Workflow runs

| Audit item | What happened | v5 fix (file / step) | Proof |
|---|---|---|---|
| Render #9 | assemble crashed: frame count parsed from ffmpeg progress text (`frame=` missing on 7.0.2) | `encode.probe_video`: `ffprobe -count_packets` + packet PTS/DTS (structured output); pinned ffmpeg (`tools/ffmpeg.lock`) whose version line goes into the timeline hash | `test_frames.py::test_segments_join_frame_exact`; QA `frame_count_exact` |
| Render #11 | 299/300 frames: 300 single-frame Matroska chunks, millisecond clock drift | MP4 only; `work.gop_ranges` gives contiguous GOP-aligned ranges (never single-frame chunks); `-video_track_timescale fps*512`; every segment's packet count checked in `work.work`; final PTS regularity in QA | `test_gop_ranges_contiguous_and_aligned`, `test_segments_join_frame_exact` |
| Render #17 | block cache silently missed (save path != restore path) | no block cache in v5 (frozen timeline, master renders once); env caches restored with `fail-on-cache-miss: true` (`.github/actions/env`), every hit/miss printed as an annotation in `prepare` | workflow behaviour |
| probe #1 (TTS) | system Python 3.14 on floating `ubuntu-latest` broke a source build | `runs-on: ubuntu-24.04` everywhere; Python 3.12 via pinned `setup-python`; `requires-python = ==3.12.*`; no Kokoro/torch chain (edge-tts + CTranslate2) | `v5 CI` |
| probe #1 (cutout 404) | guessed Wikimedia URL | no downloads of content: images come from Hark with sha256 in the plan (`validate._assets`, V12) | `test_unkeyed_green_cutout` (asset checks) |
| probe #1 (upscale) | torch/torchvision mismatch | no torch anywhere in v5; ESRGAN not used | lockfile |
| probe #2, #3 | unpinned transitive deps (torch.jit, transformers backends) | `uv.lock` with hashes; `uv sync --frozen` (fails if the lock is stale) | `v5 CI` install step |
| probe #4 | PyAV dropped a keyword used by faster-whisper | `av==15.1.0` pinned; `voice.whisper_check` passes numpy audio (decode path never used) | lockfile |
| V3 proof #1 | `ffmpeg: command not found` | `tools/get-ffmpeg.sh` (pinned URL + sha256, timeout, retries), cached by sha | prepare job |
| demo-v2 #7, V3 proof #3 | apt / Chromium install hang | no apt, no browser on any v5 path; every network step has a timeout | workflows |
| gymbans-v2 #1 | detached matte fragment on a rotated puppet arm | split parts are declared rects with connections; ropes drawn per frame; validator V03 refuses split objects without a rope/joint; anchors must lie on their parts | `test_rope_must_be_drawn_per_frame`, `test_rope_end_floating`, `test_hair_cannot_be_split` |

## Rendering (R)

| Item | v5 fix |
|---|---|
| R1 stale block cache | no block cache; timeline hash covers plan, fonts (sha256), code hash, ffmpeg version, library versions (`compile.Compiler.compile` -> `meta`); assemble refuses segments from another timeline hash (`work.assemble`) |
| R2 wrong numbers / banker's rounding | no hand-typed numbers in code (no `scene.py`); every on-screen number must equal the narrator's words (V07, `numwords.match_at`); `easing.to_frame` is half-up | 
| R3 no linear light | `render.py` composites premultiplied float32 linear light; dissolves mix in linear light (`test_linear_mix_is_brighter_than_gamma_mix`) |
| R4 grain loops every 0.4 s, coarse | `render.finish`: grain from `default_rng([seed, frame])`, full resolution, fine (sigma 0.6 px blur), luma-weighted, new every frame |
| R5 23 % spring / 10 % back-out defaults | objects default zeta 0.7 (4.6 %), directed overshoot only when the plan asks (zeta >= 0.4); text curve `enter` cannot overshoot; zoom in log space (`test_named_overshoots`, `test_text_curve_never_overshoots`, `test_log_zoom_constant_relative_speed`) |
| R6 bilinear minification shimmer | `render._mipped`: INTER_AREA pre-shrink whenever drawn below 0.75x; plates pre-resized with INTER_AREA |
| R7 hot-path waste | masks/textures/pool masks cached per runner (pure data); parts warped into their bbox only; timeline loaded once per runner, processes forked after |
| R8 no dither | `render.finish` adds +/-0.5 LSB dither before quantising |

## Colour (C)

| Item | v5 fix |
|---|---|
| C1 BT.601 matrix with 709 tags | `colour.ENCODE_VF` explicit `out_color_matrix=bt709:out_range=tv` + `setparams` (all four tags) used by every encode (`encode.video_args`); QA decodes as YouTube and requires mean dE2000 < 1.5; CI round-trip test with the pinned ffmpeg (`test_encode_decode_bt709_roundtrip`) |
| C2 OpenCV decodes footage as BT.601 | v5 never decodes video with OpenCV; all decodes use `colour.DECODE_VF` (explicit `in_color_matrix=bt709`) |
| C3 HDR clip decoded as SDR | no footage lane in v5 (images only). Not built yet: if footage is added, tone-map at prep (`zscale ... tonemap=hable`) |
| C4 mixed colour pipelines | one working space: `prep.to_premul_linear` at ingest, `colour.linear_to_srgb` at the end, one ffmpeg matrix |

## Fonts (F)

| Item | v5 fix |
|---|---|
| F1 glyph clipping | `fonts.Instance.raster` places each FreeType bitmap at its real bearing in a canvas sized from the bitmaps |
| F2 bright seams at overlaps | glyph coverage united with "over" (`a + b - ab`) |
| F3 no shaping | HarfBuzz (`uharfbuzz`) with GPOS kerning and ligatures |
| F4 silent variable-axis failure | `fonts.Registry.instance` raises on a weight outside the axis; static instance per weight (`test_18_weight_outside_font_range`) |
| F5 three font registries | one registry; theme tokens name font files; the timeline records the fonts actually opened with their sha256 |
| F6 variety rule exhausts fonts | name-based variety ledger removed; fonts chosen per video in the plan's theme overrides (a measured newness gate is not built yet, see report) |
| F7 stepped blur | fractional-sigma `GaussianBlur` for text blur-in |

## Timing and sync (T)

| Item | v5 fix |
|---|---|
| T1 numbers break alignment | edge-tts gives exact word boundaries for the known script; faster-whisper checks them with number normalisation both ways (`numwords`, `voice.whisper_check`); `test_number_spellings_match_narration` |
| T2 silent fallbacks | no default times: an unmatched word fails `voice.map_boundaries`; a missing anchor fails compile; text must use a word anchor (V08/V19) |
| T3 repeated-word anchors | anchors are word indices `w:N`; validator says where the words are really spoken (V08) |
| T4 audio length by float duration | `sound.mix` writes exactly `frames * 48000 / fps` samples; QA checks audio length within one frame |
| T5 footage clamp | no footage lane (see C3) |
| T6 loudness fallback, QA print-only | `sound.master` measures the final AAC (loudnorm JSON: I, TP, LRA) and corrects up to 4 passes; QA fails on I outside -14 +/- 1 or TP > -1 dBTP |

## Caching (K)

| Item | v5 fix |
|---|---|
| K1 stale reuse | see R1 |
| K2 silent miss | `fail-on-cache-miss` + annotations (see Render #17) |
| K3 dead switches | no switchboard: everything is a validated plan field (`extra='forbid'`) |
| K4 digest misses encoder | timeline `meta.ffmpeg` + library versions + code hash in the timeline hash |
| K5 SFX library only in an expiring cache | restored read-only from `main`'s `sfxlib-v1-*` cache (each v5 render touches it); plans with sound fail loudly if it is gone; the weekly keepalive stays on `main` |
| K6 per-slug caches | no rendered-block caches in v5 |

## Parallelism and CI (P)

| Item | v5 fix |
|---|---|
| P1 20 runners past the useful point | `work matrix` measures real frames and computes R (default max 8, cap 19, `max-parallel: 19`); sound runs inside compile (no 21st job) |
| P2 load_job x4 per runner | the scene is never rebuilt on runners: frozen timeline loaded once, workers forked after |
| P3 plan draws content 3x to cost it | cost = 3 benchmark frames on the compile runner |
| P4 collinear cost model | replaced by the measured benchmark |
| P5 hygiene | `fail-fast: false`; `ubuntu-24.04`; actions pinned by commit SHA (checkout v7.0.1, cache v6.1.0, upload v7.0.2, download v8.0.2, setup-python v7.1.0, setup-uv v10.4.2); `permissions: contents: read`; no bot commits; concurrency group per plan |

## Assets and sound (A, S)

| Item | v5 fix |
|---|---|
| A1 cut-out halos | `prep.key_flat`: choke + feather + edge despill before premultiplying |
| A2 asset name collisions | assets are addressed by plan id + sha256, never by file stem |
| A3 un-keyed green screen | V12: cut-out without transparency/key, or > 20 % chroma green, is refused; QA scans the final for green frames |
| A4 peaks over -1 dBTP | see T6 (true peak measured on the final AAC and gated) |
| S1 tiny SFX categories | picker fails loudly when a category runs out ("never the same sound twice"); plans choose categories with enough recordings |
| S2 dead procedural SFX module | not carried into v5 (synthesised whooshes were rejected by lolly) |

## Earlier render mistakes (pyramid, scream-test, gymbans, v3 boards)

| Mistake | v5 check |
|---|---|
| full stop, curly apostrophe, middle dot | V19 (schema text rules), QA text report |
| yellow ellipse / circles on pointers | V17 (no circle/ring/ping/tick keys), pointer has no marker field; V05 colour rule |
| 12 fonts in one Short | one theme per plan: 4 type roles, fonts from tokens only |
| music bed reused across videos | V10: music refused |
| text early / paraphrased | V07/V08 static, C04 at compile (never early, <= 0.25 s late) |
| tiny labels | C10: labels >= 52 px at 1080 |
| body cropped by close-ups | C07 every frame for `body` assets |
| text over a subject | C11 every 3rd frame |
| ropes detached at the balloon split | V03 + per-frame rope rig |
