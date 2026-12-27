# Dependencies, models, fonts and their licences (checked 27 Dec 2026)

Everything installed by v5 is pinned in `uv.lock` (hashes) or by sha256 (`tools/ffmpeg.lock`, fonts by
the timeline). Licences read from each project's own LICENSE file via the GitHub API or PyPI metadata.

## Installed (used now)

| Component | Version | Licence | Job | Why |
|---|---|---|---|---|
| numpy | 2.2.6 | BSD-3-Clause | all | arrays |
| opencv-python-headless | 4.11.0.86 | MIT (wrapper) / Apache-2.0 (OpenCV) | render | warps, blurs, keying |
| pillow | 11.3.0 | MIT-CMU (HPND) | validate, prep | image reading |
| pydantic | 2.14.4 | MIT | validate | strict plan schema |
| uharfbuzz (HarfBuzz) | 0.57.0 | Apache-2.0 (HarfBuzz: Old MIT) | compile, render | text shaping, GPOS kerning |
| fontTools | 4.69.1 | MIT | compile, render | static instances of variable fonts, coverage/feature checks |
| freetype-py (FreeType) | 2.5.1 | BSD-3-Clause (FreeType: FTL) | render | glyph rasterising from the same static instance |
| soundfile (libsndfile) | 0.13.1 | BSD-3-Clause (libsndfile LGPL-2.1, dynamically loaded) | voice, sound | audio I/O |
| scipy | 1.15.3 | BSD-3-Clause | sound, voice | resampling, ducking filter |
| edge-tts | 7.4.3 | LGPL-3.0 (srt.py MIT) | compile (voice) | en-US-AndrewNeural, lolly's chosen voice; used unmodified as a library. **Note:** it calls Microsoft's Edge read-aloud service; re-check the service terms before public uploads (flagged in the skill) |
| faster-whisper | 1.2.1 | MIT | compile (voice check) | word-time verification |
| CTranslate2 | (lock) | MIT | voice check | whisper runtime, no torch |
| model Systran/faster-whisper-small.en | HF rev d1d751a5 | MIT | voice check | downloaded once, Actions cache |
| av (PyAV) | 15.1.0 | BSD-3-Clause (bundled FFmpeg LGPL) | voice check | faster-whisper import; pinned (probe #4) |
| uv | via setup-uv v10.4.2 | Apache-2.0 / MIT | prepare, CI | locked installs |
| pytest | 9.2.0 | MIT | CI | tests |
| FFmpeg static build (BtbN/FFmpeg-Builds n8.1.4, GPL variant) | sha256 43b82e00... | build scripts MIT; FFmpeg binary GPL-3.0 (x264) | all encode/decode | downloaded on the runner and executed only; not redistributed, not committed |
| rembg | 2.0.98 | MIT | assets (own env `tools/assetprep`) | object matte for Hark's flat-background cut-outs (body mask; the flat key gives the edge) |
| model birefnet-general-lite (ZhengPeng7/BiRefNet) | rembg release, md5 pinned by rembg 2.0.98 | MIT | assets | default matte model (named explicitly; rembg's default and bria models are never used) |
| models u2net / u2netp / isnet-general-use | rembg releases | Apache-2.0 | assets, CI | selectable matte models; u2netp (4.7 MB) runs in CI |
| onnxruntime | 1.32.0 | MIT | assets | runs the matte and depth models on CPU (no torch) |
| model Depth-Anything-V2-Small ONNX (onnx-community, commit 4472b73) | sha256 afb6a5c2... (`tools/assetprep/models.lock`) | Apache-2.0 (Small only; Base/Large are CC-BY-NC: never) | assets | depth map for per-pixel plate parallax |
| asset-prep env pins (numpy 2.5.5, pillow 13.0.0, scipy 1.18.1, opencv-python-headless 4.13.0.92, pymatting, numba) | `tools/assetprep/uv.lock` | BSD / MIT / Apache-2.0 | assets | kept apart from the engine pins on purpose |
| Sonniss #GameAudioGDC one-shots | `sfxlib-v1-*` cache | Sonniss licence (royalty-free, commercial use, no re-sharing) | sound | stays in the Actions cache only, never committed or uploaded |

## Fonts (in the repo)

| Font | Licence | Role |
|---|---|---|
| Montserrat (variable) `fonts/montserrat` | SIL OFL 1.1 (OFL.txt beside it) | default headline + key word (lolly has not picked; Montserrat was the recommended option) |
| Inter Tight (variable) `fonts/intertight` | SIL OFL 1.1 | labels |
| Barlow Semi Condensed SemiBold/Medium `fonts/barlowsemicondensed` | SIL OFL 1.1 | numbers (has `tnum`) |
| `assets/fontlib/*` (59 families, kept from v4) | SIL OFL 1.1 each (OFL.txt in each folder) | per-video choices via theme overrides |

## Recommended, NOT installed (optional, licences checked)

| Repo | Licence | Would do | Why not now |
|---|---|---|---|
| advimman/lama | Apache-2.0 | fill holes behind split parts / depth slices | needs torch; not needed while parts are generated whole |
| skia-python | BSD-3-Clause | vector drawing | needs libEGL/libGL from apt on runners (an apt step on the critical path); HarfBuzz + FreeType + numpy cover type and shapes |

Never used: AGPL tools, python-lottie (AGPL), XTTS-v2 / F5-TTS (non-commercial), MusicGen (non-commercial),
Remotion (company licence), Depth-Anything Base/Large, rembg's default bria model.
