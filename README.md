# Acrobic engine (v4)

Code-first short-video system. Everything heavy runs on GitHub Actions; a push to `jobs/**` or `engine/**`
makes the video named in `jobs/ACTIVE`.

## Pipeline (`.github/workflows/render.yml`)

1. **Voice first** (`acro.cli voice`): `script.txt` -> Kokoro-82M (Apache-2.0, CPU) narration, line by line,
   cached per line. faster-whisper listens back: exact word times for the picture, plus a pronunciation check.
2. **Assets** (`acro.cli prep`, in parallel): every file in `assets/` must be listed in `assets.json` with its
   source and licence. Per asset: `upscale` (`esrgan2` for objects, `lanczos2` for textures) and `cutout`
   (`birefnet-general` / `birefnet-portrait`). Cached by content; spread over runners by cost.
3. **Plan**: the scene is built against the word times. Every frame gets a fingerprint of what decides its
   pixels; the timeline is cut into blocks (15 frames, finer where heavy). Blocks already rendered in an
   earlier run are reused; the rest are spread longest-first over up to 20 runners x 4 cores.
4. **Render** only the changed blocks; each block is encoded at final quality on its own.
5. **Sound** (in parallel with 4): real recordings from the sound library (see below), a different file for
   every cue, never one used by the last 3 videos, fitted to the cue's length and strength, slight pitch/level
   variation; effects duck under the voice; quiet room ambience; two-pass loudness to -14 LUFS.
6. **Assemble**: blocks joined by stream copy (no re-encode), audio muxed, QA (frame count, black frames,
   frozen stretches, loudness), contact sheet. Render costs are learned (`engine/calib.json`).

Edit one line of narration -> only that line is re-voiced; edit one image -> only it is re-prepared and only
the seconds it is on screen are re-rendered. (If a narration edit changes a line's length, everything after
it shifts in time and is rendered again.)

## Switches (`jobs/<slug>/job.json`)

`python -m acro.cli features --job jobs/<slug>` lists every switch, whether it is built, and its default.
A style pack (`engine/styles/*.json`) gives a look; the job's own settings win. A switch that is not built
yet stops the run instead of silently doing less.

## Sound library (`.github/workflows/sfx-library.yml`)

Built on up to 20 runners from the free Sonniss #GameAudioGDC bundles (royalty-free, commercial use, no
attribution) via the official mirrors, cut into single one-shots and kept **only in the Actions cache**:
the licence forbids re-sharing the raw files, so they are never committed or uploaded as artifacts.

Fonts: Google Fonts (OFL / Apache 2.0), in `assets/fonts`.
