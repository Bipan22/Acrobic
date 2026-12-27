# Acrobic v5 (branch `v5`)

A general system that turns **one plan + new images + a voice script** into a vertical 1080x1920 cinematic
explainer Short (style A: photoreal art-directed 2.5D worlds, a moving camera, designed type landing on the
spoken word, object-led transitions). Every video gets new visuals, animation and transitions designed from
its own script and voice-over. The repo keeps only **engine code and craft rules**: no templates, no world or
asset library.

> `main` still holds the v4 engine. v5 lives only on this branch until it is proven and lolly says to merge.

## Who does what

| Step | Who | Where |
|---|---|---|
| Script, research, shot plan (the plan JSON), every image (`generate_image`) | Hark | outside GitHub, committed to `videos/<id>/` |
| Human-viewer-critic on the still + plan, then **lolly's yes on a still** | Hark + lolly | recorded in the plan's `approval` block |
| Validate, voice, word timing, compile, render, sound, assemble, QA | GitHub Actions | `.github/workflows/v5-render.yml` |

No GPU and no image model runs in GitHub.

## The pipeline (`v5 Render`, started by committing `render-requests/<name>.json` on v5)

```
validate ──► prepare ──► compile (once) ──► render ×R (matrix) ──► assemble ──► qa
approval     pinned       voice + word        contiguous GOP-       stream-copy    frames, PTS, tags,
lock +       venv +       timing check,       aligned frame         join + mux,    decode-as-YouTube colour,
all rules    ffmpeg,      timeline, matrix,   ranges, 4 procs       refuses gaps   loudness, text report,
             loud caches  sound master        per runner                           contact sheet, timings
```

Details: [docs/PIPELINE.md](docs/PIPELINE.md). Plan format: [docs/PLAN_SCHEMA.md](docs/PLAN_SCHEMA.md).
What Hark must supply per video: [docs/HARK_PER_VIDEO.md](docs/HARK_PER_VIDEO.md).
Every past GitHub error and where v5 fixes it: [docs/AUDIT_FIX_MAP.md](docs/AUDIT_FIX_MAP.md).
Dependencies, models and licences: [docs/LICENSES.md](docs/LICENSES.md).

## The hard lock

`python -m acro5.validate videos/<id>/plan.json` runs first in every render. A content video is refused unless:

- the plan has `approval` with `approved_by: "lolly"`, the sha256 of the still she approved (the file is in
  the repo), `critic: "SHIP"` with the critic's report in the repo, her words, and the sha256 of the plan
  itself: **any edit after her yes invalidates the approval**;
- the physical-connections checklist lists every rope, chain, joint, strap, cloth and hair, and how it stays
  attached when parts move (split objects without a drawn-per-frame rope or a pivot joint are refused);
- every on-screen string obeys her text rules and lands on its spoken word, no orange/yellow/gold/amber in
  type or graphics, no shadow or glow, no circles, no music, every sound tied to an on-screen action;
- 22 further bad-input classes (fonts, tokens, anchors, typos...) are rejected with a readable message.

Timing rules that need the real voice (text never early and at most 0.25 s late, reading time, max 2 text
items, body never cropped, no plate edge, text contrast on the actual picture, text never over a subject)
are checked again when the timeline is compiled.

## Run locally (engineering only; real renders happen in GitHub)

```bash
uv sync --frozen --group dev            # Python 3.12, locked
tools/get-ffmpeg.sh                     # pinned ffmpeg 8.1 static build, sha256-checked
export FFMPEG=$PWD/tools/ffmpeg-bin/ffmpeg FFPROBE=$PWD/tools/ffmpeg-bin/ffprobe
uv run pytest -q
uv run python -m acro5.validate videos/test-smoke/plan.json
```

## Layout

```
src/acro5/        schema, validate, compile, render, motion, geom, easing, colour, fonts, prep,
                  voice, sound, encode, work (matrix/render/assemble), qa, numwords, tokens
themes/           base.tokens.json (the token contract; a plan overrides any token)
fonts/            Montserrat, Inter Tight, Barlow Semi Condensed (OFL)  + assets/fontlib (59 OFL families)
videos/<id>/      plan.json + this video's own images + approval still + critic report
videos/test-smoke TEST plan (shapes and test cards only) that proves the pipeline end to end
tools/            pinned ffmpeg (ffmpeg.lock, get-ffmpeg.sh); sfxlib (Sonniss library builder, cache only)
tests/            validator (22 classes + locks), springs/motion, colour round trip, frame counting
```
