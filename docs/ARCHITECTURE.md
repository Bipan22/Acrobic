# Architecture

Goal: any edit rebuilds only what it touches. Every stage output is addressed by a content hash of its inputs and kept
in the cache release `cache-<slug>`; a run restores what is unchanged and computes the rest.

```
 Hark sandbox (handshake only)                GitHub Actions  (render.yml, workflow_dispatch slug/width/redo)
 ─────────────────────────────                ─────────────────────────────────────────────────────────────────
 AI images (generate_image)  ─┐               preflight ── schema, assets, dimensions, fonts, audio decode
 script / job.json / shots.py ├─ hark_submit ─▶ prep ─┬─ stages (registry)  tts │ upscale │ depth │ cutout
 mix.py / rigs.json          ─┘   (assets →   │      │    each item: st-<stage>-<hash>.tar  (restore or build+store)
                                 job-<slug>)  │      ├─ gates(prep)  cutout_edges │ headlines
                                              │      ├─ captions.srt + upload.txt (sidecars)
                                              │      └─ blockkeys → plan: blocks whose blk-<hash>.tar is missing
                                              ├─ render × ≤width   only the missing blocks → blk-<hash>.tar
                                              ├─ aux   audio key → st-audio-<hash>.tar (stems + master) or mix+master
                                              │        gates(audio), joint-audit sheets
                                              └─ join  cached + new blocks → concat → encoders (final, preview)
                                                       gates(final) puppet_poses │ drawn_text, video gate, QA sheets
                                                       → artifact "outputs" + release out-<slug>-<run>
```

## What a block key covers (engine/blockkeys.py)
6-frame blocks. key = hash(render engine files + style pack + fonts + numpy/opencv pins + intermediate encoder,
job picture fields, words.json, plugins, the shot module's assembly code) + for each frame: the active shot's spec
(its function + every helper it reaches + the plates/sprites/rig entries it names) + the headline lines visible on
that frame. Loop-blend frames also depend on frame 0. So:
- a headline edit re-renders only the frames where that line is on screen;
- a shot edit (or its plate/sprite/rig) re-renders only that shot's blocks;
- a shared helper edit re-renders only shots that call it;
- an engine/style edit re-renders everything (it changes every pixel), a QA/join/audio edit renders nothing.

## Modules (registered by name, chosen in config)
| kind | lives in | chosen by |
|---|---|---|
| style pack | `engine/styles/<name>.py` + `<name>.json` (palette, fonts, headline rows, grades) | job.json `style`; per-job overrides in `jobs/<slug>/style.json` |
| devices | style module defaults; alternatives in `engine/devices/*.py` or `jobs/<slug>/plugins/*.py` (`@register('device', name)`) | job.json `devices: {"timeline": "<name>"}` |
| rigs | `jobs/<slug>/rigs.json` (hinge parts per sprite) | by sprite name in the shot spec |
| shots | one function per shot in `jobs/<slug>/shots.py` + the `SHOTS` table | edit the function / table |
| prep stages | `engine/prep.py` registry: tts, upscale, depth, cutout | job.json `prep` (order, settings), `disable_stages` |
| audio | voice `engine/tts.py`; mix plan `jobs/<slug>/mix.py`; master `engine/master.sh` | job.json `vo`, `audio` |
| QA gates | one script each, registered in `engine/run_gates.py` (phase prep/audio/final) | job.json `gates: {"disable": [...]}` |
| encoders | `engine/encoders.py` (intermediate_hq/lossless, final_h264, preview_540p) | job.json `encode` |
| transitions | per-shot code + hard-cut hand-off and loop blend in `render_core`/`render` | shot module |

## Versioning
`engine/VERSION` (semver) and git tags `engine-vX.Y.Z`. A job pins `"engine": "X.Y.Z"`; when main moves on,
`scripts/pin_engine.sh` overlays `engine/ fonts/ requirements.lock pins.json` from that tag, so old jobs rebuild
identically. Bump PATCH for fixes that do not change pixels, MINOR for new modules, MAJOR when the workflow ↔ engine
contract (script names/arguments) changes. External tools are pinned by sha256 in `pins.json` (ffmpeg, models),
`requirements.lock` (pip, hashes) and `fonts/fonts.lock.json`.

## How to change X
| change | edit | rebuilds |
|---|---|---|
| a headline's words or timing | `hl(...)` line in `shots.py` | blocks where that line is visible (+ encode) |
| one shot's motion/camera/devices | that `s_xx` function | that shot's blocks |
| a plate or sprite image | re-upload the asset (same name) | shots using it (+ its depth/cut-out item) |
| a rig hinge/poly | `rigs.json` entry | shots drawing that puppet |
| shot boundaries / order | `SHOTS` table | shots whose frame ranges moved |
| a VO sentence | `script_tts.json` | that sentence's TTS; timings shift so most picture blocks re-render |
| music/SFX/ducking | `mix.py` | audio only (no picture blocks) |
| loudness target | `job.json audio.master` | audio master only |
| palette / fonts / headline rows | `jobs/<slug>/style.json` | all picture blocks (every pixel can change) |
| swap a device | `job.json devices` + plugin file | blocks of shots using it (plugins are in every key: all) |
| final encode settings | `job.json encode` / `encoders.py` | encode only |
| a QA gate threshold | the gate script / `gates.disable` | nothing renders; gates re-run |
| force a rebuild | dispatch `redo`: `B3`, `tts`, `depth`, `audio`, `picture`, `all`, `nocache` | what you name |
