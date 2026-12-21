# HOWTO - Acrobic render farm (Bipan22/Acrobic)

## 1. The split
**Hark (sandbox) does only the handshake:** generate the AI images (`generate_image`), write the plan, script and job
files, upload them, dispatch, collect. **GitHub does everything else on CPU runners:** edge-tts VO with word and
sentence timings, Real-ESRGAN upscale, Depth Anything V2 depth, cut-outs, chunk rendering, concat, music/SFX mix with
ducking and the VO/SFX gate, alimiter + two-pass loudnorm (-14 LUFS / -1 dBTP), audio gate, captions, QA sheets,
540p preview, final encode. Nothing is burned into the picture: captions (`captions.srt`), credits and the AI
disclosure note (`upload.txt`) are sidecar files only.

## 2. Submitting a job from Hark
```
python3 /workspace/work/ghfarm/repo/scripts/hark_submit.py push            # sync engine/jobs code (git data API)
python3 .../hark_submit.py assets <slug> <stage_dir>                       # inputs -> release job-<slug> (assets.tar)
python3 .../hark_submit.py dispatch <slug> [--width 18] [--redo B3,audio]   # prints RUN_ID, returns at once
python3 .../hark_submit.py status <RUN_ID>                                 # one poll (shell commands are capped at 120 s)
python3 .../hark_submit.py fetch <slug> <RUN_ID> [--out DIR]               # outputs -> /workspace/work/<slug>/gh/
python3 .../hark_submit.py rerun <RUN_ID>                                  # re-run only failed jobs (one shard + join)
```
`submit <slug> <stage_dir>` does assets + manifest + push + dispatch + wait + fetch in one go (use it only where a
long-running shell is allowed). The token is injected by Hark's gateway on api.github.com / uploads.github.com; the
script never reads or prints it. Default output dir is `/workspace/work/<slug>/gh/` - it never overwrites finals.

## 3. What goes where
| where | what |
|---|---|
| `jobs/<slug>/` (git) | `job.json` (spec, pinned engine version), `shots.py` (one function per shot + `SHOTS` table + headlines), `mix.py` (sound plan), `rigs.json`, `script_tts.json`, optional `style.json`, `plugins/`, `costs.json`, `manifest.json` |
| release `job-<slug>` | inputs only: `assets.tar` (or `assets-NN.tar` parts < 2 GB): `raw/` AI images, or finished `plates/` `sprites/` `raw_sr/`, `audio/extra` `audio/mk` music/SFX, `sfxlib/wav/*.f32`, optionally `vo_full.wav` + `words.json` + `sents.json` |
| release `cache-<slug>` | content-hash cache: `blk-<hash>.tar` (6-frame render blocks + their QA logs), `st-<stage>-<hash>.tar` (TTS sentences, upscales, depth maps, cut-outs, audio stems + master). Safe to delete: everything rebuilds |
| release `tools` | pinned ffmpeg static build (BtbN n8.1.4) and the Real-ESRGAN x4v3 ONNX model |
| release `out-<slug>-<run>` + artifact `outputs` | final mp4, `preview_540p.mp4`, `captions.srt`, `upload.txt`, `CREDITS.txt`, `audio_gate.json`, `video_gate.json`, `render_report.json`, `qa.zip`, contact sheet |
| artifacts `prep-qa`, `qa-joints`, `audio`, `preflight` | gate reports, sprite-edge crops, joint-audit sheets, stems |

Inputs a new job needs: `job.json` (validated by `schemas/job.schema.json`), `shots.py`, `mix.py`, `rigs.json` (may be
`{}`), `script_tts.json`, and in the release: raw AI images (`raw/p_*.png` plates, `raw/s_*.png` green-screen sprites,
`raw/c_*.png` cards) plus the music/SFX files `mix.py` names. Set `vo.mode` to `tts` to make the VO on GitHub.

## 4. Editing a video (only what changed is rebuilt)
Edit the file, `push`, `dispatch`. The prep job hashes every 6-frame block; blocks already in the cache are reused.
See `docs/ARCHITECTURE.md` "How to change X" for what each edit rebuilds. Force a rebuild with `--redo`:
shot names (`B3,C1`), stages (`tts,upscale,depth,cutout,audio`), `picture`, `all`, or `nocache`.
`render_report.json` in the outputs says how many blocks were rendered vs reused.

## 5. Adding a new style
1. `engine/styles/<name>.py`: copy `arena.py`'s public surface (grade, finish, headline, label, chip, sprite, Puppet,
   devices) and change the look; `engine/styles/<name>.json`: palette, fonts (files in `fonts/`, add their sha256 to
   `fonts/fonts.lock.json`), headline rows/margins, grades.
2. A job selects it with `"style": "<name>"` and imports it in `shots.py` (`from styles import <name> as G`).
3. Small per-job tweaks need no new style: `jobs/<slug>/style.json` overrides palette/fonts/headline keys.
4. Device variants: `@register('device', 'timeline_minimal')` in `engine/devices/x.py` (or `jobs/<slug>/plugins/`),
   then `"devices": {"timeline": "timeline_minimal"}`.
5. Bump `engine/VERSION` (MINOR), push, tag `engine-vX.Y.Z` (git refs API), set the job's `"engine"`.
Rules: history (yellow paper collage) is only for history; other niches get their own style pack.

## 6. Gates (any failure fails the run loudly; outputs are still uploaded as the `outputs` artifact)
- preflight: job.json schema, every plate/sprite/rig/SFX/music the code names exists (or a prep stage will make it),
  plate width >= 1.2 x frame width, sprites have alpha, audio decodes, VO fits the timeline, font sha256 + glyphs.
- prep: `cutout_edges` (black fringe / halo / green spill on the alpha boundary of every sprite as the engine
  prepares it, plus puppet rest silhouettes), `headlines` (two lines on one row, any headline in the loop blend, ink past
  the safe margins or out of the top zone, numbers not in the plan incl. rolling counters evaluated per frame).
- audio: -14 +-0.5 LUFS, TP <= -1, 48 kHz stereo, exact length, VO -15 +-1, music -27 +-1.5, duck 5-11 dB, SFX >= 8 dB
  under VO in every 0.5 s VO window, hero hits only in gaps, music audible at frame 0 and in 250-5000 Hz,
  VO runs through the video (first word <= 1.5 s, tail <= 2 s for shorts, no silence > 1.6 s), loop seam.
- final: `puppet_poses` (every puppet at every pose actually drawn: seams, floating fragments, fringe),
  `drawn_text` (numbers in labels/chips vs plan, labels inside the frame), video gate (frame count = timeline,
  1080x1920 30 fps, H.264 yuv420p, AAC 48 kHz, faststart, A/V length, loop last frame ~ frame 0, audio gate pass).

## 7. Reliability
- Pinned: ffmpeg (sha256, mirrored in release `tools`), pip (`requirements.lock` with hashes, `--require-hashes`),
  models (sha256; Depth Anything V2 from Hugging Face at a fixed commit), fonts (sha256), engine (semver tag per job).
- Cached: pip (setup-python), ffmpeg and models (actions/cache keyed by their sha), fonts live in git.
- Retried: every download (`scripts/fetch.sh`, 5 tries + sha check), release fetches, pip, edge-tts (12 tries per
  sentence), cache I/O, and each render block (3 tries in place). A failed shard never cancels the others; re-run
  only it with `hark_submit.py rerun RUN_ID` (or "Re-run failed jobs" in the Actions UI).
- `smoke.yml` renders a 3-second sample (frames 240-329) on every push to `engine/`.

## 8. Limits
- 6 h per job (render shards are capped at 360 min; a 60 s short takes ~1 min per shard).
- 20 concurrent jobs on the free plan: default width 18; prep/aux/preflight share the rest.
- Artifacts: `work`/`blocks-*` 2-3 days, `outputs` 14 days, QA 7 days. Releases are permanent (until deleted).
- Release assets <= 2 GB each; the cache prunes stale blocks above 600 assets.
- edge-tts depends on Microsoft's endpoint: needs edge-tts >= 7.3 since Oct 2026 (pinned 7.4.2). It worked from the
  runner in testing; if it is ever blocked from datacenter IPs, make the VO on Hark (it is light) and ship
  `vo_full.wav` + `words.json` with `vo.mode: asset`.
- **The repo is public**: never commit secrets; everything in git and in releases is world-readable.
