# Acrobic render farm

GitHub Actions video render farm for the Acrobic Girls shorts pipeline. Hark (the planning side) only writes the job
(script, shot module, mix plan) and generates the AI images; everything else runs here on CPU runners:
edge-tts VO with word timings, Real-ESRGAN upscale, Depth Anything V2 depth, cut-outs, parallel chunk rendering,
concat, music/SFX mix with ducking and gates, loudness mastering, encode, previews, captions, QA gates.

- `engine/` reusable engine (2.5D plates + puppets, styles in `engine/styles/`), prep steps, gates, join
- `jobs/<slug>/` one video: `job.json`, `shots.py`, `mix.py`, `rigs.json`, `script_tts.json` (inputs in release `job-<slug>`)
- `.github/workflows/render.yml` the farm (`workflow_dispatch`, input `slug`, `width`=18); `smoke.yml` 3-second check on engine pushes
- `scripts/hark_submit.py` Hark-side handshake (upload, dispatch, poll, download)
- `pins.json`, `requirements.lock`, `fonts/fonts.lock.json` every external version pinned by sha256
- `docs/HOWTO.md` operating guide, `docs/RESEARCH.md` tool research and verdicts

The repository is public: never commit secrets; media lives in release assets, not git.
