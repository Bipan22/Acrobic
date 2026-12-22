# Acrobic render farm

GitHub Actions render farm for the Acrobic Girls Shorts. **Engine v2**: real footage (stock, archive, stills, Google Flow
clips) trimmed and cropped to 1080x1920 @ 30 fps, designed graphics from headless Chrome, edge-tts VO, synthesised SFX,
loudness-mastered mix, gates. Free tools only; no grade on footage; hard cuts.

- `engine/` engine v2 (`docs/ARCHITECTURE.md`); `engine/gfx/` graphics lane; `engine/legacy/` v1 for reference
- `jobs/<slug>/job.json` one video (optional files in release `job-<slug>`)
- `.github/workflows/render.yml` v2 farm; `render-legacy.yml` v1 jobs (pinned to tag `engine-v1.0.0`); `smoke.yml` legacy check
- `scripts/hark_submit.py` Hark-side handshake (push, assets, dispatch, status, fetch)
- `pins.json`, `requirements.lock`, `requirements-nodeps.lock` every external version pinned by sha256
- `docs/HOWTO.md` how to make and edit a video

The repository is public: never commit secrets or media; media lives in release assets.
