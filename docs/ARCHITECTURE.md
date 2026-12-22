# Architecture - engine v2

```
prep (1 machine) ─ flow check ──(missing clip)──> stop: waiting_for_clips + flow_requests.md
   │ footage.py   sources (URL, sha256, cached) -> per shot: exact trim, speed (drop/repeat frames), 9:16 crop
   │              around a manual or MediaPipe pose centre (tracked, smoothed), Lanczos to 1080x1920 @ 30, muted
   │ vo.py        edge-tts per line (cached), trim, pauses <= 0.45 s, sentence gaps 120-250 ms, caption words
   │ timeline.py  gfx.json (events + safe zone + avoid boxes from the pose track) -> layout.json (frames.mjs --layout)
   │ gates.py     prep gates          deliver.py  captions.srt + upload.txt
   │ timeline.py  block keys (30 frames, shift-invariant) -> plan: uncached blocks over <= width shards
   ├──> render x N   render.py: frames.mjs (Chrome, transparent PNG, sub-frame motion blur) + composite over the shot
   │                 clips -> H.264 block -> cache blk-<key>.tar
   └──> aux          mix.py (VO, music, SFX) -> master.sh -> audio_gate.py
join: cached + new blocks -> join.py (final, preview, contact sheet) -> gates.py final -> outputs / release
```

| file | job |
|---|---|
| `engine/cfg.py` | job loading, edit frame map, hashing, helpers |
| `engine/footage.py` | sources, shot clips, pose centre, flow requests |
| `engine/vo.py` | voice + pronunciation map + word timings |
| `engine/timeline.py` | graphics data, layout, block keys, shard plan |
| `engine/render.py` | one render shard |
| `engine/mix.py`, `engine/master.sh`, `engine/audio_gate.py` | sound |
| `engine/join.py`, `engine/deliver.py`, `engine/gates.py` | final file, sidecars, gates |
| `engine/gfx/` | graphics page (`page/overlay.js`: devices, `render(t)` contract), `frames.mjs` capture, vendored GSAP, d3, Lemo-Opuscar (MIT code only) |
| `engine/cachestore.py` | content-hash cache in release `cache-<slug>` |
| `engine/legacy/` | v1 engine, reference only |

## How to change X
- A shot's in/out, crop or source: that shot re-encodes; only blocks it covers re-render; audio is remixed.
- A graphic: blocks it overlaps re-render (a stamp also re-renders with its neighbours). Sound plan follows.
- A VO line: that line re-synthesises; picture blocks are untouched unless a graphic is pinned with `at_word`.
- A new device: add `DEV.<name>` in `engine/gfx/page/overlay.js` (paused GSAP timeline, `read`, `boxes`, `hit`) and its
  sound in `engine/mix.py` `sounds()`.

## Pins
ffmpeg static (sha256), Python (`requirements.lock` hashes; `requirements-nodeps.lock` for mediapipe 1.5.0 and
rapidocr_onnxruntime 1.4.4), pose model `pose_full.task` (sha256, mirrored in release `tools`), playwright-core 1.63.0 +
its chromium-headless-shell, fonts in git (OFL), engine semver tags (`engine-v2.0.0`).
