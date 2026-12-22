# HOWTO - Acrobic render farm, engine v2

Engine v2 makes Shorts (1080x1920, 30 fps) from **real footage** (stock, archive, stills, Google Flow clips) plus
**designed graphics** drawn by headless Chrome. No grade, tint, LUT, bloom, smoke, puppets, ghosts or beat-sync.
Hard cuts. Nothing is burned in except the graphics; captions and credits are sidecar files.
Old v1 jobs (puppets / paper) still rebuild on `render-legacy.yml` (see the end).

## 1. Make a video
1. Write `jobs/<slug>/job.json` (copy `jobs/demo-v2/job.json`):
   - `sources`: every clip, photo and music track: `url` + `sha256` + `credit` (`provider`, `title`, `author`, `license`, `link`).
   - `shots` in edit order. `source`: `archive` | `stock` | `still` | `flow`.
     Video: `src`, `in`, `out` (exact seconds used), optional `speed`, `zoom`, `center` (`"auto"` = MediaPipe pose, or 0..1),
     `subject_hint` [x, y] for auto. Still: `dur`, `move` (`push_in`, `pull_out`, `pan_left`, `pan_right`, `drift`), `amount`.
     Flow: `asset` (e.g. `flow/F1.mp4`), `dur`, `use_in` (second of the Flow clip to start from), `flow` {setting, subject,
     action_start, action_end, camera}; `standin_credit` if a stock clip stands in for it.
   - `vo.lines`: `text` (captions, correct spelling) and optional `say` (spoken form). `vo.pronounce`: phonetic spellings
     for the voice only. Voice is fixed: en-US-AndrewMultilingualNeural at -4 %.
   - `gfx.events`: `slam`, `headline`, `label`, `lowerthird`, `timeline`, `counter`, `stamp`, `trajectory`, `map`
     (times in seconds on the edit; `at_word` lands an event on a spoken word). Stamps auto-place in clear space.
   - `music` {src, in}, `ocr_allow` (real words in the footage), `readcheck`, `credits.production`, `upload.hashtags`.
2. `python3 scripts/hark_submit.py push` (code + job to git; never media).
3. Files that are not URLs (Flow clips, own photos): put them in a folder at the same paths and
   `hark_submit.py assets <slug> <folder>` (release `job-<slug>`).
4. `hark_submit.py dispatch <slug>` -> run id. Poll with `status <run id>` (one call, < 120 s). `fetch <slug> <run id>`.

## 2. Flow clips
If a `flow` shot's file is missing, the run stops after the check with `farm_status: waiting_for_clips` and the artifact
`flow_requests` (`flow_requests.md`): per shot the exact edit seconds, which seconds of the ~8 s Flow clip are used, and a
ready-to-paste 9:16 prompt. Make the clip, upload it with `assets`, dispatch again. upload.txt then carries the AI
disclosure line (not for a `standin_credit` stock stand-in).

## 3. Edits
Change `job.json`, push, dispatch. Each shot, TTS line and 1-second render block is cached by content hash in release
`cache-<slug>`; only touched blocks re-render (`render_report.json` says how many). Force: `--redo A1,score` (ids),
`footage`, `picture`, `all`, `nocache`.

## 4. Gates (the run fails with a report in `prep-qa` / `outputs/qa`)
OCR (no garbled text in AI/stock footage; real archive signage is listed only), safe zone (no text in the top 8 %,
bottom 25 %, right 12 %), stamp/text overlap, frame 0 already moving, a visual change at least every 2.5 s, VO sentence
gaps 120-250 ms and no gap > 0.6 s, Lemo reading time, audio (-14 LUFS / -1 dBTP master, VO -15, music -27 ducked
5-11 dB, every SFX >= 8 dB under the VO, one SFX per graphic event), video format/frames/A-V length.

## 5. Outputs
`final.mp4`, `preview_540p.mp4`, `captions.srt`, `upload.txt`, `audio_gate.json`, `mix_report.json`, `sfx_plan.json`,
`render_report.json`, `qa/` (gate reports, OCR list, contact sheet, full-size frames 0 and mid). Also release
`out-<slug>-<run id>` when all gates pass.

## 6. Legacy (v1)
Jobs with `"engine": "1.0.0"` (gymbans-v2) are dispatched to `render-legacy.yml` automatically; `pin_engine.sh` restores
the v1 engine from tag `engine-v1.0.0`. The v1 code is kept for reference in `engine/legacy/`.

## Limits
Free plan: 20 parallel jobs (default width 18), 6 h per job. Artifacts: work 3 days, outputs 14 days.
