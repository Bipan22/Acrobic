# What Hark does for every video, and what GitHub does (step 2, 27 Dec 2026; step 2b 28 Dec 2026)

Nothing is reused between videos except the engine and the rules. Every video's images, worlds, motion,
transitions and sound choices are designed from its own script and voice-over.

Rule: GitHub does every job it can. Hark only does what GitHub cannot: understand the script and write the plan,
make the images with `generate_image`, read GitHub's short reports, judge like a viewer, and give the go-ahead.

## Who does what

| Job | Who | Where |
|---|---|---|
| Read the script, research, pre-production table, the plan (shots on word anchors, connections, text, sounds) | Hark | `videos/<id>/plan.json` |
| Make the images (one object per image on a flat plain background, matched light; plates separate) | Hark (`generate_image`) | `videos/<id>/assets/*.png`, committed RAW |
| Cut-outs: matte (rembg BiRefNet-lite / u2net), colour key, background un-mixing (despill + de-halo), chroma despill, specks, optional hole fill (`fill_holes`), edge colour from the interior (`edge_px`, no dark fringe); halo + dark-edge numbers in the job summary | GitHub `assets` job | cached by image sha256 |
| Depth maps for plate parallax (Depth-Anything-V2-Small, CPU) | GitHub `assets` job | cached by image sha256 |
| Rig assembly (separate images into one object), cables/ropes drawn every frame from snapped anchors | GitHub engine | every frame |
| Relight every cut-out into its plate: colour match, key ramp + directional shading (warm lit side, cool darker far side and underside, shadow colour sampled from the plate), rim, sky-coloured edge glow on the shade side, light wrap, the plate's softness (auto from its enlargement) and its own grain, contact shadow; every rig part lit on its own | GitHub engine | every frame |
| Voice (edge-tts Andrew), word timing check (faster-whisper) | GitHub `compile` | |
| Rule checks: validator (V01-V19), compile checks (C01-C13 incl. contrast, cropping, empty opening) | GitHub | `validate` / `compile` |
| Approval stills + still-lint (L01-L12, incl. L11 Shorts UI zones, L12 dark rim) + contact sheet + cut-out previews | GitHub `compile` (stills mode) | artifact `<label>-stills` |
| Similarity to other videos (perceptual hash) | GitHub still-lint L10 + QA gate | |
| Video render, join, loudness, QA gate | GitHub (only after lolly's yes) | `render`, `assemble`, `qa` |
| Look at the stills like a viewer (human-viewer-critic), fix, show lolly | Hark | |

## Per video, in order (STOP GATE)

1. Load the skills `cinematic-explainer-editing` and `human-viewer-critic`; read the brief.
2. Read the whole script; for every line write meaning, what the viewer sees, what physically happens
   (pre-production table). Research era, place, objects, physics, with sources.
3. Write the plan. List **every physical connection** (rope, chain, cable, strap, joint, cloth, hair) and how it stays
   attached. An object whose parts move separately is a `rig`: each part its own image (generated WITHOUT the
   connecting ropes), the ropes as `drawn_per_frame` connections with anchors that `snap` to the real edge. The
   validator refuses loose pieces, a hanging part with fewer than 2 ropes, and any split without a connection.
4. Speed, scale and body proportions checked like a viewer (real speeds, 7-7.5 heads, door as the ruler).
5. Run the human-viewer-critic on the plan; fix.
6. Generate the images with `generate_image`: one object per image on a flat plain background whose colour is far
   from the object's colours (`#00FF00` unless the object is green), the same light line for everything in a shot.
   Commit them RAW. Key: `{"mode": "flat+model"}` (default model birefnet-general-lite). Never key in the sandbox.
7. Commit the plan, images and `render-requests/<id>-stills.json`:
   `{"plan": "videos/<id>/plan.json", "mode": "stills", "stills": "0,auto,peak"}` (change any field, e.g. `rev`, to
   run it again: a request only runs when its file changes).
8. Read the run's job summary (still-lint PASS/FAIL lines, asset-prep halo numbers). Download the artifact
   `<label>-stills` (stills, `lint/lint.md`, `lint/contact.png`, `prep/previews/*_check.png`). Run the
   human-viewer-critic on the stills; fix through GitHub (plan or images), repeat until SHIP.
9. Show lolly the still. **No yes = no render.**

## Rig and text checklist (learned on the balloon test, 28 Dec 2026)
- Generate every part of a rig at the SAME camera height and light as the plate (eye level / slightly above when the
  plate is seen from above). Image models drift to a low angle for balloons: check the mouth/underside before committing.
- Ropes/cables spread like the real thing: top anchors across the parent's real attachment edge (outer ends + about
  30 % in, `snap: bottom`), bottom anchors on the child's corners (`snap: nearest`), so they converge; 2 px on screen,
  mid-grey with `shade_color` for the side away from the sun. Real proportions: basket ~1/8-1/10 of envelope width.
- Text on 9:16: keep it out of the Shorts UI (bottom ~21 %, right ~16 % between 42 % and 79 % height, top 7 %);
  still-lint L11 fails otherwise.

## What goes into the repo (branch v5)

```
videos/<id>/plan.json                 the plan (acrobic.plan/5)
videos/<id>/assets/*.png              this video's own RAW images (sha256 in the plan)
videos/<id>/approval/still.png        the exact still lolly approved
videos/<id>/approval/critic.md        the critic's SHIP report
render-requests/<id>-stills.json      stills request (no video)
render-requests/<id>.json             video request (only after her yes)
```
In the plan:
- `assets[*]`: `file`, `sha256` (`python -m acro5.cli file-hash`), `source: hark-generate_image`, `prompt`, `licence`,
  `light`, `facing`, `body` (true for people/creatures), `key` for flat-background cut-outs, `kind: rig` with `canvas`
  and `parts[*].src` for objects made of several images.
- `connections`: the checklist (required even when empty: then `none_reason`).
- elements: optional `look` (relight/shade/wrap/edge glow/softness/grain/shadow; sensible defaults for every cut-out),
  `keep_clear` for the hero; rig parts may carry their own `look` (e.g. a basket darker and warmer-left than its
  envelope), plus `exposure`/`saturation` to match separately generated parts;
  `step_fps: 12` for a stepped look; plates: optional `parallax: {"near": 0.35}` (depth map made in GitHub).
- `approval`: `approved_by: lolly`, time, still path + sha256, `critic: SHIP`, report path, her words,
  `plan_sha256` = `python -m acro5.cli plan-hash videos/<id>/plan.json` (computed LAST; any later edit needs a new yes).
- Real-image pipeline TESTs (`kind: test` + `pipeline_test`) are stills only until an approval block is added.

## Then (after her yes)

1. Push to `v5`. `v5 CI` validates every plan and runs the tests (engine + asset prep with real models).
2. Commit `render-requests/<id>.json` with `{"plan": "videos/<id>/plan.json", "mode": "video"}`.
3. Read `<id>-qa` (qa_report.json incl. the similarity gate, text_report.md, contact sheet) and look at the contact
   sheet before showing anything. Report measurements honestly (audio is measured, never "listened to").
