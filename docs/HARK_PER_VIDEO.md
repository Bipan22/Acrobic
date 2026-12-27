# What Hark supplies for every video (in this order)

Nothing here is reused between videos except the engine and the rules. Every video's images, worlds,
motion, transitions and sound choices are designed from its own script and voice-over.

## Before anything is committed (STOP GATE)

1. Load the skills `cinematic-explainer-editing` and `human-viewer-critic`; read the brief.
2. Read the whole script; for every line write meaning, what the viewer sees, what physically happens
   (pre-production table). Research era, place, objects, physics, with sources.
3. Write the plan: shots on word anchors, camera intent, objects, light, transitions (each with an on-screen
   cause), text (narrator's exact words), sounds (each tied to an action).
4. Write the **physical-connections checklist**: every rope, chain, joint, strap, cloth, hair; how it stays
   attached when parts move. Anything cut into parts must still look like one real object.
5. Speed, scale and body proportions checked like a viewer (real speeds, 7-7.5 heads, door as the ruler).
6. Generate the images with `generate_image`: one object per image on a flat plain background (colour far
   from the object's colours), the same light line for everything in a shot; plates as separate images.
7. Commit the plan and images (no approval block yet) and a render request with `mode: stills` (GitHub
   renders PNG stills only, never a video, and checks every rule except the approval lock). Run the
   human-viewer-critic subagent on the stills and the plan, fix everything, repeat until SHIP.
8. Show lolly the still. **No yes = no render.**

## What goes into the repo (branch v5)

```
videos/<id>/plan.json                 the plan (acrobic.plan/5)
videos/<id>/assets/*.png              this video's own images (sha256 in the plan)
videos/<id>/approval/still.png        the exact still lolly approved
videos/<id>/approval/critic.md        the critic's SHIP report
```
In the plan:
- `assets[*]`: `file`, `sha256` (`python -m acro5.cli file-hash`), `source: hark-generate_image`, `prompt`,
  `licence`, `light`, `facing`, `body` (true for people/creatures), `key` for flat-background cut-outs,
  `parts` (+ `parent`, `pivot`) when an object is split.
- `connections`: the checklist (required even when empty: then `none_reason`).
- `approval`: `approved_by: lolly`, time, still path + sha256, `critic: SHIP`, report path, her words,
  `plan_sha256` = `python -m acro5.cli plan-hash videos/<id>/plan.json` (computed LAST; any later edit
  needs a new yes).

## Then

1. Push to `v5`. `v5 CI` validates every plan.
2. Commit `render-requests/<id>.json` with `{"plan": "videos/<id>/plan.json", "mode": "video"}`.
3. Read `<id>-qa` (qa_report.json, text_report.md, contact sheet) and look at the contact sheet before
   showing anything. Report measurements honestly (audio is measured, never "listened to").
