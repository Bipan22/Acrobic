# Render requests

Committing a JSON file here (on branch `v5`) starts `v5 Render` for one plan. GitHub only lets workflows that
live on the default branch be dispatched by button/API, and `main` stays untouched until v5 is proven, so a
committed request is the trigger. Change exactly one request per push.

```json
{"plan": "videos/<id>/plan.json", "mode": "video", "min_runners": 1, "max_runners": 8, "target_s": 60,
 "stills": "auto", "note": "why this render"}
```
`mode: stills` renders approval stills (PNG) only. `mode: video` needs lolly's approval in the plan
(the validator refuses otherwise). Bump `note` (or any field) to re-run the same plan.
