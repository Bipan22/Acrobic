# Engine v1 (legacy, read-only)

The v1 engine (2.5D AI plates, puppets, strobe/ghost trails, pose swaps, paper-collage style) lives here for reference only.
It is not imported by engine v2. Jobs that pin `"engine": "1.x"` (gymbans-v2) run on `.github/workflows/render-legacy.yml`,
where `scripts/pin_engine.sh` restores `engine/`, `fonts/`, `requirements.lock` and `pins.json` from tag `engine-v1.0.0`,
so they rebuild exactly as before.
