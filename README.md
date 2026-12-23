# Acrobic engine (v4)

Code-first short-video renderer. A video is a Python `scene.py` describing a 2.5D world (photoreal plates,
cut-outs, lettering) seen through one animated camera, lit by motivated lights, finished with real texture.

* **Renderer** (`engine/acro`): numpy + OpenCV + FreeType. Each layer is perspective-warped only where it
  covers the frame. Motion blur is adaptive (samples grow with on-screen travel, static layers cost one warp),
  depth of field per layer, lamp lighting and lamp-driven shadows, lit/embossed lettering, film grain,
  vignette and halftone screen. No browser, no Blender; Three.js only for a shot that truly needs real 3D.
* **Balanced farm** (`plan` / `work` / `assemble`): every frame's cost is estimated from geometry, the
  timeline is cut into 6-frame chunks and spread longest-first across up to 20 runners (and again across each
  runner's cores), so a heavy shot is shared by everyone and all runners finish together. Measured chunk
  times refit the cost model after each run (`engine/calib.json`).
* **Sound**: procedural whooshes timed to measured motion, impacts, ticks on letter reveals, risers, paper.
* **Jobs**: `jobs/<slug>/scene.py` + `assets/`; `jobs/ACTIVE` names the job a push renders.

Fonts: Google Fonts (OFL / Apache 2.0), in `assets/fonts`.
