# Acrobic look system: every video gets its own look

Free-only. Fonts: Google Fonts (OFL 1.1 / Apache 2.0). Plates: real licensed assets (logged in `assets.json`) or procedural numpy/OpenCV/PIL. Machine-readable data: `/workspace/work/fontlib/fonts.json`, `/workspace/work/fontlib/design/design_system.json`. Reference selector: `/workspace/work/fontlib/design/select_look.py` (writes `variety_log.json`).

## 0. Why, and what this does NOT fix

YouTube's monetization policy (section *Generic or Repetitive Content*, https://support.google.com/youtube/answer/1311392) rejects channels whose videos "look like [they're] made with a template" or "feel interchangeable", but explicitly allows the *same intro and outro* when "the bulk of your content is different". So a changing look is necessary but not sufficient: each video's script, structure, hook, and on-screen explanation must also differ in substance. Use this system together with varied story structures (what-if, how-it-works build, numbers-made-visible, map story, freeze-frame breakdown), not instead of them.

Banned as defaults: fonts Anton, Playfair Display, Inter; red #ff2a1f + white; dark spotlight arena; flat pictograms. No saturated pure red (hue 350-12°, S>0.65, V>0.75) as an accent; no red+white two-colour scheme; no paper/sheet backgrounds; no colour grades on plates.

Pacing reference for explainer Shorts (ReelPantry frame-by-frame measurement of Zack D. Films, Low Poly Shorts, Infographics Show, Kurzgesagt; https://www.reelpantry.com/guides/how-to-make-animated-explainer-videos-like-zack-d-films): new shot every 2.5-3.5 s, first cut within ~2 s, 160-215 wpm narration. All device timings below are sized to fit inside a 2.5-3.5 s shot. Top faceless formats by single-video views (Hype Studio, https://hypestudio.ai/en/blog/most-watched-short-video-formats): what-if scenarios, how-it-works drawings, topics told in numbers, history on a moving map, sounds-fake-but-true; these map onto the worlds below.

## 1. Font library

59 families, 99 TTF files, each folder with its licence file, all opened and rendered with PIL. 94 tested pairings (specimens in `/workspace/work/fontlib/specimens/pairings_01..08.png`). Load with `fontlib.load_font(id, 'display'|'text', size)`; variable axes (wght/wdth/opsz/SOFT/WONK) are applied from the role settings. Fit-to-width at render time: wide extended faces (Unbounded, Krona One, Syne, Michroma, Syncopate) run ~30-40% wider than condensed ones.

| Category | n | Families |
|---|---|---|
| editorial serif | 8 | Fraunces, Newsreader, Literata, EB Garamond, Instrument Serif, DM Serif Display, Young Serif, Gloock |
| didone | 4 | Bodoni Moda, Abril Fatface, Prata, Rozha One |
| slab | 5 | Zilla Slab, Bitter, Alfa Slab One, Arvo, Roboto Slab |
| grotesk | 8 | Space Grotesk, Schibsted Grotesk, Hanken Grotesk, Familjen Grotesk, Bricolage Grotesque, Archivo, IBM Plex Sans, Instrument Sans |
| geometric sans | 6 | Outfit, Sora, Manrope, Urbanist, Red Hat Display, Jost |
| condensed display | 6 | Bebas Neue, Barlow Condensed, Big Shoulders Display, Saira Condensed, League Gothic, Antonio |
| mono | 5 | JetBrains Mono, IBM Plex Mono, Space Mono, DM Mono, Martian Mono |
| handwritten/marker | 5 | Permanent Marker, Caveat, Kalam, Architects Daughter, Caveat Brush |
| stencil | 3 | Big Shoulders Stencil Display, Saira Stencil One, Stardos Stencil |
| rounded | 3 | Nunito, Fredoka, Baloo 2 |
| wide extended | 6 | Unbounded, Michroma, Krona One, Syne, Anybody, Syncopate |

No blackletter. Anton, Playfair Display and Inter are deliberately not in the library.

## 2. Worlds (set families)

A video uses 3-6 worlds: one primary (≥40% of screen time, sets the visual identity) plus supporting worlds for specific beats. Build kinds: proc = procedural; asset = licensed photo/footage (+ birefnet cutout / ESRGAN); depth = asset + depth-map parallax (Depth Anything V2 Small, Apache-2.0).

### 2.1 Schematic overlay (`schematic-overlay`, proc+asset)
- **Looks like:** Hairline vector drafting (dimension lines, force vectors, centre-of-mass dots, angle arcs) drawn ON TOP of a real plate or inside a dark depth volume. Lines draw on stroke by stroke; labels on leader lines. Never a paper/blueprint sheet.
- **Fits:** engineering, physics, how it works, body, architecture, sport. Moods: precise, curious, calm. Font categories: mono, grotesk, handwritten/marker, wide extended.
- **How we build it free:** Polyline stroke-on with cumulative-length masks (cv2.polylines on a supersampled layer), arrowheads as tiny triangles, dashed construction lines; plate untouched underneath.

### 2.2 Isometric diorama (`isometric-diorama`, proc)
- **Looks like:** A floating isometric block world (30° iso) built from extruded prisms with flat-shaded faces, cast as a miniature island hovering over a soft two-stop gradient void. Objects assemble block by block.
- **Fits:** how it works, geography, city, engineering, history, money. Moods: playful, precise, calm. Font categories: geometric sans, rounded, grotesk.
- **How we build it free:** Iso projection of boxes/cylinders in numpy, painter's-algorithm sort, 3 face shades from palette (top/left/right), ambient-occlusion contact shadow as blurred ellipse; camera = 2D pan/zoom on the iso plane.

### 2.3 X-ray / cutaway (`xray-cutaway`, asset+proc)
- **Looks like:** A real object or body; a moving scan band or circular lens reveals an internal layer (skeleton, structure, load paths) drawn as luminous line-art inside the mask only. Outside the mask the plate keeps its natural light.
- **Fits:** body, engineering, animals, food, how it works. Moods: curious, mysterious, precise. Font categories: mono, grotesk, condensed display.
- **How we build it free:** Second layer = edge/line-art of a cutout (Canny + dilate) or hand-authored SVG skeleton; revealed with an animated soft mask (band, circle, wipe). No grade on the base plate.

### 2.4 Macro tabletop (`macro-tabletop`, depth)
- **Looks like:** Extreme close-up of real materials (skin, fabric, chalk, rope, grains) with shallow depth of field, slow rack focus and a slide/orbit; tiny labels on leader lines float in the bokeh.
- **Fits:** body, food, materials, nature, sport. Moods: calm, sensory, luxury, curious. Font categories: editorial serif, didone, mono.
- **How we build it free:** CC0/PD macro photo or footage + depth map (Depth Anything V2 Small, Apache-2.0) -> depth-dependent blur for rack focus and 2.5D parallax dolly.

### 2.5 Data field (`data-field`, proc)
- **Looks like:** An infinite perspective floor of dots/ticks; numbers become physical: unit grids that fill, bars that rise to scale, counters that roll, stacked figures vs a known reference (a person, a bus, a floor).
- **Fits:** money, physics, scale, sport, health, population. Moods: punchy, precise, surprising. Font categories: condensed display, mono, grotesk, wide extended.
- **How we build it free:** Perspective-projected dot grid in numpy, instanced unit glyphs, rolling digits rendered per-glyph with vertical slot masks, bars with overshoot easing.

### 2.6 Moving map / terrain (`moving-map`, proc+asset)
- **Looks like:** A map that changes every sentence: coastlines and borders from Natural Earth, hillshade relief, routes that draw, regions that fill; camera flies and tilts to 2.5D.
- **Fits:** geography, history, travel, nature, war. Moods: epic, calm, curious. Font categories: editorial serif, condensed display, grotesk, mono.
- **How we build it free:** Natural Earth (public domain) shapefiles rasterised with PIL; SRTM/hillshade (public domain) as relief; perspective warp (cv2.warpPerspective) for tilt.

### 2.7 Archive projector (`archive-projector`, asset)
- **Looks like:** Public-domain newsreel/photo footage shown as-is, framed as an object in space (a floating frame, a wall projection, a contact strip), with dated captions and handwritten notes. No colour grade added.
- **Fits:** history, sport, engineering, culture. Moods: nostalgic, calm, serious. Font categories: editorial serif, condensed display, stencil, mono, handwritten/marker.
- **How we build it free:** archive.org / Library of Congress / Wikimedia PD clips via the archive-public-domain-footage workflow; frame-in-space with perspective warp and soft shadow; film-gate jitter only on the frame edge.

### 2.8 Kinetic type stage (`kinetic-type-stage`, proc)
- **Looks like:** Type IS the set: giant words built as 2.5D slabs in space; camera dollies past letters, words stack, squash, swap and form shapes (a pyramid of words). Plates may sit inside letter counters.
- **Fits:** any, psychology, language, sport, physics. Moods: punchy, playful, energetic. Font categories: condensed display, wide extended, grotesk, didone.
- **How we build it free:** Per-glyph rendering with PIL into layers, z-depth per word with perspective scale, extrusion by stacking offset copies in a darker palette shade; image-in-text via glyph masks.

### 2.9 Cutout collage (`cutout-collage`, asset+proc)
- **Looks like:** Real photo cutouts (people, objects) layered at different depths over a flat colour field or a real plate; hard drop shadows, sticker outlines, hand-drawn scribbles; pieces snap and wobble in on steps.
- **Fits:** culture, history, psychology, sport, food. Moods: playful, energetic, quirky. Font categories: grotesk, handwritten/marker, didone, condensed display.
- **How we build it free:** birefnet cutouts from licensed photos, white/ink sticker stroke via mask dilation, step-time animation (12 fps hold) for a crafted feel, parallax by depth order. Never a paper texture background.

### 2.10 Scanner HUD (`scanner-hud`, asset+proc)
- **Looks like:** Real footage seen through an instrument: reticles, tracking boxes, readouts, tick rulers, waveform strips, a sweeping scan line; numbers update live as the narration states them.
- **Fits:** tech, body, sport, space, animals, physics. Moods: precise, tense, futuristic. Font categories: mono, wide extended, condensed display.
- **How we build it free:** Vector UI drawn per frame (thin strokes, corner brackets), boxes keyframed to subject (or optical-flow tracked with cv2), digits from a mono font with roll.

### 2.11 Living photograph (`depth-parallax-location`, depth)
- **Looks like:** A single real location photo becomes a slow 2.5D shot: foreground separates, camera pushes in or orbits slightly, natural light untouched; type sits in the depth between layers (behind the subject, in front of the sky).
- **Fits:** history, travel, nature, sport, culture. Moods: calm, epic, nostalgic. Font categories: editorial serif, didone, condensed display, geometric sans.
- **How we build it free:** Depth map + layered inpainting (cv2.inpaint for disocclusions), text inserted at a depth plane using the subject mask as occluder.

### 2.12 Simulation sandbox (`sim-sandbox`, proc)
- **Looks like:** A clean physics sandbox: rigid bodies and springs actually simulated (stacking, toppling, load sharing), force arrows scaled to real values, slow-motion and freeze-frames with measurements.
- **Fits:** physics, engineering, sport, body. Moods: precise, curious, playful. Font categories: mono, geometric sans, grotesk, slab.
- **How we build it free:** Small numpy verlet/spring solver, results drawn as shapes; vectors and labels from solver output so numbers are real; ground plane as a horizon gradient.

### 2.13 Faceted low-poly world (`lowpoly-terrain`, proc)
- **Looks like:** A faceted, triangulated landscape or object (Delaunay mesh) with flat-shaded facets lit by one direction; characters as simple faceted figures; camera glides across. Not flat pictograms.
- **Fits:** nature, space, geography, animals, history. Moods: calm, playful, epic. Font categories: geometric sans, rounded, wide extended.
- **How we build it free:** scipy.spatial.Delaunay on jittered points, heightfield, Lambert shading per facet from palette ramp; figures as triangulated silhouettes.

### 2.14 Cosmic scale (`cosmic-scale`, asset+proc)
- **Looks like:** Zoom-out/zoom-in through orders of magnitude: real NASA/ESA imagery and a procedural starfield; scale bars with powers of ten; objects compared side by side at true size.
- **Fits:** space, scale, physics, nature. Moods: epic, awe, calm. Font categories: wide extended, editorial serif, mono, geometric sans.
- **How we build it free:** NASA (public domain) / ESA (CC BY 4.0, credit) imagery, procedural stars with depth parallax, log-scale zoom with continuous scale bar.

### 2.15 Telestrator on footage (`telestrator`, asset+proc)
- **Looks like:** Real action footage paused and drawn on like a sports breakdown: marker circles, arrows, freeze-frame spotlights (a mask, not a grade), replay scrub with speed ramps.
- **Fits:** sport, body, animals, physics, dance. Moods: energetic, analytical, punchy. Font categories: handwritten/marker, condensed display, grotesk.
- **How we build it free:** Freeze via frame hold, strokes drawn with noise-jittered width, arrows with hand wobble, speed ramp with frame blending (cv2.addWeighted).

### 2.16 Split-screen lab (`split-lab`, mix)
- **Looks like:** The frame divides into 2-4 live panels that compare (then vs now, small vs big, right vs wrong); dividers slide, panels swap, one expands to full frame on the punchline.
- **Fits:** any, comparison, sport, health, history. Moods: analytical, punchy, calm. Font categories: grotesk, condensed display, mono, slab.
- **How we build it free:** Panel layout engine with animated rects (each panel renders its own sub-world), rounded masks, gutter in palette shade.

### 2.17 Silhouette sky (`silhouette-sky`, asset+proc)
- **Looks like:** Figures and structures as crisp silhouettes against a real dawn/dusk sky plate (natural light), with long shadow shapes and minimal type; poetic, calm.
- **Fits:** history, sport, nature, culture, human body. Moods: calm, poetic, epic. Font categories: editorial serif, didone, geometric sans, wide extended.
- **How we build it free:** Real sky photo (CC0) + birefnet cutouts filled solid with the palette shade; rim highlight from mask edge; parallax layers.

### 2.18 Frosted glass panels (`glass-panels`, asset+proc)
- **Looks like:** Floating translucent rounded panels (frosted blur of whatever is behind, thin bright edge) carrying stats and diagrams over a real plate; panels slide in depth.
- **Fits:** tech, health, money, science. Moods: clean, futuristic, calm, luxury. Font categories: geometric sans, grotesk, mono.
- **How we build it free:** Region blur (cv2.GaussianBlur) under a rounded mask + 1px edge highlight + soft shadow; the blur is of the plate itself, not a colour grade.

## 3. Animation and transition devices

Timing at 30 fps. Transitions marked ★ can be a video's *signature transition* (the one used at the 2-3 biggest beat changes). Easing names map to standard Penner curves; add any missing ones to `engine/acro/anim.py`.

| id | Device | Kind | Duration | Easing | Suits worlds |
|---|---|---|---|---|---|
| `match-cut-shape` | Shape match cut ★ (Cut on a shared silhouette (pyramid triangle -> mountain -> chart peak).) | transition | 0.0 cut (+0.25 s settle) | cut, then easeOutCubic settle | any |
| `whip-pan-blur` | Whip pan ★ | transition | 0.25-0.35 s | easeInExpo out / easeOutExpo in, directional blur 40-80 px peak | depth-parallax-location, telestrator, archive-projector, cutout-collage |
| `iris-mask` | Iris / lens wipe ★ | transition | 0.45-0.6 s | easeInOutCubic | xray-cutaway, macro-tabletop, scanner-hud |
| `dolly-through-letter` | Fly through a letter counter ★ | transition | 0.6-0.8 s | easeInQuart into counter, easeOutQuint out | kinetic-type-stage |
| `zoom-through-object` | Push into object (macro to micro) ★ | transition | 0.7-1.0 s | easeInOutQuint on log scale | cosmic-scale, macro-tabletop, xray-cutaway |
| `panel-split` | Frame splits into panels ★ | transition | 0.4-0.5 s | easeOutBack (overshoot 1.06) | split-lab |
| `slide-stack` | Card slide stack ★ | transition | 0.35-0.45 s | easeOutQuint, next card enters 0.08 s before old exits | glass-panels, cutout-collage, split-lab |
| `map-flyto` | Map fly-to ★ | transition | 1.0-1.6 s | easeInOutSine with zoom-out/zoom-in arc | moving-map, lowpoly-terrain |
| `iso-rotate` | Diorama quarter-turn ★ | transition | 0.6-0.8 s | easeInOutCubic | isometric-diorama |
| `ink-line-wipe` | Line-draw wipe ★ | transition | 0.5-0.7 s | linear stroke speed, easeOut on fill | schematic-overlay, telestrator |
| `scanline-sweep` | Scan-line reveal ★ | transition | 0.5-0.8 s | linear sweep, 0.1 s glow tail | scanner-hud, xray-cutaway |
| `film-gate-slip` | Frame slip (projector) ★ | transition | 0.2-0.3 s | step 2 frames + easeOutCubic | archive-projector |
| `depth-rack` | Rack-focus transition ★ | transition | 0.5-0.8 s | easeInOutSine on blur radius | macro-tabletop, depth-parallax-location |
| `silhouette-pass` | Foreground wipe (silhouette passes camera) ★ | transition | 0.3-0.45 s | linear move, motion blur | silhouette-sky, depth-parallax-location, cutout-collage |
| `sim-freeze-cut` | Freeze-frame cut to diagram ★ | transition | 0.15 s flash-free hold + 0.3 s draw | hold, then easeOutCubic | sim-sandbox, telestrator, schematic-overlay |
| `mosaic-resolve` | Tile mosaic resolve ★ | transition | 0.5-0.7 s | per-tile stagger 15-25 ms, easeOutCubic | data-field, lowpoly-terrain, isometric-diorama |
| `word-stack-build` | Word-stack build (words form the subject) | type | 0.08-0.12 s per word | easeOutBack 1.1 | kinetic-type-stage |
| `mask-slide-reveal` | Masked slide-up per line | type | 0.3-0.4 s/line, 60 ms stagger | easeOutQuint | any |
| `variable-weight-breath` | Variable-axis weight/width pulse on stress word (Uses wght/wdth axes in fonts.json) | type | 0.25 s up, 0.4 s down | easeOutSine | kinetic-type-stage, data-field |
| `type-on-mono` | Mono type-on with caret | type | 25-35 ms/char | linear, caret blink 0.5 s | scanner-hud, schematic-overlay, glass-panels |
| `handwritten-annotate` | Handwritten note writes itself | type | 0.5-0.9 s | stroke-order wipe, linear | telestrator, cutout-collage, schematic-overlay |
| `karaoke-caption` | Word-time captions (spoken word highlight) (Vary caption position/case/box per look, never one fixed caption style.) | type | per word from whisper times | 0.06 s colour snap | any |
| `counter-roll` | Rolling counter | data | 0.6-1.2 s | easeOutExpo, digits slot-masked | data-field, scanner-hud, glass-panels |
| `bar-to-scale` | Bar rises to true scale vs reference | data | 0.6-0.9 s | easeOutBack 1.04 | data-field, split-lab |
| `unit-grid-fill` | Unit grid fills (1 icon = N) | data | 0.8-1.5 s | stagger 8-15 ms/unit | data-field, isometric-diorama |
| `force-vector-grow` | Force arrows grow to magnitude | diagram | 0.35-0.5 s | easeOutCubic | schematic-overlay, sim-sandbox, telestrator, xray-cutaway |
| `leader-label` | Leader-line callout | diagram | 0.25 s line + 0.2 s label | easeOutQuad | macro-tabletop, schematic-overlay, xray-cutaway, scanner-hud |
| `exploded-view` | Exploded view (parts separate on an axis) | diagram | 0.8-1.2 s | easeInOutCubic, 40 ms stagger | isometric-diorama, xray-cutaway, schematic-overlay |
| `tracking-box` | Tracking box locks on | diagram | 0.3 s acquire | easeOutBack + 2 frame jitter | scanner-hud, telestrator |
| `path-draw` | Path/route draws with travelling dot | diagram | 1-2 s | easeInOutSine | moving-map, schematic-overlay, lowpoly-terrain |
| `parallax-push` | 2.5D parallax push-in | camera | 2-4 s (whole shot) | easeInOutSine | depth-parallax-location, macro-tabletop, silhouette-sky, cutout-collage |
| `orbit-turntable` | Pseudo-orbit (layer shear + parallax) | camera | 2-3 s | linear with soft ends | isometric-diorama, macro-tabletop, lowpoly-terrain |
| `speed-ramp` | Speed ramp into freeze | camera | 0.4 s ramp | easeInCubic to 0.1x | telestrator, archive-projector, sim-sandbox |
| `log-zoom` | Powers-of-ten zoom | camera | 1.5-3 s | exponential (constant perceived speed) | cosmic-scale, data-field |
| `step-time-wobble` | Stop-motion step time (on twos/threes) | camera | hold 2-3 frames | none (quantised), ±1.5° wobble | cutout-collage |
| `sticker-pop` | Sticker pop with outline | type | 0.2 s | easeOutBack 1.3 | cutout-collage, kinetic-type-stage |
| `glass-float` | Panels float on depth (z-drift) | camera | continuous, 0.5-1 px/frame | sine drift | glass-panels |

General timing rules: entrances 0.25-0.45 s easeOut, exits 0.15-0.25 s easeIn (exits faster than entrances); stagger 40-80 ms per line or 15-25 ms per tile; one moving hero element per beat, at most 2-3 layers moving at once; hold a finished state ≥0.6 s before the next change so it can be read.

## 4. Palette recipes

Palette = graphics and typography only. Plates keep natural light: no grade, no tint, no LUT. Roles: **field** (flat colour for type-only frames and panel fills, never a paper texture), **ink** (main type), **accent** (key word, key shape), **accent2** (secondary data/labels), **shade** (panels, strokes, shadows). Text over a plate always sits on a shade panel or gets a 2-4 px shade stroke. Contrast ratios are WCAG; where accent-on-field < 4.5, use accent for shapes/large display only.

| id | field | ink | accent | accent2 | shade | mood | ink/field | accent/field |
|---|---|---|---|---|---|---|---|---|
| `glacier-signal` | #0f1e2b | #eaf4f7 | #5ed3f3 | #f6c453 | #1f3a4d | calm, precise, scientific | 15.1 | 9.7 |
| `ochre-ink` | #1d1a16 | #f3ead8 | #d99a2b | #6f8f72 | #3a3128 | warm, documentary, archival | 14.5 | 7.1 |
| `lagoon-coral` | #063b45 | #fff7ec | #ff8a65 | #3fd0b6 | #0c5563 | playful, summer, friendly | 11.5 | 5.3 |
| `moss-citrine` | #17231a | #f1f3e6 | #c9e04a | #8bb29a | #2d4232 | nature, calm, organic | 14.5 | 11.0 |
| `ultramarine-lime` | #1b1fb8 | #f7f7f2 | #c6ff3d | #ff9ad5 | #0d1070 | energetic, sport, loud | 10.1 | 9.2 |
| `graphite-saffron` | #1c1d1f | #e9e7e2 | #ffb000 | #8fa3b8 | #34363a | serious, engineering, precise | 13.7 | 9.2 |
| `plum-apricot` | #2a1530 | #fbeee4 | #ffb38a | #b48ef0 | #45264f | warm, luxury, story | 14.8 | 9.7 |
| `cobalt-chalk` | #0b2a6f | #f4f6fb | #7fb2ff | #ffd27a | #163c8c | clean, scientific, calm | 12.3 | 6.2 |
| `pine-copper` | #0f2621 | #efe9df | #d1834a | #9cc7b4 | #1d3d35 | documentary, outdoor, serious | 13.2 | 5.3 |
| `sand-teal` | #e8dcc6 | #1d2b2a | #0f8b8d | #c4693b | #b9a888 | calm, travel, geography | 10.8 | 3.0 |
| `violet-mint-hud` | #120d24 | #eef0ff | #7cf2c8 | #a78bfa | #271d48 | futuristic, tech, tense | 16.7 | 13.9 |
| `mustard-navy` | #14213d | #fdf6e3 | #f2b632 | #e8846b | #23365e | retro, vintage science, friendly | 14.8 | 8.8 |
| `bubblegum-ink` | #ffd6e7 | #1a1530 | #5b3cf5 | #00b8a9 | #f2a9c6 | playful, quirky, kids | 13.4 | 4.7 |
| `slate-amber-mono` | #232a31 | #f2f4f5 | #ffc857 | #59c3c3 | #38434d | analytical, data, neutral | 13.2 | 9.4 |
| `espresso-cream` | #24170f | #f5ecdf | #e5c07b | #b9775a | #3b2a1f | luxury, calm, editorial | 14.9 | 10.1 |
| `arctic-orange` | #eef3f6 | #0e1b26 | #ff7a1a | #2a6fdb | #c7d3dc | sport, clean, energetic | 15.6 | 2.3 |
| `forest-neon` | #08140f | #e6f5ec | #39ff88 | #ffe66d | #123526 | tense, nocturnal, mysterious | 16.7 | 14.2 |
| `dusk-peach` | #1f2140 | #fff1e6 | #ffb4a2 | #9ad1d4 | #33365e | poetic, calm, epic | 14.1 | 9.1 |
| `olive-sky` | #2b2d1f | #f0eee4 | #9fd3ff | #d9b44a | #44472f | documentary, history, calm | 12.1 | 8.8 |
| `cyan-magenta-print` | #101018 | #ffffff | #00c2ff | #ff3fa4 | #24243a | loud, pop, energetic | 18.9 | 9.2 |
| `clay-sage` | #efe4d6 | #2a2420 | #b8643c | #6f8f7a | #d6c5b0 | warm, human, calm | 12.2 | 3.4 |
| `ink-gold-lux` | #0c0c0f | #f2efe8 | #d4af37 | #7d8590 | #1e1e24 | luxury, dramatic, museum | 17.0 | 9.3 |
| `teal-tangerine-sim` | #0e2f33 | #f3fbfa | #ffa62b | #4bd6c4 | #174a50 | precise, playful, physics | 13.6 | 7.3 |
| `lavender-forest` | #e9e4f5 | #1f2a24 | #3f6f4f | #7a5cc7 | #cfc6e6 | gentle, bookish, calm | 11.9 | 4.7 |

## 5. Selection algorithm

Input: topic text, 1-3 mood words, the variety log (one entry per published video, newest last).

1. **Tag the topic** with keyword lists (physics, body, sport, engineering, history, geography, space, scale, money, animals, food, nature, tech, culture; else `any`). Expand moods with synonyms (nostalgic → archival/vintage, precise → technical/scientific, ...).
2. **Worlds.** Score every world: 2 × topic overlap (max 3) + 3 × mood overlap + 1.5 × synonym overlap, −3 for each of the last 5 videos that used it as primary, −1.5 for each of the last 3 that used it at all, + random jitter (0-2.5). Primary = best world that is **not the previous video's primary (hard)**. Add supporting worlds by score until a random target of 3-6 is reached, never more than 2 worlds of the same build kind (spread of procedural / real asset / depth).
3. **Fonts.** Candidates = tested pairings where **neither family appears in the last 5 videos (hard)** and the display face **differs from the previous video's (hard)**, banned families excluded. Score: +3 if the display category is one the primary world lists, +1 if the text category is in any chosen world, +1.2 per mood word matching font tags/pairing mood, −1.5 if the display category equals the previous video's, + jitter. Take the best.
4. **Palette.** Candidates ≠ previous palette (hard). Score: 2 × mood overlap, −2.5 per use in the last 6 videos, + up to 3 for accent hue distance from the previous video's accent (90° = full bonus), + jitter.
5. **Devices.** Transitions whose worlds intersect the chosen worlds. Signature transition ≠ previous (hard), −3 per use in the last 5, +2 if it belongs to the primary world. Add 1-2 supporting transitions. Then 4-6 in-shot devices from the chosen worlds, preferring ones the previous video did not use (at most 2 shared).
6. **Captions vary too:** position (lower-third / upper-third / centre-word / beside-subject), case, box style and reveal are each drawn ≠ the previous video's value. A fixed caption style is one of the strongest template tells.
7. **Fingerprint check.** Fingerprint = set of primary world, worlds, display, text, palette, signature, devices. Resample (up to 60 tries) until Jaccard similarity with each of the last 5 entries < 0.34; keep the least similar if none passes.
8. **Write the log entry** and emit an engine style (`engine_style` block: palette ink/accent/hot/field/shade, fonts hook/title/label as fontlib ids, finish all 0: no grain/vignette/glow defaults).

Usage: `python3 select_look.py --topic "..." --mood curious,playful --slug my-video --out jobs/my-video/look.json` (add `--dry-run` to preview without logging). The real log is `design/variety_log.json` (not created yet); `human_pyramid_examples.json` is a scratch log used for the examples below.

**Engine integration still to do** (not done here, nothing committed): copy `fontlib/` into `assets/fonts/lib/` (or fetch it in CI), teach `engine/acro/text.py` to resolve font ids through `fontlib.load_font`, add the palette roles field/shade, and implement the worlds/devices that `features` reports as not built yet.

## 6. Example: five looks for a curiosity Short on the physics of a human pyramid

Generated in sequence by `select_look.py` (seed 11, one mood pair each), so each obeys the variety rules against the ones before it. Preview: `/workspace/work/fontlib/design/human_pyramid_looks.png` (the '3.2×' number on the cards is placeholder text, not a checked fact).

**1. curious + precise**: IBM Plex Sans / IBM Plex Mono; palette `graphite-saffron` (#1c1d1f, #e9e7e2, #ffb000, #8fa3b8, #34363a); primary world xray-cutaway + schematic-overlay, sim-sandbox, scanner-hud; signature zoom-through-object (+ scanline-sweep); devices handwritten-annotate, type-on-mono, path-draw, leader-label, tracking-box, speed-ramp; captions lower-third, lower, solid-shade, type-on.

**2. playful + energetic**: Caveat Brush / Bebas Neue; palette `cyan-magenta-print` (#101018, #ffffff, #00c2ff, #ff3fa4, #24243a); primary world cutout-collage + kinetic-type-stage, telestrator, isometric-diorama; signature silhouette-pass (+ slide-stack, whip-pan-blur); devices unit-grid-fill, force-vector-grow, sticker-pop, exploded-view; captions beside-subject, upper, accent-underline, word-pop.

**3. calm + epic**: Gloock / Urbanist; palette `dusk-peach` (#1f2140, #fff1e6, #ffb4a2, #9ad1d4, #33365e); primary world silhouette-sky + depth-parallax-location, cosmic-scale, moving-map; signature map-flyto (+ whip-pan-blur); devices log-zoom, parallax-push, path-draw, karaoke-caption, mask-slide-reveal; captions upper-third, sentence, none, type-on.

**4. analytical + punchy**: Alfa Slab One / Barlow Condensed; palette `ultramarine-lime` (#1b1fb8, #f7f7f2, #c6ff3d, #ff9ad5, #0d1070); primary world telestrator + split-lab, data-field, kinetic-type-stage; signature whip-pan-blur (+ sim-freeze-cut); devices counter-roll, speed-ramp, force-vector-grow, variable-weight-breath, sticker-pop, tracking-box; captions beside-subject, upper, outline, word-pop.

**5. nostalgic + documentary**: League Gothic / Newsreader; palette `olive-sky` (#2b2d1f, #f0eee4, #9fd3ff, #d9b44a, #44472f); primary world archive-projector + depth-parallax-location, schematic-overlay, scanner-hud; signature film-gate-slip (+ ink-line-wipe); devices handwritten-annotate, exploded-view, parallax-push, path-draw; captions upper-third, sentence, solid-shade, type-on.
