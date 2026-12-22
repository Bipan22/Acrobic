// Graphics-lane capture on top of the vendored Lemo-Opuscar renderer (vendor/lemo/core/render/page.mjs, MIT).
// Adds what our farm needs: transparent PNG frames (omitBackground), arbitrary frame ranges (one shard = a few 6-frame
// blocks), sub-frame samples for real shutter motion blur (page says how many via window.BLUR(t)), skipping empty frames,
// and a layout dump (BOXES/TEXTS/HITS per frame) for the gates and the sound plan.
//   node frames.mjs --data gfx.json --out DIR --frames 0:120[,300:360] [--workers 2] [--fps 30] [--size 1080x1920]
//   node frames.mjs --data gfx.json --layout layout.json [--fps 30]
//   node frames.mjs --data gfx.json --film-only DIR      (just assemble the page folder, e.g. for readcheck.mjs)
import fs from 'fs'; import path from 'path'; import os from 'os'; import { fileURLToPath } from 'url';
import { openDemo, closeServer } from './vendor/lemo/core/render/page.mjs';
const HERE = path.dirname(fileURLToPath(import.meta.url)), REPO = path.resolve(HERE, '../..');
const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const FPS = +opt('--fps', 30), [W, H] = opt('--size', '1080x1920').split('x').map(Number), WK = +opt('--workers', 2);

export function makeFilm(dataPath, dir) {
  dir = dir || fs.mkdtempSync(path.join(os.tmpdir(), 'gfxfilm-'));
  fs.mkdirSync(path.join(dir, 'lib'), { recursive: true });
  const ln = (src, dst) => { try { fs.unlinkSync(dst); } catch {} fs.symlinkSync(src, dst); };
  ln(path.join(HERE, 'page/index.html'), path.join(dir, 'index.html'));
  ln(path.join(HERE, 'page/overlay.js'), path.join(dir, 'overlay.js'));
  ln(path.join(HERE, 'vendor/gsap'), path.join(dir, 'lib/gsap'));
  ln(path.join(HERE, 'vendor/d3'), path.join(dir, 'lib/d3'));
  ln(path.join(REPO, 'fonts/v2'), path.join(dir, 'fonts'));
  fs.copyFileSync(dataPath, path.join(dir, 'data.json'));
  return dir;
}

const data = opt('--data'); if (!data) { console.error('need --data gfx.json'); process.exit(2); }
if (args.includes('--film-only')) { console.log(makeFilm(data, opt('--film-only'))); process.exit(0); }
const film = makeFilm(data);

if (args.includes('--layout')) {
  const { browser, page } = await openDemo(film, { w: W, h: H, gl: false });
  const res = await page.evaluate(({ FPS }) => {
    const N = Math.round(window.DUR * FPS), frames = [];
    for (let f = 0; f < N; f++) { const t = f / FPS; window.render(t); frames.push({ f, boxes: window.BOXES(t), texts: window.TEXTS(t), empty: window.EMPTY(t), blur: window.BLUR(t) }); }
    return { fps: FPS, dur: window.DUR, frames, hits: window.HITS() };
  }, { FPS });
  fs.writeFileSync(opt('--layout'), JSON.stringify(res));
  console.log('layout', res.frames.length, 'frames,', res.hits.length, 'events');
  await browser.close(); closeServer(); process.exit(0);
}

const OUT = opt('--out'); fs.mkdirSync(OUT, { recursive: true });
const want = [];
for (const r of opt('--frames', '').split(',').filter(Boolean)) { const [a, b] = r.split(':').map(Number); for (let f = a; f < b; f++) want.push(f); }
const per = Math.ceil(want.length / WK), t0 = Date.now(), index = {};
await Promise.all([...Array(WK)].map(async (_, w) => {
  const mine = want.slice(w * per, (w + 1) * per); if (!mine.length) return;
  const { browser, page } = await openDemo(film, { w: W, h: H });
  for (const f of mine) {
    const t = f / FPS;
    const info = await page.evaluate(t => ({ empty: window.EMPTY(t), blur: window.BLUR(t) }), t);
    if (info.empty) { index[f] = { empty: true }; continue; }
    const n = Math.max(1, Math.min(16, info.blur | 0));
    for (let k = 0; k < n; k++) {
      const ts = n === 1 ? t : t + ((k + 0.5) / n - 0.5) * (0.5 / FPS);   // 180-degree shutter
      await page.evaluate(ts => window.render(ts), ts);
      const name = n === 1 ? `g_${String(f).padStart(5, '0')}.png` : `g_${String(f).padStart(5, '0')}_s${String(k).padStart(2, '0')}.png`;
      await page.screenshot({ path: path.join(OUT, name), type: 'png', omitBackground: true });
    }
    index[f] = { empty: false, samples: n };
  }
  await browser.close();
}));
fs.writeFileSync(path.join(OUT, 'gfx_index.json'), JSON.stringify(index));
console.log(`gfx ${want.length} frames (${Object.values(index).filter(x => !x.empty).length} drawn) in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
closeServer(); process.exit(0);
