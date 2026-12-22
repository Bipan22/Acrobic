// Acrobic engine v2 - graphics lane (transparent overlay over real footage).
// Data: /@film/data.json written by engine/timeline.py: {w,h,fps,dur,safe:{x0,y0,x1,y1},avoid:[{t0,t1,x0,y0,x1,y1}],
//        events:[{id,type,t0,t1,...device fields}]}. Every device is a paused GSAP timeline seeked by render(t):
//        deterministic, any frame renders alone (Lemo page contract). No paper, no white/yellow cards, no grade.
// Recipes ported from video-shotcraft (Apache-2.0) as numbers: easing set (Polish.tsx), per-line mask rise,
// highlight wipe before the punch word lands, uneven stagger 1-(1-i/n)^1.5, hold >= 1 s after key info.
(async function () {
  const D = await (await fetch('/@film/data.json')).json();
  const W = D.w || 1080, H = D.h || 1920, SAFE = D.safe;
  const C = Object.assign({ ink: '#F4F4F1', red: '#E8322B', dim: 'rgba(244,244,241,.78)', scrim: 'rgba(6,8,12,', font: 'Archivo',
                            mono: 'Plex Mono' }, D.palette || {});
  document.documentElement.style.setProperty('--ink', C.ink);
  gsap.registerPlugin(CustomEase);
  gsap.ticker.lagSmoothing(0);
  // shotcraft Polish.tsx easing set (cubic-bezier numbers)
  const E = {
    snappy: CustomEase.create('snappy', '0.16,1,0.3,1'), out: CustomEase.create('out', '0.22,1,0.36,1'),
    smooth: CustomEase.create('smooth', '0.65,0,0.35,1'), swift: CustomEase.create('swift', '0.4,0,0.2,1'),
    exit: CustomEase.create('exit', '0.7,0,0.84,0'), anticip: CustomEase.create('anticip', '0.5,-0.32,0.25,1'),
    over: CustomEase.create('over', '0.34,1.45,0.64,1'),
  };
  const stage = document.getElementById('stage');
  const el = (tag, cls, css, parent) => { const e = document.createElement(tag); if (cls) e.className = cls; if (css) Object.assign(e.style, css); (parent || stage).appendChild(e); return e; };
  const stagger = (i, n, span) => n <= 1 ? 0 : span * (1 - Math.pow(1 - i / (n - 1), 1.5));   // uneven, physical
  const px = v => v + 'px';
  const DEV = {};

  // ---------------------------------------------------------------- kinetic headline (top-left by default)
  DEV.headline = (ev, root) => {
    const x = ev.x ?? 64, y = ev.y ?? 214, size = ev.size ?? 100, maxW = (ev.max_w ?? (SAFE.x1 - x));
    const scr = ev.scrim === false ? null : el('div', 'abs', { left: 0, top: 0, width: px(W), height: px(ev.scrim_h ?? 760),
      background: `linear-gradient(180deg, ${C.scrim}.62) 0%, ${C.scrim}.38) 45%, ${C.scrim}0) 100%)`, opacity: 0 }, root);
    const box = el('div', 'abs', { left: px(x), top: px(y), width: px(maxW) }, root);
    let kick = null;
    if (ev.kicker) {
      const kc = el('div', 'clip', { marginBottom: '16px', height: '46px' }, box);
      kick = el('div', 'mono txt shadow line', { fontSize: '34px', lineHeight: '46px', color: C.dim, whiteSpace: 'nowrap' }, kc);
      const sq = el('span', '', { display: 'inline-block', width: '14px', height: '14px', background: C.red, marginRight: '14px', verticalAlign: '2px' }, kick);
      kick.appendChild(document.createTextNode(ev.kicker));
    }
    const lines = [], bars = [];
    for (const L of ev.lines) {
      const c = el('div', 'clip', { paddingTop: px(size * 0.06), marginTop: px(-size * 0.06), paddingRight: '24px' }, box);
      const ln = el('div', 'line txt shadow', { fontFamily: `'${C.font}'`, fontWeight: 800, fontStretch: (ev.stretch ?? 78) + '%',
        fontSize: px(size), lineHeight: (ev.leading ?? 0.94), textTransform: 'uppercase', letterSpacing: '-0.005em', whiteSpace: 'nowrap', color: C.ink }, c);
      for (const [wi, w] of L.split(/(\s+)/).entries()) {
        if (!w) continue;
        const sp = el('span', 'word', {}, ln); sp.textContent = w;
        if (ev.focal && w.replace(/[^\w']/g, '').toUpperCase() === ev.focal.toUpperCase()) {
          const b = el('span', 'hl-bar', { background: C.red, transform: 'scaleX(0)' }, sp); bars.push(b);
          sp.style.zIndex = 1; sp.style.isolation = 'isolate';
        }
      }
      lines.push(ln);
    }
    const tl = gsap.timeline({ paused: true });
    const dur = ev.t1 - ev.t0, n = lines.length;
    if (scr) tl.to(scr, { opacity: 1, duration: 0.45, ease: E.out }, 0);
    if (kick) tl.fromTo(kick, { yPercent: 110 }, { yPercent: 0, duration: 0.55, ease: E.snappy }, 0.02);
    lines.forEach((ln, i) => tl.fromTo(ln, { yPercent: 112 }, { yPercent: 0, duration: 0.72, ease: E.snappy }, 0.08 + stagger(i, n, 0.12 * n)));
    const land = 0.08 + stagger(n - 1, n, 0.12 * n) + 0.5;
    bars.forEach((b, i) => tl.fromTo(b, { scaleX: 0 }, { scaleX: 1, duration: 0.42, ease: E.smooth }, land - 0.18 + i * 0.08));
    bars.forEach(b => tl.fromTo(b, { scaleY: 1 }, { scaleY: 1.06, duration: 0.09, yoyo: true, repeat: 1, ease: E.swift }, land + 0.24));
    const out = dur - 0.38;
    lines.forEach((ln, i) => tl.to(ln, { yPercent: -112, duration: 0.34, ease: E.exit }, out + i * 0.035));
    if (kick) tl.to(kick, { yPercent: -110, duration: 0.3, ease: E.exit }, out);
    if (scr) tl.to(scr, { opacity: 0, duration: 0.35, ease: E.swift }, out + 0.03);
    const text = [ev.kicker, ...ev.lines].filter(Boolean).join(' ');
    return { tl, read: [{ id: ev.id, text, el: box, from: land + 0.2, to: out }], boxes: () => [box], hit: land - 0.18 };
  };

  // ---------------------------------------------------------------- mid-action cold-open slam (already moving at frame 0)
  DEV.slam = (ev, root) => {
    const size = ev.size ?? 196, y = ev.y ?? 760;
    const scr = el('div', 'abs', { left: 0, top: px(y - 260), width: px(W), height: px(size + 560), opacity: 0,
      background: `radial-gradient(ellipse 70% 50% at 45% 50%, ${C.scrim}.55) 0%, ${C.scrim}.25) 55%, ${C.scrim}0) 100%)` }, root);
    const box = el('div', 'abs', { left: px(ev.x ?? 64), top: px(y), width: px((SAFE.x1 - (ev.x ?? 64))) }, root);
    let kick = null;
    if (ev.kicker) {
      const kc = el('div', 'clip', { height: '48px', marginBottom: '6px' }, box);
      kick = el('div', 'mono txt shadow line', { fontSize: '34px', lineHeight: '48px', color: C.ink, whiteSpace: 'nowrap' }, kc);
      kick.textContent = ev.kicker;
    }
    const wrap = el('div', '', { position: 'relative', display: 'inline-block', transformOrigin: '30% 60%' }, box);
    const big = el('div', 'txt shadow', { fontFamily: "'Anton'", fontSize: px(size), lineHeight: 0.98, letterSpacing: '0.005em', color: C.ink, whiteSpace: 'nowrap', textTransform: 'uppercase' }, wrap);
    big.textContent = ev.text;
    const bar = el('div', '', { height: '14px', background: C.red, transformOrigin: '0 50%', marginTop: '8px', width: '100%' }, wrap);
    const tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0, land = ev.land ?? 0.3;
    tl.fromTo(scr, { opacity: 0 }, { opacity: 1, duration: 0.25, ease: E.out }, 0);
    tl.fromTo(wrap, { scale: 1.55, x: -40, y: -70, opacity: 0 }, { scale: 1, x: 0, y: 0, opacity: 1, duration: land, ease: 'power4.in' }, 0);
    tl.to(wrap, { scale: 1.025, duration: 0.07, yoyo: true, repeat: 1, ease: E.swift }, land);
    tl.fromTo(bar, { scaleX: 0 }, { scaleX: 1, duration: 0.32, ease: E.snappy }, land + 0.02);
    if (kick) tl.fromTo(kick, { yPercent: 110 }, { yPercent: 0, duration: 0.45, ease: E.snappy }, land + 0.1);
    const out = dur - 0.32;
    tl.to(wrap, { yPercent: -18, opacity: 0, duration: 0.3, ease: E.exit }, out);
    if (kick) tl.to(kick, { yPercent: -110, duration: 0.25, ease: E.exit }, out);
    tl.to(scr, { opacity: 0, duration: 0.3, ease: E.swift }, out + 0.02);
    const text = [ev.kicker, ev.text].filter(Boolean).join(' ');
    // real sub-frame motion blur while it flies in (frames.mjs averages the samples): 10 samples during the fly-in
    return { tl, read: [{ id: ev.id, text, el: box, from: land + 0.1, to: out }], boxes: () => [box], hit: land,
             blur: lt => (lt > -0.05 && lt < land + 0.02) ? 10 : (lt > out && lt < out + 0.3 ? 6 : 0) };
  };

  // ---------------------------------------------------------------- name / date label (lower left, above the UI zone)
  DEV.label = (ev, root) => {
    const x = ev.x ?? 64, y = ev.y ?? 1262;
    const scr = el('div', 'abs', { left: 0, top: px(y - 50), width: px(820), height: px(220), opacity: 0,
      background: `linear-gradient(90deg, ${C.scrim}.6) 0%, ${C.scrim}.35) 55%, ${C.scrim}0) 100%)` }, root);
    const box = el('div', 'abs', { left: px(x + 26), top: px(y) }, root);
    const tick = el('div', 'abs', { left: px(x), top: px(y + 6), width: '8px', height: '112px', background: C.red, transformOrigin: '50% 0' }, root);
    const c1 = el('div', 'clip', {}, box);
    const name = el('div', 'line txt shadow', { fontFamily: `'${C.font}'`, fontWeight: 800, fontStretch: '82%', fontSize: px(ev.size ?? 64), lineHeight: 1.0, textTransform: 'uppercase', whiteSpace: 'nowrap' }, c1);
    name.textContent = ev.name;
    const c2 = el('div', 'clip', { marginTop: '10px' }, box);
    const meta = el('div', 'line mono txt shadow', { fontSize: '32px', lineHeight: '42px', color: C.dim, whiteSpace: 'nowrap' }, c2);
    meta.textContent = ev.meta || '';
    const tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0;
    tl.to(scr, { opacity: 1, duration: 0.4, ease: E.out }, 0);
    tl.fromTo(tick, { scaleY: 0 }, { scaleY: 1, duration: 0.42, ease: E.snappy }, 0);
    tl.fromTo(name, { yPercent: 105 }, { yPercent: 0, duration: 0.6, ease: E.snappy }, 0.08);
    tl.fromTo(meta, { yPercent: 105 }, { yPercent: 0, duration: 0.55, ease: E.snappy }, 0.2);
    const out = dur - 0.32;
    tl.to([name, meta], { yPercent: -105, duration: 0.3, ease: E.exit, stagger: 0.04 }, out);
    tl.to(tick, { scaleY: 0, transformOrigin: '50% 100%', duration: 0.28, ease: E.exit }, out + 0.02);
    tl.to(scr, { opacity: 0, duration: 0.3 }, out + 0.02);
    return { tl, read: [{ id: ev.id, text: ev.name + ' ' + (ev.meta || ''), el: box, from: 0.7, to: out }], boxes: () => [box], hit: 0.05 };
  };

  // ---------------------------------------------------------------- lower-third
  DEV.lowerthird = (ev, root) => {
    const x = ev.x ?? 64, y = ev.y ?? 1290, w = ev.w ?? 760;
    const card = el('div', 'abs', { left: px(x), top: px(y), width: px(w), padding: '22px 28px 24px', boxSizing: 'border-box',
      background: `${C.scrim}.62)`, borderLeft: `8px solid ${C.red}`, transformOrigin: '0 50%' }, root);
    const c1 = el('div', 'clip', {}, card);
    const t = el('div', 'line txt', { fontFamily: `'${C.font}'`, fontWeight: 750, fontStretch: '86%', fontSize: px(ev.size ?? 48), lineHeight: 1.05, textTransform: 'uppercase' }, c1);
    t.textContent = ev.title;
    const c2 = el('div', 'clip', { marginTop: '8px' }, card);
    const s = el('div', 'line mono txt', { fontSize: '32px', lineHeight: '42px', color: C.dim }, c2); s.textContent = ev.sub || '';
    const tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0;
    tl.fromTo(card, { clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0% 0 0)', duration: 0.5, ease: E.smooth }, 0);
    tl.fromTo([t, s], { yPercent: 105 }, { yPercent: 0, duration: 0.55, ease: E.snappy, stagger: 0.08 }, 0.18);
    const out = dur - 0.34;
    tl.to(card, { clipPath: 'inset(0 0 0 100%)', duration: 0.32, ease: E.exit }, out);
    return { tl, read: [{ id: ev.id, text: ev.title + ' ' + (ev.sub || ''), el: card, from: 0.75, to: out }], boxes: () => [card], hit: 0.02 };
  };

  // ---------------------------------------------------------------- timeline bar (praised; cleaner)
  DEV.timeline = (ev, root) => {
    const x0 = ev.x0 ?? 80, x1 = ev.x1 ?? 900, y = ev.y ?? 1330, items = ev.items, n = items.length, act = ev.active ?? n - 1;
    const scr = el('div', 'abs', { left: 0, top: px(y - 150), width: px(W), height: px(300), opacity: 0,
      background: `linear-gradient(0deg, ${C.scrim}0) 0%, ${C.scrim}.5) 50%, ${C.scrim}0) 100%)` }, root);
    const base = el('div', 'abs', { left: px(x0), top: px(y - 2), width: px(x1 - x0), height: '4px', background: 'rgba(244,244,241,.45)', transformOrigin: '0 50%' }, root);
    const prog = el('div', 'abs', { left: px(x0), top: px(y - 3), width: px(x1 - x0), height: '6px', background: C.red, transformOrigin: '0 50%' }, root);
    const xs = items.map((_, i) => n === 1 ? (x0 + x1) / 2 : x0 + 40 + i * (x1 - x0 - 80) / (n - 1));
    const nodes = [], labs = [], tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0;
    const boxesEls = [];
    items.forEach((it, i) => {
      const on = i <= act;
      const d = el('div', 'abs', { left: px(xs[i] - 13), top: px(y - 13), width: '26px', height: '26px', borderRadius: '50%', boxSizing: 'border-box',
        background: i === act ? C.red : 'rgba(10,12,16,.9)', border: `4px solid ${i === act ? C.ink : 'rgba(244,244,241,.85)'}` }, root);
      nodes.push(d);
      const lb = el('div', 'abs', { left: px(xs[i]), top: px(y - 92), transform: 'translateX(-50%)', textAlign: 'center' }, root);
      const c1 = el('div', 'clip', {}, lb);
      const yr = el('div', 'line txt shadow', { fontFamily: `'${C.font}'`, fontWeight: 800, fontStretch: '80%', fontSize: '54px', lineHeight: '62px', color: i === act ? C.ink : C.dim }, c1);
      yr.textContent = it.label;
      const sb = el('div', 'abs', { left: px(xs[i]), top: px(y + 30), transform: 'translateX(-50%)', textAlign: 'center' }, root);
      const c2 = el('div', 'clip', {}, sb);
      const st = el('div', 'line mono txt shadow', { fontSize: '30px', lineHeight: '40px', whiteSpace: 'nowrap', color: i === act ? C.ink : C.dim }, c2);
      st.textContent = it.sub || '';
      labs.push([yr, st]); boxesEls.push(lb, sb);
    });
    // keep every label inside the safe area: shift node centres inward by half the widest label of each end
    items.forEach((_, i) => {
      const half = Math.max(boxesEls[2 * i].offsetWidth, boxesEls[2 * i + 1].offsetWidth) / 2 + 6;
      const cx = Math.min(SAFE.x1 - half, Math.max(SAFE.x0 + half, xs[i]));
      if (cx !== xs[i]) { xs[i] = cx; nodes[i].style.left = px(cx - 13); boxesEls[2 * i].style.left = px(cx); boxesEls[2 * i + 1].style.left = px(cx); }
    });
    tl.to(scr, { opacity: 1, duration: 0.4 }, 0);
    tl.fromTo(base, { scaleX: 0 }, { scaleX: 1, duration: 0.7, ease: E.smooth }, 0.05);
    const tNode = i => 0.3 + i * 0.32;
    items.forEach((_, i) => {
      tl.fromTo(nodes[i], { scale: 0 }, { scale: 1, duration: 0.35, ease: E.over }, tNode(i));
      tl.fromTo(labs[i], { yPercent: 105 }, { yPercent: 0, duration: 0.5, ease: E.snappy, stagger: 0.06 }, tNode(i) + 0.04);
    });
    const px0 = xs[0], pxa = xs[act];
    tl.fromTo(prog, { scaleX: 0 }, { scaleX: (pxa - x0) / (x1 - x0), duration: 0.9, ease: E.smooth }, tNode(0) + 0.1);
    const out = dur - 0.36;
    tl.to([base, prog], { scaleX: 0, transformOrigin: '100% 50%', duration: 0.32, ease: E.exit }, out);
    tl.to(nodes, { scale: 0, duration: 0.25, ease: E.exit, stagger: 0.03 }, out);
    tl.to(labs.flat(), { yPercent: -105, duration: 0.28, ease: E.exit }, out);
    tl.to(scr, { opacity: 0, duration: 0.3 }, out + 0.05);
    const text = items.map(it => it.label + ' ' + (it.sub || '')).join(' ');
    return { tl, read: items.map((it, i) => ({ id: ev.id + '_' + i, text: it.label + ' ' + (it.sub || ''), el: boxesEls[2 * i], from: tNode(i) + 0.55, to: out })),
             boxes: () => boxesEls, hit: 0.05, ticks: items.map((_, i) => tNode(i)) };
  };

  // ---------------------------------------------------------------- counter
  DEV.counter = (ev, root) => {
    const size = ev.size ?? 230, y = ev.y ?? 980, x = ev.x ?? 64, dec = ev.decimals ?? 0, cnt = ev.count_dur ?? 1.1;
    const scr = el('div', 'abs', { left: 0, top: px(y - 200), width: px(W), height: px(size + 380), opacity: 0,
      background: `radial-gradient(ellipse 75% 50% at 35% 55%, ${C.scrim}.55) 0%, ${C.scrim}.2) 60%, ${C.scrim}0) 100%)` }, root);
    const box = el('div', 'abs', { left: px(x), top: px(y) }, root);
    const c0 = el('div', 'clip', { height: '48px', marginBottom: '4px' }, box);
    const lab = el('div', 'line mono txt shadow', { fontSize: '34px', lineHeight: '48px', color: C.dim, whiteSpace: 'nowrap' }, c0);
    lab.textContent = ev.label || '';
    const c1 = el('div', 'clip', { paddingRight: '10px' }, box);
    const num = el('div', 'line txt shadow', { fontFamily: `'${C.font}'`, fontWeight: 800, fontStretch: '75%', fontSize: px(size), lineHeight: 1.0,
      fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }, c1);
    const fmt = v => (ev.prefix || '') + v.toFixed(dec) + (ev.suffix || '');
    num.textContent = fmt(ev.to);   // layout with the final width
    const under = el('div', '', { height: '12px', background: C.red, transformOrigin: '0 50%', width: '100%', marginTop: '6px' }, box);
    const o = { v: ev.from ?? 0 }, tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0;
    tl.to(scr, { opacity: 1, duration: 0.35 }, 0);
    tl.fromTo(lab, { yPercent: 105 }, { yPercent: 0, duration: 0.5, ease: E.snappy }, 0.0);
    tl.fromTo(num, { yPercent: 100 }, { yPercent: 0, duration: 0.5, ease: E.snappy }, 0.06);
    tl.fromTo(o, { v: ev.from ?? 0 }, { v: ev.to, duration: cnt, ease: 'power3.out', onUpdate: () => { num.textContent = fmt(Math.round(o.v * 10 ** dec) / 10 ** dec); } }, 0.08);
    tl.fromTo(under, { scaleX: 0 }, { scaleX: 1, duration: 0.4, ease: E.snappy }, 0.08 + cnt - 0.2);
    const out = dur - 0.34;
    tl.to([lab, num], { yPercent: -105, duration: 0.3, ease: E.exit, stagger: 0.04 }, out);
    tl.to(under, { scaleX: 0, transformOrigin: '100% 50%', duration: 0.28, ease: E.exit }, out);
    tl.to(scr, { opacity: 0, duration: 0.3 }, out + 0.04);
    return { tl, read: [{ id: ev.id, text: (ev.label || '') + ' ' + fmt(ev.to), el: box, from: 0.08 + cnt, to: out }], boxes: () => [box],
             hit: 0.08 + cnt, ticks: Array.from({ length: 6 }, (_, i) => 0.1 + i * cnt / 7), counting: [0.08, 0.08 + cnt] };
  };

  // ---------------------------------------------------------------- stamp (auto-placed in clear space, never over text)
  DEV.stamp = (ev, root) => {
    const size = ev.size ?? 104;
    const box = el('div', 'abs', { left: '0px', top: '0px', padding: '14px 30px 10px', border: `7px solid ${C.red}`, outline: `3px solid ${C.red}`, outlineOffset: '7px',
      background: `${C.scrim}.38)`, transformOrigin: '50% 50%' }, root);
    const t = el('div', 'txt', { fontFamily: "'Anton'", fontSize: px(size), lineHeight: 1.0, color: C.red, letterSpacing: '0.04em', textTransform: 'uppercase', whiteSpace: 'nowrap' }, box);
    t.textContent = ev.text;
    if (ev.sub) { const s = el('div', 'mono', { fontSize: '24px', color: C.red, textAlign: 'center', marginTop: '2px' }, box); s.textContent = ev.sub; }
    const rot = ev.rotate ?? -7, tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0, land = 0.14;
    gsap.set(box, { rotation: rot });
    tl.fromTo(box, { scale: 1.9, opacity: 0 }, { scale: 1, opacity: 1, duration: land, ease: 'power4.in' }, 0);
    tl.to(box, { scale: 0.97, duration: 0.06, yoyo: true, repeat: 1, ease: E.swift }, land);
    const out = dur - 0.25;
    tl.to(box, { opacity: 0, scale: 1.04, duration: 0.22, ease: E.exit }, out);
    return { tl, read: [{ id: ev.id, text: ev.text + (ev.sub ? ' ' + ev.sub : ''), el: box, from: land, to: out }], boxes: () => [box], hit: land, stamp: box,
             blur: lt => (lt > 0 && lt < land) ? 6 : 0 };
  };

  // ---------------------------------------------------------------- red dashed trajectory / arc drawn over the footage
  DEV.trajectory = (ev, root) => {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('width', W); svg.setAttribute('height', H); root.appendChild(svg);
    const P = ev.points;   // [[x,y],...] in frame pixels
    const line = d3line(P);
    const NS = 'http://www.w3.org/2000/svg';
    const mk = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); (parent || svg).appendChild(e); return e; };
    const id = 'm_' + ev.id, mask = mk('mask', { id, maskUnits: 'userSpaceOnUse', x: 0, y: 0, width: W, height: H });
    const mpath = mk('path', { d: line, fill: 'none', stroke: '#fff', 'stroke-width': 40, 'stroke-linecap': 'round' }, mask);
    const shadow = mk('path', { d: line, fill: 'none', stroke: 'rgba(0,0,0,.35)', 'stroke-width': (ev.width ?? 8) + 6, 'stroke-dasharray': ev.dash ?? '26 18', 'stroke-linecap': 'round', mask: `url(#${id})` });
    const path = mk('path', { d: line, fill: 'none', stroke: C.red, 'stroke-width': ev.width ?? 8, 'stroke-dasharray': ev.dash ?? '26 18', 'stroke-linecap': 'round', mask: `url(#${id})` });
    const len = mpath.getTotalLength();
    mpath.setAttribute('stroke-dasharray', len + ' ' + len); mpath.setAttribute('stroke-dashoffset', len);
    const ring = mk('circle', { cx: P[0][0], cy: P[0][1], r: 16, fill: 'none', stroke: C.ink, 'stroke-width': 5, opacity: 0 });
    const head = mk('path', { d: 'M -22 -15 L 8 0 L -22 15 Z', fill: C.red, stroke: 'rgba(0,0,0,.35)', 'stroke-width': 2, opacity: 0 });
    const o = { p: 0 }, tl = gsap.timeline({ paused: true }), dur = ev.t1 - ev.t0, draw = ev.draw ?? 0.75;
    const place = () => {
      const L = Math.max(0.001, o.p * len), a = mpath.getPointAtLength(L), b = mpath.getPointAtLength(Math.max(0, L - 6));
      head.setAttribute('transform', `translate(${a.x},${a.y}) rotate(${Math.atan2(a.y - b.y, a.x - b.x) * 180 / Math.PI})`);
      mpath.setAttribute('stroke-dashoffset', len * (1 - o.p));
    };
    tl.fromTo(ring, { attr: { r: 4 }, opacity: 0 }, { attr: { r: 16 }, opacity: 1, duration: 0.3, ease: E.over }, 0);
    tl.fromTo(o, { p: 0 }, { p: 1, duration: draw, ease: E.smooth, onUpdate: place }, 0.08);
    tl.fromTo(head, { opacity: 0 }, { opacity: 1, duration: 0.08 }, 0.1);
    const out = dur - 0.3;
    tl.to([path, shadow, ring, head], { opacity: 0, duration: 0.28, ease: E.swift }, out);
    place();
    return { tl, read: [], boxes: () => [], hit: 0.08, ticks: [0.08, 0.08 + draw * 0.5, 0.08 + draw] };
  };
  function d3line(P) {   // centripetal Catmull-Rom through the points (smooth arc)
    if (P.length < 3) return 'M' + P.map(p => p.join(',')).join('L');
    let d = `M${P[0][0]},${P[0][1]}`;
    for (let i = 0; i < P.length - 1; i++) {
      const p0 = P[Math.max(0, i - 1)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(P.length - 1, i + 2)];
      d += `C${p1[0] + (p2[0] - p0[0]) / 6},${p1[1] + (p2[1] - p0[1]) / 6} ${p2[0] - (p3[0] - p1[0]) / 6},${p2[1] - (p3[1] - p1[1]) / 6} ${p2[0]},${p2[1]}`;
    }
    return d;
  }

  // ---------------------------------------------------------------- simple map + great-circle arc (d3-geo, Natural Earth)
  const LAND = topojson.feature(await (await fetch('/@film/lib/d3/land-110m.json')).json(), 'land');
  const CTRY = topojson.feature(await (await fetch('/@film/lib/d3/countries-110m.json')).json(), 'countries').features;
  DEV.map = (ev, root) => {
    const x = ev.x ?? 64, y = ev.y ?? 330, w = ev.w ?? 760, h = ev.h ?? 560;
    const card = el('div', 'abs', { left: px(x), top: px(y), width: px(w), height: px(h), overflow: 'hidden', borderRadius: '6px',
      background: `${C.scrim}.72)`, boxShadow: '0 20px 60px rgba(0,0,0,.35)' }, root);
    const cv = el('canvas', 'abs', { left: 0, top: 0 }, card); cv.width = w; cv.height = h; const g = cv.getContext('2d');
    const A = ev.from, B = ev.to, mid = d3.geoInterpolate([A.lon, A.lat], [B.lon, B.lat])(0.5);
    const proj = d3.geoOrthographic().rotate([-mid[0], -mid[1]]).clipAngle(90);
    const span = d3.geoDistance([A.lon, A.lat], [B.lon, B.lat]);
    const scale0 = (w * 0.42) / Math.max(0.12, span), o = { p: 0, z: 0.82, hiA: 0, hiB: 0 };
    const path = d3.geoPath(proj, g), arc = d3.geoInterpolate([A.lon, A.lat], [B.lon, B.lat]);
    const labs = [];
    for (const P of [A, B]) {
      const lb = el('div', 'abs mono txt shadow', { fontSize: '32px', lineHeight: '38px', whiteSpace: 'nowrap', opacity: 0 }, card);
      lb.textContent = P.name; labs.push(lb);
    }
    const draw = () => {
      proj.scale(scale0 * o.z).translate([w / 2, h / 2 + 10]);
      g.clearRect(0, 0, w, h);
      g.beginPath(); path({ type: 'Sphere' }); g.fillStyle = 'rgba(255,255,255,.035)'; g.fill();
      g.beginPath(); path(d3.geoGraticule10()); g.strokeStyle = 'rgba(255,255,255,.07)'; g.lineWidth = 1; g.stroke();
      g.beginPath(); path(LAND); g.fillStyle = 'rgba(244,244,241,.13)'; g.fill(); g.strokeStyle = 'rgba(244,244,241,.42)'; g.lineWidth = 1.2; g.stroke();
      [[A, 'rgba(244,244,241,.34)'], [B, C.red]].forEach(([P, col], i) => {
        const f = P.country && CTRY.find(c => c.properties.name === P.country); if (!f) return;
        g.save(); g.globalAlpha = i ? 0.55 * o.hiB : 1 * o.hiA; g.beginPath(); path(f); g.fillStyle = col; g.fill(); g.restore();
      });
      const pts = []; for (let i = 0; i <= 64 * o.p; i++) pts.push(proj(arc(i / 64)));
      if (pts.length > 1) {
        // lift the arc off the surface (bulge) so it reads as a journey
        const lift = (i, n) => Math.sin(Math.PI * i / 64) * h * 0.12;
        g.save(); g.setLineDash([16, 11]); g.lineCap = 'round'; g.strokeStyle = C.red; g.lineWidth = 6;
        g.beginPath(); pts.forEach((p, i) => { const yy = p[1] - lift(i); i ? g.lineTo(p[0], yy) : g.moveTo(p[0], yy); }); g.stroke(); g.restore();
        const hp = pts[pts.length - 1]; g.beginPath(); g.arc(hp[0], hp[1] - lift(pts.length - 1), 9, 0, 7); g.fillStyle = C.ink; g.fill();
      }
      [A, B].forEach((P, i) => {
        const q = proj([P.lon, P.lat]); g.beginPath(); g.arc(q[0], q[1], 8, 0, 7); g.fillStyle = i ? C.red : C.ink; g.fill();
        g.beginPath(); g.arc(q[0], q[1], 15, 0, 7); g.strokeStyle = i ? C.red : C.ink; g.lineWidth = 3; g.stroke();
        const lb = labs[i]; lb.style.left = px(Math.min(w - 230, Math.max(14, q[0] + (P.dx ?? 22)))); lb.style.top = px(q[1] + (P.dy ?? -15));
      });
    };
    const tl = gsap.timeline({ paused: true, onUpdate: draw }), dur = ev.t1 - ev.t0;
    tl.fromTo(card, { clipPath: 'inset(0 0 100% 0)' }, { clipPath: 'inset(0 0 0% 0)', duration: 0.5, ease: E.smooth }, 0);
    tl.fromTo(o, { z: 0.8 }, { z: 1.0, duration: dur, ease: 'sine.inOut' }, 0);
    tl.fromTo(labs[0], { opacity: 0 }, { opacity: 1, duration: 0.3 }, 0.35);
    tl.fromTo(o, { hiA: 0 }, { hiA: 1, duration: 0.4 }, 0.3);
    tl.fromTo(o, { hiB: 0 }, { hiB: 1, duration: 0.4 }, 1.0);
    tl.fromTo(o, { p: 0 }, { p: 1, duration: 0.7, ease: E.smooth }, 0.45);
    tl.fromTo(labs[1], { opacity: 0 }, { opacity: 1, duration: 0.25 }, 1.05);
    const out = dur - 0.34;
    tl.to(card, { clipPath: 'inset(100% 0 0 0)', duration: 0.32, ease: E.exit }, out);
    draw();
    return { tl, read: [{ id: ev.id + '_a', text: A.name, el: labs[0], from: 0.7, to: out }, { id: ev.id + '_b', text: B.name, el: labs[1], from: 1.3, to: out }],
             boxes: () => [card], hit: 0.45, ticks: [0.45, 1.15], redraw: draw };
  };

  // ---------------------------------------------------------------- build all, then auto-place stamps in clear space
  const EVS = [];
  for (const ev of D.events) {
    if (!DEV[ev.type]) throw new Error('unknown device ' + ev.type);
    const root = el('div', 'ev'); root.dataset.id = ev.id;
    const d = DEV[ev.type](ev, root); d.ev = ev; d.root = root; EVS.push(d);
  }
  await document.fonts.ready;
  for (const f of ['800 40px Archivo', '500 20px "Plex Mono"', '40px Anton']) await document.fonts.load(f);
  const rectOf = e => { const r = e.getBoundingClientRect(); return { x0: r.left, y0: r.top, x1: r.right, y1: r.bottom }; };
  const inter = (a, b, pad = 0) => !(a.x1 + pad <= b.x0 || b.x1 + pad <= a.x0 || a.y1 + pad <= b.y0 || b.y1 + pad <= a.y0);
  function show(d, t) {
    const lt = t - d.ev.t0, on = t >= d.ev.t0 && t < d.ev.t1;
    d.root.style.visibility = on ? 'visible' : 'hidden';
    if (on) { d.tl.seek(Math.max(0, lt), false); if (d.redraw) d.redraw(); }
    return on;
  }
  for (const s of EVS.filter(d => d.stamp)) {
    const ev = s.ev, occ = [];
    if (ev.x != null && ev.y != null) { s.placed = true; s.stamp.style.left = px(ev.x); s.stamp.style.top = px(ev.y); continue; }   // gates still check it
    for (let t = ev.t0; t < ev.t1; t += 0.1) for (const d of EVS) if (d !== s && show(d, t)) for (const b of d.boxes()) occ.push(rectOf(b));
    for (const a of (D.avoid || [])) if (a.t1 > ev.t0 && a.t0 < ev.t1) occ.push(a);
    show(s, ev.t0 + 0.5); gsap.set(s.stamp, { rotation: 0, scale: 1, opacity: 1 });
    const r0 = s.stamp.getBoundingClientRect(), sw = r0.width + 40, sh = r0.height + 40;   // rotated box margin
    const cands = [];
    const prefer = ev.prefer || [[0.68, 0.30], [0.30, 0.30], [0.68, 0.55], [0.30, 0.55], [0.50, 0.42], [0.68, 0.68], [0.30, 0.68]];
    for (const [fx, fy] of prefer) cands.push([SAFE.x0 + fx * (SAFE.x1 - SAFE.x0) - sw / 2, SAFE.y0 + fy * (SAFE.y1 - SAFE.y0) - sh / 2]);
    for (let yy = SAFE.y0 + 10; yy + sh < SAFE.y1; yy += 40) for (let xx = SAFE.x0 + 10; xx + sw < SAFE.x1; xx += 40) cands.push([xx, yy]);
    let pick = null;
    for (const [xx, yy] of cands) {
      const r = { x0: xx, y0: yy, x1: xx + sw, y1: yy + sh };
      if (r.x0 < SAFE.x0 || r.y0 < SAFE.y0 || r.x1 > SAFE.x1 || r.y1 > SAFE.y1) continue;
      if (occ.some(o => inter(r, o, 24))) continue;
      pick = [xx + 20, yy + 20]; break;
    }
    s.placed = !!pick;
    if (!pick) pick = [SAFE.x0, SAFE.y0];   // gate stamp_overlap / safe_zone will fail loudly
    s.stamp.style.left = px(pick[0]); s.stamp.style.top = px(pick[1]);
    gsap.set(s.stamp, { rotation: ev.rotate ?? -7 });
    s.tl.invalidate();
  }
  for (const d of EVS) show(d, -1);

  // ---------------------------------------------------------------- page contract
  window.DUR = D.dur;
  window.render = t => { for (const d of EVS) show(d, t); };
  window.EMPTY = t => !EVS.some(d => t >= d.ev.t0 && t < d.ev.t1);
  window.BLUR = t => Math.max(0, ...EVS.filter(d => d.blur && t >= d.ev.t0 && t < d.ev.t1).map(d => d.blur(t - d.ev.t0)));
  window.TEXTS = t => {
    const out = [];
    for (const d of EVS) {
      if (!(t >= d.ev.t0 && t < d.ev.t1)) continue;
      const lt = t - d.ev.t0;
      for (const r of d.read) if (lt >= r.from && lt < r.to) { const b = rectOf(r.el); out.push({ id: r.id, text: r.text, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1 }); }
    }
    return out;
  };
  window.BOXES = t => {   // every text/stamp box on screen at t (for the safe-zone and stamp/text overlap gates)
    const out = [];
    for (const d of EVS) {
      if (!(t >= d.ev.t0 && t < d.ev.t1)) continue;
      for (const b of d.boxes()) {
        const r = rectOf(b); if (r.x1 - r.x0 < 1) continue;
        let op = 1; for (let e = b; e && e !== stage; e = e.parentElement) op *= +getComputedStyle(e).opacity;   // effective opacity
        out.push(Object.assign(r, { id: d.ev.id, kind: d.stamp ? 'stamp' : 'text', placed: d.placed, op: Math.round(op * 100) / 100 }));
      }
    }
    return out;
  };
  window.HITS = () => EVS.map(d => ({ id: d.ev.id, type: d.ev.type, hit: d.ev.t0 + (d.hit || 0), ticks: (d.ticks || []).map(x => d.ev.t0 + x), t0: d.ev.t0, t1: d.ev.t1,
                                      counting: d.counting ? d.counting.map(x => d.ev.t0 + x) : null }));
  window.READY = true;
})().catch(e => { console.error('overlay init failed: ' + (e && e.stack || e)); throw e; });
