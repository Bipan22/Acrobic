"""Build the sound library on GitHub from the free Sonniss #GameAudioGDC bundles (royalty-free, commercial use,
no attribution; the licence forbids re-sharing the raw files, so the library lives only in the Actions cache,
never in the repo or in public artifacts).

select : pick the recordings we need by name (index: github.com/yansixing/gdc-bundle-finder), spread the zips
         over up to 20 runners by megabytes so they finish together.
fetch  : each runner pulls only the chosen files out of the zips with HTTP range requests (official mirrors listed
         on sonniss.com/gameaudiogdc), cuts multi-sound recordings into single one-shots, normalises, measures.
merge  : join the parts, drop near-duplicates, cap each category, write index.json."""
import argparse, csv, hashlib, io, json, os, re, subprocess, sys, time, urllib.parse, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_URL = 'https://raw.githubusercontent.com/yansixing/gdc-bundle-finder/main/gdc_index.csv'
SR = 48000
EXCLUDE = r'gun|weapon|rifle|pistol|explosion|explos|scream|monster|creature|zombie|blood|gore|sword|magic|spell|' \
          r'laser|sci-?fi|alien|robot|dragon|vocal|voice|female|male|kid|baby|animal|dog|cat |bird|horse|car |engine|' \
          r'vehicle|motor|truck|train|plane|jet|helicopter|rain|storm|thunder|music|loop|stinger|cartoon|toon'
# category: (include regex, extra require regex or None, max files, slice min s, slice max s, ambience?)
CATS = {
    'whoosh':      (r'whoosh|swoosh|swish|woosh|whip|swipe|swing|pass[ -]?by|air ?pass', None, 160, 0.18, 3.5, False),
    'impact':      (r'impact|thud|slam|punch|boom|knock|hit\b|hits\b|drop', None, 160, 0.06, 3.0, False),
    'sub_hit':     (r'sub ?drop|sub ?hit|sub ?boom|braam|low ?end ?hit|bass ?drop|downer', None, 50, 0.3, 5.0, False),
    'riser':       (r'riser|rise|build[ -]?up|swell|reverse|tension', None, 60, 0.8, 8.0, False),
    'typewriter':  (r'typewriter', None, 30, 0.02, 0.6, False),
    'click':       (r'click|switch|button|keyboard|mouse|lever', None, 60, 0.02, 0.6, False),
    'ui':          (r'\bui\b|interface|menu|notification|blip', None, 40, 0.03, 1.2, False),
    'paper':       (r'paper|cardboard|envelope|newspaper|parchment|crumple', None, 60, 0.08, 3.0, False),
    'page':        (r'page|book', r'turn|flip|page|open|close', 40, 0.1, 2.5, False),
    'camera':      (r'camera|shutter|polaroid|flash ?bulb', None, 30, 0.04, 1.5, False),
    'wood_knock':  (r'wood', r'knock|hit|tap|impact|drop|thud|put|place|set', 60, 0.05, 2.0, False),
    'glass':       (r'glass', r'clink|tap|hit|set|put|drop|ring', 40, 0.05, 2.5, False),
    'cloth':       (r'cloth|fabric|zipper|zip |jacket|clothes|leather', None, 40, 0.1, 2.5, False),
    'metal_hit':   (r'metal', r'hit|impact|clang|drop|tap|ring', 50, 0.05, 3.0, False),
    'fire':        (r'fire|burn|match|flame|torch', None, 30, 0.2, 6.0, False),
    'pen':         (r'pencil|pen\b|writing|marker|chalk|scribble', None, 30, 0.1, 3.0, False),
    'room_amb':    (r'room ?tone|roomtone|interior|indoor|office|hall|library|museum|gallery|ambience|ambiance|atmos',
                    None, 40, 0, 0, True),
}


def load_index():
    rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(INDEX_URL, timeout=60).read().decode('utf-8'))))
    mirrors = json.load(open(os.path.join(HERE, 'mirrors.json')))
    return rows, mirrors


def classify(text):
    t = text.lower()
    if re.search(EXCLUDE, t): return None
    for cat, (inc, req, *_r) in CATS.items():
        if re.search(inc, t) and (req is None or re.search(req, t)):
            if cat == 'room_amb' and re.search(r'crowd|traffic|street|city|forest|nature|wind|water|ocean|sea', t):
                continue
            return cat
    return None


def cmd_select(a):
    rows, mirrors = load_index()
    picked = {}
    for r in rows:
        zipname = urllib.parse.unquote(r['ZIP_URL'].split('/')[-1])
        if zipname not in mirrors: continue
        cat = classify(r['FILENAME'] + ' ' + r['SUPPLIER - LIBRARY'])
        if not cat: continue
        mb = float(r['SIZE_MB'] or 0)
        if mb <= 0 or mb > (90 if CATS[cat][5] else 45): continue
        picked.setdefault(cat, []).append({'zip': zipname, 'file': r['FILENAME'], 'lib': r['SUPPLIER - LIBRARY'],
                                           'mb': mb, 'cat': cat})
    sel = []
    for cat, lst in picked.items():
        # round-robin across libraries so one vendor never dominates a category
        by = {}
        for x in sorted(lst, key=lambda x: (x['lib'], x['file'])): by.setdefault(x['lib'], []).append(x)
        out, k = [], 0
        while len(out) < CATS[cat][2] and any(by.values()):
            for lib in sorted(by):
                if by[lib] and len(out) < CATS[cat][2]: out.append(by[lib].pop(0))
        sel += out
        print(f'{cat:11s} {len(out):4d} of {len(lst):4d} candidates, {sum(x["mb"] for x in out):7.0f} MB')
    zips = {}
    for x in sel: zips.setdefault(x['zip'], []).append(x)
    W = min(a.workers, len(zips))
    loads = [0.0] * W; parts = [[] for _ in range(W)]
    for z in sorted(zips, key=lambda z: -sum(x['mb'] for x in zips[z])):
        k = min(range(W), key=lambda q: loads[q]); parts[k].append(z); loads[k] += sum(x['mb'] for x in zips[z])
    plan = {'mirrors': {z: mirrors[z] for z in zips}, 'parts': [{z: zips[z] for z in p} for p in parts]}
    json.dump(plan, open(a.out, 'w'))
    print(f'{len(sel)} files from {len(zips)} zips, {sum(loads):.0f} MB over {W} runners '
          f'(max {max(loads):.0f} MB, min {min(loads):.0f} MB)')
    with open(os.environ.get('GITHUB_OUTPUT', '/dev/null'), 'a') as g:
        g.write('matrix=' + json.dumps({'part': list(range(W))}) + '\n')


def _ff():
    try:
        import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception: return 'ffmpeg'


def decode(path, stereo):
    r = subprocess.run([_ff(), '-v', 'error', '-i', path, '-ac', '2' if stereo else '1', '-ar', str(SR), '-f', 'f32le', '-'],
                       capture_output=True, check=True)
    x = np.frombuffer(r.stdout, np.float32)
    return x.reshape(-1, 2) if stereo else x


def env_db(x, hop):
    m = x if x.ndim == 1 else x.mean(1)
    n = len(m) // hop
    e = np.sqrt(np.mean(m[:n * hop].reshape(n, hop) ** 2, 1) + 1e-12)
    return 20 * np.log10(e)


def centroid(x):
    m = x if x.ndim == 1 else x.mean(1)
    seg = m[:SR * 2]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) if len(seg) > 32 else np.ones(2)
    f = np.fft.rfftfreq(len(seg), 1 / SR) if len(seg) > 32 else np.ones(2)
    return float((sp * f).sum() / (sp.sum() + 1e-9))


def slices(x, cat):
    _, _, _, mn, mx, amb = CATS[cat]
    if amb:
        L = min(len(x), 30 * SR); s0 = max(0, (len(x) - L) // 2)
        return [(s0, s0 + L)] if L > 6 * SR else []
    hop = int(0.01 * SR); e = env_db(x, hop)
    if not len(e): return []
    gap = 25 if cat in ('whoosh', 'riser') else 12
    out = []
    # try a deep threshold first, then shallower ones: recordings with a noise floor otherwise read as one long sound
    for depth in (38, 26, 18):
        thr = max(e.max() - depth, -75)
        act = e > thr
        segs, i = [], 0
        while i < len(act):
            if act[i]:
                j = i
                while j < len(act) and (act[j] or (j + gap < len(act) and act[j:j + gap].any())): j += 1
                segs.append((i, j)); i = j
            else: i += 1
        out = [(max(0, s * hop - int(0.01 * SR)), min(len(x), e_ * hop + int(0.08 * SR)))
               for s, e_ in segs if mn <= (e_ - s) * hop / SR <= mx]
        if out: break
    if not out and len(x) / SR > mx:
        # one long sound: keep the stretch around its loudest moment
        pk = int(np.argmax(e)) * hop; L = int(mx * SR)
        s0 = max(0, min(len(x) - L, pk - L // 3)); out = [(s0, s0 + L)]
    elif not out and len(x) / SR >= mn:
        out = [(0, len(x))]
    cap = 40 if cat in ('typewriter', 'click', 'ui', 'pen') else 12
    if len(out) > cap:
        out = [out[int(k * len(out) / cap)] for k in range(cap)]
    return out


def cmd_fetch(a):
    import remotezip, soundfile as sf
    plan = json.load(open(a.sel)); part = plan['parts'][a.part]
    os.makedirs(a.out, exist_ok=True)
    items, t0, got_mb = [], time.time(), 0.0
    for z, files in part.items():
        ok = False
        for url in plan['mirrors'][z]:
            try:
                with remotezip.RemoteZip(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=120) as rz:
                    names = {os.path.basename(n): n for n in rz.namelist()}
                    for f in files:
                        n = names.get(f['file'])
                        if not n: continue
                        tmp = os.path.join('/tmp', 'sfx_' + hashlib.md5(n.encode()).hexdigest()[:10] + os.path.splitext(n)[1])
                        with rz.open(n) as src, open(tmp, 'wb') as dst: dst.write(src.read())
                        got_mb += os.path.getsize(tmp) / 1e6
                        try:
                            items += process(tmp, f, a.out)
                        except Exception as ex:
                            print('skip', f['file'][:60], type(ex).__name__, str(ex)[:80])
                        os.remove(tmp)
                ok = True; break
            except Exception as ex:
                print('mirror failed', url[:80], type(ex).__name__, str(ex)[:120])
        if not ok: print('ZIP UNAVAILABLE', z)
    print('slices per file:', round(len(items) / max(1, sum(len(f) for f in part.values())), 2))
    json.dump({'items': items}, open(os.path.join(a.out, f'index_{a.part:02d}.json'), 'w'))
    print(f'part {a.part}: {len(items)} sounds from {sum(len(f) for f in part.values())} files, '
          f'{got_mb:.0f} MB in {time.time() - t0:.0f}s')


def process(path, f, outdir):
    import soundfile as sf
    cat = f['cat']; amb = CATS[cat][5]
    x = decode(path, stereo=amb)
    out = []
    for s, e in slices(x, cat):
        y = x[s:e].copy()
        pk = float(np.abs(y).max())
        if pk < 1e-4: continue
        if amb:
            y *= 10 ** (-30 / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9)
            y = np.clip(y, -0.98, 0.98)
        else:
            y *= 10 ** (-1 / 20) / pk
            fo = min(int(0.03 * SR), len(y) // 4); y[-fo:] *= np.linspace(1, 0, fo)
            fi = min(int(0.003 * SR), len(y) // 8); y[:fi] *= np.linspace(0, 1, fi)
        sid = hashlib.blake2b(f'{f["zip"]}/{f["file"]}/{s}'.encode(), digest_size=6).hexdigest()
        rms = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))
        c2 = cat
        if cat == 'whoosh' and rms < -24: c2 = 'whoosh_soft'
        if cat == 'impact':
            c2 = 'impact_heavy' if (centroid(y) < 1800 and len(y) > 0.25 * SR) else 'impact_light'
        e_ = env_db(y, int(0.01 * SR))
        rel = os.path.join(c2, sid + '.flac'); os.makedirs(os.path.join(outdir, c2), exist_ok=True)
        sf.write(os.path.join(outdir, rel), y, SR, subtype='PCM_16')
        out.append({'id': sid, 'cat': c2, 'file': rel, 'dur': round(len(y) / SR, 3), 'rms_db': round(rms, 1),
                    'centroid': round(centroid(y)), 'peak_t': round(float(np.argmax(e_)) * 0.01, 3) if len(e_) else 0.0,
                    'src': f['lib'][:60]})
    return out


def cmd_merge(a):
    import shutil
    os.makedirs(a.out, exist_ok=True)
    items, seen = [], set()
    for root, _, files in os.walk(a.parts):
        for fn in files:
            if fn.startswith('index_') and fn.endswith('.json'):
                for it in json.load(open(os.path.join(root, fn)))['items']:
                    sig = (it['cat'], round(it['dur'], 3), round(it['rms_db'], 1), it['centroid'])
                    if sig in seen: continue
                    seen.add(sig)
                    src = os.path.join(root, it['file'])
                    if not os.path.exists(src): continue
                    os.makedirs(os.path.join(a.out, it['cat']), exist_ok=True)
                    shutil.move(src, os.path.join(a.out, it['file'])); items.append(it)
    stats = {}
    for it in items: stats[it['cat']] = stats.get(it['cat'], 0) + 1
    json.dump({'items': items, 'stats': stats, 'built': time.strftime('%Y-%m-%d')}, open(os.path.join(a.out, 'index.json'), 'w'))
    json.dump({'stats': stats, 'total': len(items), 'built': time.strftime('%Y-%m-%d')}, open(a.stats, 'w'), indent=1)
    print(json.dumps(stats, indent=1)); print('total sounds', len(items))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('select'); p.add_argument('--out', default='sel.json'); p.add_argument('--workers', type=int, default=20)
    p = sp.add_parser('fetch'); p.add_argument('--sel', required=True); p.add_argument('--part', type=int, required=True)
    p.add_argument('--out', required=True)
    p = sp.add_parser('merge'); p.add_argument('--parts', required=True); p.add_argument('--out', required=True)
    p.add_argument('--stats', required=True)
    a = ap.parse_args()
    {'select': cmd_select, 'fetch': cmd_fetch, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    main()
