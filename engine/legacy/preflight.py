# Preflight (its own job, before anything expensive): job.json against schemas/job.schema.json, every asset the shot
# module / rigs / mix reference exists (or a configured prep step will make it) with sane dimensions, audio files
# decode, fonts match their pinned sha256 and contain every glyph the headlines use, timeline lengths agree.
# Writes $OUT/preflight.json; exit 1 listing every problem at once.
# usage: preflight.py OUT_DIR
import os, sys, re, json, glob, hashlib, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg
from PIL import Image, ImageFont

D = jobcfg.job_dir(); REPO = jobcfg.REPO; OUT = sys.argv[1].rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)
E, W_ = [], []        # errors, warnings
J = json.load(open(D + 'job.json'))

# 1) schema
try:
    import jsonschema
    v = jsonschema.Draft202012Validator(json.load(open(REPO + '/schemas/job.schema.json')))
    for e in sorted(v.iter_errors(J), key=str): E.append('job.json: %s at %s' % (e.message, '/'.join(map(str, e.path))))
except ImportError:
    E.append('jsonschema not installed')
J = jobcfg.load()
P = J.get('prep', {})
has = lambda p: os.path.exists(D + p)
up = {u['dst']: u for u in P.get('upscale', [])}


def producible(dst_dir, name):
    """can a prep step make dst_dir/name from raw?"""
    u = up.get(dst_dir)
    return bool(u) and has('%s/%s' % (u['src'], name))


# 2) shot module references
src = open(D + J['shots_module']).read()
plates = sorted(set(re.findall(r"'(p_[a-z0-9_]+)'", src)))
spr = set(re.findall(r"(?:SP|PUP|FAN)\('([a-z0-9_]+)'", src)) | set(re.findall(r"fan_put\(f, t, '([a-z0-9_]+)'", src))
rigs = json.load(open(D + 'rigs.json')) if has('rigs.json') else {}
spr |= set(rigs) | set(J.get('qa', {}).get('requires_sprites', []))
cut = P.get('cutout', {}); split_of = {n: k for k, v in cut.get('split', {}).items() for n in v}
for n in plates:
    png = 'plates/%s.png' % n
    if has(png):
        im = Image.open(D + png)
        if im.width < J['width'] * 1.2: E.append('%s is %dx%d: too small for %dx%d camera moves (upscale it)' % (png, im.width, im.height, J['width'], J['height']))
    elif not producible('plates', n + '.png'): E.append('missing plate %s (and no raw/%s.png + upscale step)' % (png, n))
    if not has('plates/d_%s.npy' % n) and not ('depth' in P and has('%s/%s.png' % (P['depth']['src'], n))):
        E.append('missing depth plates/d_%s.npy (and no depth step source)' % n)
for n in sorted(spr):
    p = 'sprites/%s.png' % n
    if has(p):
        im = Image.open(D + p)
        if im.mode != 'RGBA': E.append('%s has no alpha channel (%s)' % (p, im.mode)); continue
        a = im.getchannel('A'); ex = a.getextrema()
        if ex[0] > 10: E.append('%s alpha never transparent - not cut out' % p)
        if im.height < 400: W_.append('%s only %d px tall' % (p, im.height))
    else:
        srcname = 's_' + (split_of.get(n) or n)
        if 'cutout' in P and (has('%s/%s.png' % (cut.get('src', 'raw_sr'), srcname)) or producible(cut.get('src', 'raw_sr'), srcname + '.png')): continue
        E.append('missing sprite %s (no %s/%s.png to cut out)' % (p, cut.get('src', 'raw_sr'), srcname))
for p in set(re.findall(r"D \+ '([^']+\.(?:png|jpg|json|wav))'", src)):
    if not has(p) and not producible(p.split('/')[0], p.split('/')[-1]): E.append('shots.py references missing %s' % p)

# 3) audio + VO
V = J['vo']
if not has(V['script']): E.append('missing VO script %s' % V['script'])
else:
    script = json.load(open(D + V['script']))
    for k in ('gap_after', 'pause_cap'):
        if k in V and len(V[k]) != len(script): E.append('vo.%s has %d entries for %d sentences' % (k, len(V[k]), len(script)))
if V['mode'] == 'asset':
    for p in ('vo_full.wav', 'words.json'):
        if not has(p): E.append('vo.mode=asset but %s is missing' % p)
mix = open(D + J['audio']['mix']).read() if has(J['audio']['mix']) else ''
if not mix: E.append('missing mix script %s' % J['audio']['mix'])
keys = set(re.findall(r"(?:S|bed)\('([a-z]{2}\d+)'", mix))
music = set(re.findall(r"MU \+ '([^']+)'", mix))
sfxlib = os.environ.get('SFXLIB', D + 'sfxlib').rstrip('/') + '/'
for k in sorted(keys):
    p = D + 'audio/extra/%s.mp3' % k if os.path.exists(D + 'audio/extra/%s.mp3' % k) else sfxlib + 'wav/%s.f32' % k
    if not os.path.exists(p): E.append('missing SFX %s (audio/extra/%s.mp3 or sfxlib/wav/%s.f32)' % (k, k, k)); continue
    if p.endswith('.mp3'):
        r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p], capture_output=True, text=True)
        if r.returncode or not r.stdout.strip(): E.append('SFX %s does not decode' % k)
    elif os.path.getsize(p) % 4: E.append('SFX %s .f32 size not a multiple of 4' % k)
for m in sorted(music):
    p = D + 'audio/mk/' + m
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p], capture_output=True, text=True)
    if r.returncode or not r.stdout.strip(): E.append('music %s missing or does not decode' % m)
if has('vo_full.wav') and has('words.json'):
    w = json.load(open(D + 'words.json')); vod = len(open(D + 'vo_full.wav', 'rb').read()) / 2 / 44100
    end = J['frames'] / J['fps']; off = float(V.get('offset', 0))
    if w[-1]['end'] + off > end: E.append('VO ends at %.2f s, after the video end %.2f s' % (w[-1]['end'] + off, end))

# 4) fonts: pinned sha256 + glyph coverage for every headline / label string
lock = json.load(open(REPO + '/fonts/fonts.lock.json'))
for f, sha in lock.items():
    p = REPO + '/fonts/' + f
    if not os.path.exists(p): E.append('font missing: ' + f); continue
    if hashlib.sha256(open(p, 'rb').read()).hexdigest() != sha: E.append('font sha256 mismatch: ' + f)
texts = set(re.findall(r"hl\('([^']+)'", src)) | set(re.findall(r"G\.(?:label|chip)\(f, t, '([^']+)'", src))
try:
    from fontTools.ttLib import TTFont
    for f in lock:
        if not f.lower().startswith('anton') and not f.lower().startswith('barlow') and not f.lower().startswith('dmmono'): continue
        cmap = TTFont(REPO + '/fonts/' + f).getBestCmap()
        miss = sorted({ch for s in texts for ch in s if not ch.isspace() and ord(ch) not in cmap and not s.startswith('{')})
        if miss and f.lower().startswith('anton'): E.append('font %s lacks glyphs %s used in headlines' % (f, ''.join(miss)))
        elif miss: W_.append('font %s lacks glyphs %s (only an issue if that font draws them)' % (f, ''.join(miss)))
except ImportError:
    W_.append('fontTools not installed - glyph coverage not checked')

# 5) timeline
m = re.search(r'NFR\s*=\s*(\d+)', src)
if m and int(m.group(1)) != J['frames']: E.append('shots.py NFR=%s but job.json frames=%d' % (m.group(1), J['frames']))
if J['format'] == 'short' and (J['width'], J['height']) != (1080, 1920): E.append('short must be 1080x1920')
if J['format'] == 'short' and J['frames'] / J['fps'] > 180: E.append('short longer than 180 s')

res = dict(result='FAIL' if E else 'PASS', errors=E, warnings=W_, plates=plates, sprites=sorted(spr), sfx=sorted(keys), music=sorted(music))
json.dump(res, open(OUT + 'preflight.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
if E:
    for e in E: print('::error::preflight: ' + e)
    sys.exit(1)
