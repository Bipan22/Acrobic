# Sidecar captions + upload sheet (NOTHING is burned into the picture).
#  captions.srt : script text (names spelled exactly as written) timed by the TTS word boundaries + the cold-open offset;
#                 spelled-out years/dates/ages become numerals ("Nineteen seventy-two" -> 1972, "July third" -> July 3,
#                 "seventeen-year-old" -> 17-year-old). Cues <= 2 lines x 32 chars, <= 3.0 s, split at punctuation.
#  upload.txt   : title, description (with "Original script, research, and editing by Acrobic Girls" + credits),
#                 hashtags, and the Altered/synthetic content reminder.
# usage: captions.py OUT_DIR
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir()
ONES = dict(zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12,
            thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19)
TENS = dict(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90)
ORD = dict(first=1, second=2, third=3, fourth=4, fifth=5, sixth=6, seventh=7, eighth=8, ninth=9, tenth=10, eleventh=11,
           twelfth=12, thirteenth=13, fourteenth=14, fifteenth=15, sixteenth=16, seventeenth=17, eighteenth=18,
           nineteenth=19, twentieth=20, thirtieth=30)
MONTHS = 'january february march april may june july august september october november december'.split()
U = '(?:' + '|'.join(sorted(ONES, key=len, reverse=True)) + ')'
T = '(?:' + '|'.join(TENS) + ')'
O = '(?:' + '|'.join(sorted(ORD, key=len, reverse=True)) + ')'
TWO = r'(?:%s(?:[ -]%s)?|%s)' % (T, U, U)                         # 0..99 in words


def w2n(s):
    s = s.lower().replace('-', ' ').split(); n = 0
    for x in s: n += TENS.get(x, ONES.get(x, 0))
    return n


def ord2n(s):
    s = s.lower().replace('-', ' ').split(); n = 0
    for x in s: n += TENS.get(x, ORD.get(x, ONES.get(x, 0)))
    return n


def numerals(text):
    for a, b in J.get('captions', {}).get('replace', {}).items(): text = text.replace(a, b)
    f = re.IGNORECASE
    # years: "nineteen seventy-two", "nineteen eighty", "twenty seventeen", "two thousand (and) five"
    text = re.sub(r'\b(nineteen|eighteen|twenty|seventeen|sixteen) (%s)\b' % TWO,
                  lambda m: str(w2n(m.group(1)) * 100 + w2n(m.group(2))) if w2n(m.group(2)) >= 10 else m.group(0), text, flags=f)
    text = re.sub(r'\btwo thousand(?: and)? (%s)\b' % TWO, lambda m: str(2000 + w2n(m.group(1))), text, flags=f)
    # dates: "July third" / "December thirty-first"
    text = re.sub(r'\b(%s) ((?:%s[ -])?%s|%s)\b' % ('|'.join(MONTHS), T, O, O),
                  lambda m: '%s %d' % (m.group(1), ord2n(m.group(2))), text, flags=f)
    # ages / "N-year-old"
    text = re.sub(r'\b(%s)-year-old\b' % TWO, lambda m: '%d-year-old' % w2n(m.group(1)), text, flags=f)
    # "She was twenty," style ages before a comma stay words unless the job lists them; years done above
    return text


def cues():
    """[{start, end, text}] in VIDEO seconds."""
    words = json.load(open(D + 'words.json')); V = J.get('vo', {}); off = float(V.get('offset', 0.0))
    script = json.load(open(D + V.get('script', 'script_tts.json')))
    out = []
    for si, sent in enumerate(script):
        ws = [w for w in words if w['sent'] == si]
        toks = sent.split()
        norm = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())
        # align script tokens to boundary words on a letters-only stream
        stream, owner = '', []
        for k, w in enumerate(ws): n_ = norm(w['word']); stream += n_; owner += [k] * len(n_)
        pos = 0; tk = []
        for tok in toks:
            n_ = norm(tok)
            if not n_: tk.append((tok, None)); continue
            i = stream.find(n_, pos)
            if i < 0: i = min(pos, len(stream) - 1)
            k0 = owner[min(i, len(owner) - 1)]; k1 = owner[min(i + len(n_) - 1, len(owner) - 1)]
            tk.append((tok, (ws[k0]['start'], ws[k1]['end']))); pos = i + len(n_)
        # merge spans that become one numeral ("nineteen seventy-eight," -> "1978,") so a cue never splits a number
        m_ = []; i = 0
        while i < len(tk):
            for j in (3, 2):
                seg = tk[i:i + j]
                if len(seg) == j and all(x[1] for x in seg):
                    joined = ' '.join(x[0] for x in seg); conv = numerals(joined)
                    if len(conv.split()) < j:
                        m_.append((conv, (seg[0][1][0], seg[-1][1][1]))); i += j; break
            else:
                m_.append(tk[i]); i += 1
        tk = m_
        # timed tokens -> phrases
        cur, t0, t1 = [], None, None
        def flush():
            nonlocal cur, t0, t1
            if cur: out.append(dict(start=t0 + off, end=t1 + off, text=numerals(' '.join(cur))))
            cur, t0, t1 = [], None, None
        for tok, tt in tk:
            if tt is None: cur.append(tok); continue
            if cur and (len(numerals(' '.join(cur + [tok]))) > 64 or tt[1] - t0 > 3.0): flush()
            if t0 is None: t0 = tt[0]
            cur.append(tok); t1 = tt[1]
            if tok[-1] in '.,:;!?' and len(' '.join(cur)) >= 18: flush()
        flush()
    for a, b in zip(out, out[1:]): a['end'] = min(max(a['end'], a['end'] + 0.25), b['start'] - 0.001) if b['start'] > a['end'] else a['end']
    return out


def wrap2(s, n=32):
    if len(s) <= n: return s
    best = min((i for i, c in enumerate(s) if c == ' '), key=lambda i: abs(i - len(s) / 2), default=None)
    return s if best is None else s[:best] + '\n' + s[best + 1:]


def ts(x):
    ms = int(round(x * 1000)); return '%02d:%02d:%02d,%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


if __name__ == '__main__':
    O_ = sys.argv[1].rstrip('/') + '/'; os.makedirs(O_, exist_ok=True)
    C = cues(); end = J['frames'] / J['fps']
    srt = ''.join('%d\n%s --> %s\n%s\n\n' % (i + 1, ts(c['start']), ts(min(c['end'], end)), wrap2(c['text'])) for i, c in enumerate(C))
    open(O_ + 'captions.srt', 'w').write(srt)
    U_ = J.get('upload', {})
    title = U_.get('title', J.get('title', J['slug']))[:100]
    tags = ' '.join(h if h.startswith('#') else '#' + h for h in U_.get('hashtags', ['#shorts']))
    credits = open(D + 'CREDITS.txt').read().strip() if os.path.exists(D + 'CREDITS.txt') else ''
    desc = (U_.get('description', '').strip() + '\n\nOriginal script, research, and editing by Acrobic Girls\n\n' + tags + '\n\n' + credits).strip()
    up = ('TITLE\n%s\n\nDESCRIPTION\n%s\n\nHASHTAGS\n%s\n\nCAPTIONS\nUpload captions.srt in YouTube Studio > Subtitles (sidecar file; nothing is burned into the video).\n\n'
          'BEFORE PUBLISHING\n[ ] Altered or synthetic content: tick YES (AI-generated images and a synthetic voice).\n' % (title, desc[:4900], tags))
    open(O_ + 'upload.txt', 'w').write(up)
    print(srt[:1500]); print(up[:800])
    print('captions: %d cues' % len(C))
