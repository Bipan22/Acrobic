# Sidecars (nothing is burned into the picture): captions.srt and upload.txt (title, description, auto credits for every
# source actually used: Pexels link + photographer, Pixabay, Wikimedia/archive, music; the AI disclosure line when a
# Google Flow clip is used; the production credit line; hashtags).
# usage: deliver.py OUT_DIR
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg


def ts(t):
    ms = int(round(t * 1000)); return '%02d:%02d:%02d,%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


def captions(words, max_chars=32, max_lines=2, max_dur=3.0):
    cues, cur = [], []
    def flush():
        if cur: cues.append((cur[0]['start'], cur[-1]['end'], cur[:]))
        cur.clear()
    for i, w in enumerate(words):
        if cur and (w['line'] != cur[-1]['line'] or w['end'] - cur[0]['start'] > max_dur
                    or len(' '.join(x['word'] for x in cur + [w])) > max_chars * max_lines): flush()
        cur.append(w)
        if re.search(r'[.!?]$', w['word']) and len(' '.join(x['word'] for x in cur)) >= 8: flush()
    flush()
    out = []
    for k, (a, b, ws) in enumerate(cues):
        nxt = cues[k + 1][0] if k + 1 < len(cues) else b + 0.5
        text = ' '.join(x['word'] for x in ws)
        if len(text) > max_chars:                                     # two balanced lines
            best = min(range(1, len(ws)), key=lambda j: abs(len(' '.join(x['word'] for x in ws[:j])) - len(' '.join(x['word'] for x in ws[j:]))))
            text = ' '.join(x['word'] for x in ws[:best]) + '\n' + ' '.join(x['word'] for x in ws[best:])
        out.append('%d\n%s --> %s\n%s\n' % (k + 1, ts(a), ts(min(nxt - 0.02, b + 0.25)), text))
    return '\n'.join(out)


def credit_line(c, what):
    p = (c.get('provider') or '').lower(); t, a, l, lic = c.get('title', ''), c.get('author', ''), c.get('link', ''), c.get('license', '')
    if 'pexels' in p: return '%s by %s on Pexels: %s' % (what.capitalize(), a, l)
    if 'pixabay' in p: return '%s: "%s" by %s (Pixabay Content License): %s' % (what.capitalize(), t, a, l)
    if 'wikimedia' in p: return '%s: "%s" by %s, %s, via Wikimedia Commons: %s' % (what.capitalize(), t, a, lic, l)
    if 'archive' in p: return '%s: "%s" via the Internet Archive (%s): %s' % (what.capitalize(), t, lic or 'see item page', l)
    if 'mixkit' in p: return 'Music: "%s" by %s (Mixkit, %s): %s' % (t, a, lic or 'Mixkit Free License', l)
    return '%s: "%s"%s%s%s' % (what.capitalize(), t, ' by ' + a if a else '', ' (%s)' % lic if lic else '', ': ' + l if l else '')


def credits(J):
    lines, seen, ai = [], set(), []
    for s in J['shots']:
        if s.get('source') == 'flow':
            if s.get('standin_credit'):
                c = s['standin_credit']; k = json.dumps(c, sort_keys=True)
                if k not in seen: seen.add(k); lines.append(credit_line(c, 'video'))
            else: ai.append(s['id'])
            continue
        S = J['sources'][s['src']]; k = s['src']
        if k in seen or not S.get('credit'): continue
        seen.add(k); lines.append(credit_line(S['credit'], 'photo' if s.get('source') == 'still' else 'video'))
    M = J.get('music', {})
    if M.get('src') and J['sources'][M['src']].get('credit'): lines.append(credit_line(J['sources'][M['src']]['credit'], 'music'))
    lines.append('Voice: Microsoft Edge neural voice en-US-AndrewMultilingualNeural (edge-tts).')
    lines.append('Sound effects: synthesised (Lemo-Opuscar foley, MIT).')
    return lines, ai


def main():
    J = cfg.load(); W_ = cfg.work_dir(); OUT = sys.argv[1].rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)
    words = json.load(open(W_ + 'words.json'))
    open(OUT + 'captions.srt', 'w').write(captions(words))
    U = J.get('upload', {}); lines, ai = credits(J)
    desc = U.get('description') or ' '.join(l['text'] for l in J['vo']['lines'])
    body = [U.get('title') or J['title'], '', desc, '', 'Credits:'] + ['- ' + l for l in lines] + ['']
    if ai:
        body += ['AI disclosure: some shots (%s) were generated with Google Flow (AI video). Set "Altered or synthetic content" '
                 'to Yes when uploading.' % ', '.join(ai), '']
    body += [J.get('credits', {}).get('production', 'Original script, research and editing by Acrobic Girls.'), '',
             ' '.join(U.get('hashtags', []))]
    open(OUT + 'upload.txt', 'w').write('\n'.join(body).rstrip() + '\n')
    cfg.log('captions.srt (%d words) + upload.txt (%d credits%s)' % (len(words), len(lines), ', AI disclosure' if ai else ''))


if __name__ == '__main__':
    main()
