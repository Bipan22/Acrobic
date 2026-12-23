import time, remotezip
URLS = ['https://ftpmirror.your.org/pub/misc/sonniss2019/Sonniss.com%20-%20GDC%202019%20-%20Game%20Audio%20Bundle%20Part%201of8.zip',
        'https://hippolytus.feralhosting.com/sonniss/Sonniss.com-GDC2024-GameAudioBundle1of9.zip/']
for u in URLS:
    t = time.time()
    try:
        with remotezip.RemoteZip(u.rstrip('/'), headers={'User-Agent': 'Mozilla/5.0'}, timeout=60) as z:
            wavs = [i for i in z.infolist() if i.filename.lower().endswith('.wav')]
            print('OK', u.split('/')[2], len(wavs), 'wavs listed in', round(time.time() - t, 1), 's')
            w = [i for i in wavs if 'whoosh' in i.filename.lower()] or wavs
            w = sorted(w, key=lambda i: i.file_size)[len(w) // 2]
            t = time.time(); z.extract(w, '/tmp/x'); el = time.time() - t
            print('  fetched', w.filename[-70:], round(w.file_size / 1e6, 1), 'MB in', round(el, 1), 's ->', round(w.file_size / 1e6 / max(el, .01), 1), 'MB/s')
    except Exception as e:
        print('FAILED', u.split('/')[2], type(e).__name__, str(e)[:200])
