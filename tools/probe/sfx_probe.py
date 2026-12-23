import time, remotezip, subprocess, os
URLS = ['https://downloads.sonniss.com/Sonniss.com-GDC2026-GameAudioBundle1of5.zip']
for u in URLS:
    t = time.time()
    try:
        with remotezip.RemoteZip(u, headers={'User-Agent': 'Mozilla/5.0'}) as z:
            names = z.namelist(); print('remotezip OK', len(names), 'entries', round(time.time() - t, 1), 's')
            wav = sorted([i for i in z.infolist() if i.filename.lower().endswith('.wav')], key=lambda i: i.file_size)[0]
            t = time.time(); z.extract(wav, '/tmp/x'); print('fetched one file', wav.file_size, 'bytes in', round(time.time() - t, 1), 's')
    except Exception as e:
        print('remotezip FAILED', type(e).__name__, str(e)[:200])
# Google Drive mirror (official, listed on gdc.sonniss.com): time a partial download
t = time.time()
p = subprocess.Popen(['gdown', '--fuzzy', 'https://drive.google.com/file/d/1XL8zDflfC86Asd4D7G1T5N1DJ6hNLQVc/view', '-O', '/tmp/p5.zip'],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try: out = p.communicate(timeout=90)[0]
except subprocess.TimeoutExpired: p.kill(); out = p.communicate()[0]
sz = os.path.getsize('/tmp/p5.zip') if os.path.exists('/tmp/p5.zip') else 0
print('gdrive bytes', sz, 'in', round(time.time() - t, 1), 's'); print(out[-600:])
