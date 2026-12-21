# Content-hash key of the audio build (mix + master). A picture-only edit leaves it unchanged, so the stems and master
# are restored from the cache; a mix tweak changes it without touching any picture block.
import os, sys, json, glob, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg
J = jobcfg.load(); D = jobcfg.job_dir(); E = jobcfg.ENGINE
fh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
files = [D + J['audio']['mix'], D + 'vo_full.wav', D + 'words.json', E + '/master.sh', jobcfg.REPO + '/pins.json']
files += sorted(glob.glob(D + 'audio/**/*', recursive=True)) + sorted(glob.glob(os.environ.get('SFXLIB', D + 'sfxlib') + '/**/*', recursive=True))
h = hashlib.sha256(json.dumps([J.get('audio'), J['frames'], J['fps'], J.get('vo', {}).get('offset')], sort_keys=True).encode())
for f in files:
    if os.path.isfile(f): h.update(f.replace(D, '').encode()); h.update(fh(f).encode())
print(h.hexdigest()[:32])
