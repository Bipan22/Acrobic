# Plain auto-generated CREDITS.txt from the job's asset list (job.json "credits" entries + manifest.json files).
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir()
L = ['%s - credits (auto-generated from the job asset list)' % J.get('title', J['slug']), '']
cr = J.get('credits', {})
for sec in ('voice', 'music', 'sfx', 'fonts', 'images', 'models'):
    items = cr.get(sec)
    if sec == 'voice' and not items and 'vo' in J: items = ['Microsoft Edge neural TTS voice %s (rate %s), via edge-tts' % (J['vo'].get('voice'), J['vo'].get('rate'))]
    if sec == 'fonts' and not items: items = sorted(os.listdir(jobcfg.REPO + '/fonts'))
    if not items: continue
    L.append(sec.upper() + ':'); L += ['  - ' + x for x in items]; L.append('')
if os.path.exists(D + 'manifest.json'):
    M = json.load(open(D + 'manifest.json'))
    L.append('JOB ASSET FILES: %d (release %s)' % (len(M.get('files', [])), M.get('release', '')))
open(D + 'CREDITS.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
