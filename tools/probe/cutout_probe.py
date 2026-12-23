import time, os, urllib.request
from PIL import Image
from rembg import remove, new_session
os.makedirs('out', exist_ok=True)
URL = 'https://upload.wikimedia.org/wikipedia/commons/thumb/2/2e/Edvard_Munch_1933-2.jpg/960px-Edvard_Munch_1933-2.jpg'
req = urllib.request.Request(URL, headers={'User-Agent': 'AcrobicProbe/1.0 (github.com/Bipan22/Acrobic)'})
open('/tmp/p.jpg', 'wb').write(urllib.request.urlopen(req, timeout=60).read())
im = Image.open('/tmp/p.jpg').convert('RGB'); print('input', im.size)
for model in ['u2net', 'isnet-general-use', 'birefnet-general', 'birefnet-portrait']:
    try:
        s = new_session(model); t = time.time(); out = remove(im, session=s); el = time.time() - t
        out.save(f'out/{model}.png'); print(model, 'ok', round(el, 1), 's')
    except Exception as e: print(model, 'FAILED', str(e)[:200])
