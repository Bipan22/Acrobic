"""Asset preparation on GitHub, cached by content: upscaling and cut-outs, plus the licence record.

jobs/<slug>/assets.json lists every file in assets/ with where it came from and its licence (the run stops if a
file is missing from the list), and optional operations:
  "upscale": "esrgan2"   Real-ESRGAN general x4v3 (BSD-3), light denoise, delivered at 2x - objects, faces, props
             "lanczos2"  Lanczos 2x + gentle unsharp - textures (ESRGAN smooths fabric/paper/wall grain into paint)
  "cutout":  "birefnet-general" | "birefnet-portrait"  (MIT, via rembg) - people and objects off their background
Results are cached by (file bytes, operations, version): changing one image re-prepares only that image."""
import hashlib, json, os, time
import numpy as np

VERSION = 'prep-v1'
COST = {'esrgan2': 30.0, 'lanczos2': 1.0, 'birefnet-general': 22.0, 'birefnet-portrait': 22.0, 'u2net': 2.0}


def manifest(job_dir):
    p = os.path.join(job_dir, 'assets.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def licence_problems(job_dir):
    m = manifest(job_dir); bad = []
    adir = os.path.join(job_dir, 'assets')
    for f in sorted(os.listdir(adir)) if os.path.isdir(adir) else []:
        if f.startswith('.'): continue
        e = m.get(f)
        if not e or not e.get('source') or not e.get('licence'):
            bad.append(f)
    return bad


def tasks(job_dir):
    out = []
    for name, e in manifest(job_dir).items():
        ops = {k: e[k] for k in ('upscale', 'cutout', 'denoise') if e.get(k)}
        if not ops: continue
        path = os.path.join(job_dir, 'assets', name)
        h = hashlib.blake2b(open(path, 'rb').read(), digest_size=12)
        h.update(json.dumps([ops, VERSION], sort_keys=True).encode())
        out.append({'name': name, 'ops': ops, 'key': h.hexdigest(),
                    'cost': sum(COST.get(v, 5.0) for k, v in ops.items() if k != 'denoise')})
    return out


def _esrgan(img, strength):
    import torch, urllib.request
    from spandrel import ModelLoader
    torch.set_num_threads(os.cpu_count() or 4)
    d = os.path.expanduser('~/.cache/acro-models'); os.makedirs(d, exist_ok=True)
    base = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/'
    sds = []
    for f in ('realesr-general-x4v3.pth', 'realesr-general-wdn-x4v3.pth'):
        p = os.path.join(d, f)
        if not os.path.exists(p): urllib.request.urlretrieve(base + f, p)
        sd = torch.load(p, map_location='cpu'); sds.append(sd.get('params', sd))
    # Real-ESRGAN's own denoise control: blend the denoising and the non-denoising weights
    sd = {k: strength * sds[0][k] + (1 - strength) * sds[1][k] for k in sds[0]}
    m = ModelLoader().load_from_state_dict(sd).model.eval()
    rgb = img[..., :3]; H, W = rgb.shape[:2]; T = 256; P = 16
    out = np.zeros((H * 4, W * 4, 3), np.float32)
    with torch.inference_mode():
        for y in range(0, H, T):
            for x in range(0, W, T):
                y0, x0 = max(0, y - P), max(0, x - P); y1, x1 = min(H, y + T + P), min(W, x + T + P)
                r = m(torch.from_numpy(np.ascontiguousarray(rgb[y0:y1, x0:x1])).permute(2, 0, 1)[None])[0]
                r = r.permute(1, 2, 0).numpy()
                hh, ww = min(T, H - y) * 4, min(T, W - x) * 4
                out[y * 4:y * 4 + hh, x * 4:x * 4 + ww] = r[(y - y0) * 4:(y - y0) * 4 + hh, (x - x0) * 4:(x - x0) * 4 + ww]
    return np.clip(out, 0, 1)


def run_task(job_dir, t, out_dir):
    import cv2
    from PIL import Image
    t0 = time.time()
    im = Image.open(os.path.join(job_dir, 'assets', t['name']))
    has_alpha = im.mode in ('RGBA', 'LA') or 'transparency' in im.info
    a = np.asarray(im.convert('RGBA')).astype(np.float32) / 255
    ops = t['ops']
    if ops.get('cutout'):
        from rembg import remove, new_session
        cut = remove(Image.fromarray((a[..., :3] * 255).astype(np.uint8)), session=new_session(ops['cutout']))
        a[..., 3] = np.asarray(cut)[..., 3].astype(np.float32) / 255; has_alpha = True
    up = ops.get('upscale')
    if up:
        H, W = a.shape[:2]
        if up == 'esrgan2':
            rgb = _esrgan(a, float(ops.get('denoise', 0.25)))
            rgb = cv2.resize(rgb, (W * 2, H * 2), interpolation=cv2.INTER_AREA)
        elif up == 'lanczos2':
            rgb = cv2.resize(a[..., :3], (W * 2, H * 2), interpolation=cv2.INTER_LANCZOS4)
            bl = cv2.GaussianBlur(rgb, (0, 0), 1.2); rgb = np.clip(rgb + 0.35 * (rgb - bl), 0, 1)
        else:
            raise SystemExit(f'unknown upscale {up!r}')
        al = cv2.resize(a[..., 3], (W * 2, H * 2), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        a = np.dstack([rgb, al])
    out = (a * 255 + 0.5).astype(np.uint8)
    Image.fromarray(out if has_alpha else out[..., :3]).save(os.path.join(out_dir, t['key'] + '.png'), optimize=False)
    return time.time() - t0


def install(job_dir, cache_dir):
    """Copy cached results to jobs/<slug>/prepared/<name> (as PNG) for the scene to load."""
    import shutil
    pdir = os.path.join(job_dir, 'prepared'); os.makedirs(pdir, exist_ok=True)
    missing = []
    for t in tasks(job_dir):
        src = os.path.join(cache_dir, t['key'] + '.png')
        if os.path.exists(src): shutil.copy2(src, os.path.join(pdir, os.path.splitext(t['name'])[0] + '.png'))
        else: missing.append(t['name'])
    return missing


def asset(job_dir, name):
    """What scenes call: the prepared version when there is one, else the original."""
    p = os.path.join(job_dir, 'prepared', os.path.splitext(name)[0] + '.png')
    return p if os.path.exists(p) else os.path.join(job_dir, 'assets', name)
