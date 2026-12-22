# Cut-outs on the runner. Default "greenkey": excess-green keyer + despill + 1 px erode + 0.7 px feather for sprites
# generated on chroma green (port of gymbans/prep.py). "rembg": any background, rembg session (birefnet-general-lite /
# isnet-general-use / u2net) on CPU ONNX, then the same edge clean. Sheets with several figures are split by component.
# job.json prep.cutout: {"src": "raw_sr", "dst": "sprites", "glob": "s_*.png", "method": "greenkey",
#                        "split": {"s_judges": ["judge1","judge2","judge3"]}, "crop_rows": {"s_judges": 1222}, "rembg_model": "..."}
# Only builds sprites that are missing. Name: s_<name>.png -> <name>.png
import sys, os, glob, json, numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobcfg

J = jobcfg.load(); D = jobcfg.job_dir(); C = J['prep']['cutout']
SRC = D + C.get('src', 'raw_sr') + '/'; DST = D + C.get('dst', 'sprites') + '/'
SPLIT = C.get('split', {}); ROWS = C.get('crop_rows', {})
os.makedirs(DST, exist_ok=True)
_sess = None


def greenkey(a, hard=34, soft=6):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(r, b); ex = g - mx
    al = np.ones(r.shape, np.float32) * 255
    al[ex > hard] = 0
    part = (ex > soft) & (ex <= hard)
    al[part] *= np.clip(1 - (ex[part] - soft) / (hard - soft), 0, 1)
    out = a.copy(); out[..., 1] = np.where(ex > 0, mx + np.minimum(ex, 0), g)
    return out, al


def rembg_alpha(path):
    global _sess
    from rembg import remove, new_session
    if _sess is None: _sess = new_session(C.get('rembg_model', 'birefnet-general-lite'))
    return np.asarray(remove(Image.open(path).convert('RGB'), session=_sess, post_process_mask=True)).astype(np.float32)[..., 3]


def key(path):
    a = np.asarray(Image.open(path).convert('RGB')).astype(np.float32)
    if C.get('method', 'greenkey') == 'rembg':
        out, al = a.copy(), rembg_alpha(path)
    else:
        out, al = greenkey(a)
    m = ndimage.binary_erosion(al > 10, iterations=1); al[~m] = 0
    al = ndimage.gaussian_filter(al, .7)
    return np.dstack([out, al]).clip(0, 255).astype(np.uint8)


def comps(rgba, minfrac=.03):
    m = rgba[..., 3] > 40
    lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=6))
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = [i + 1 for i in range(n) if sizes[i] >= sizes.max() * minfrac]
    out = []
    for i in keep:
        ys, xs = np.where(lab == i); out.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, lab == i))
    return sorted(out, key=lambda c: c[0])


def save_crop(rgba, box, mask, name, pad=6):
    x0, y0, x1, y1 = box
    im = rgba.copy(); im[..., 3] = (im[..., 3] * mask).astype(np.uint8)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad); x1, y1 = min(im.shape[1], x1 + pad), min(im.shape[0], y1 + pad)
    Image.fromarray(im[y0:y1, x0:x1]).save(DST + name + '.png'); print('cutout', name, x1 - x0, y1 - y0, flush=True)


for f in sorted(glob.glob(SRC + C.get('glob', 's_*.png'))):
    n = os.path.basename(f)[:-4]
    names = SPLIT.get(n, [n[2:] if n.startswith('s_') else n])
    if all(os.path.exists(DST + x + '.png') for x in names): continue
    rgba = key(f)
    if n in ROWS: rgba = rgba[:ROWS[n]]
    cs = comps(rgba)
    if n in SPLIT:
        for c, nm in zip(cs, SPLIT[n]): save_crop(rgba, c[:4], c[4], nm)
    else:
        m = np.zeros(rgba.shape[:2], bool)
        for c in cs: m |= c[4]
        ys, xs = np.where(m); save_crop(rgba, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), m, names[0])
