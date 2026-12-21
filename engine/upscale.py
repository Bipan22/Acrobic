# Real-ESRGAN general-x4v3 (ONNX, CPU) upscale, Lanczos down to the target width. Alpha upscaled separately (Lanczos).
# Only builds outputs that are missing. Runs one image per process (onnx intra-op 1 thread) across all vCPUs.
# usage: upscale.py MODEL.onnx SRC_DIR DST_DIR WIDTH GLOB [GLOB...]
import sys, os, glob, time, numpy as np, multiprocessing as mp
from PIL import Image

MODEL, SRC, DST, TW = sys.argv[1], sys.argv[2].rstrip('/') + '/', sys.argv[3].rstrip('/') + '/', int(sys.argv[4])
PATS = sys.argv[5:] or ['*.png']
S = None


def up(rgb, tile=256, pad=12):
    h, w, _ = rgb.shape
    out = np.zeros((h * 4, w * 4, 3), np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad); y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            r = S.run(None, {S.get_inputs()[0].name: rgb[y0:y1, x0:x1].transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0)
            yy, xx = (y - y0) * 4, (x - x0) * 4; th, tw = min(tile, h - y) * 4, min(tile, w - x) * 4
            out[y * 4:y * 4 + th, x * 4:x * 4 + tw] = r[yy:yy + th, xx:xx + tw]
    return np.clip(out, 0, 1)


def one(src):
    global S
    import onnxruntime as ort
    if S is None:
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        S = ort.InferenceSession(MODEL, so)
    t0 = time.time(); dst = DST + os.path.basename(src)
    im = Image.open(src); al = im.getchannel('A') if im.mode == 'RGBA' else None
    o = Image.fromarray((up(np.asarray(im.convert('RGB'), np.float32) / 255) * 255 + .5).astype(np.uint8))
    th = int(round(o.height * TW / o.width)); o = o.resize((TW, th), Image.LANCZOS)
    if al is not None: o.putalpha(al.resize((TW, th), Image.LANCZOS))
    o.save(dst + '.tmp.png'); os.replace(dst + '.tmp.png', dst)
    return dst, time.time() - t0


if __name__ == '__main__':
    os.makedirs(DST, exist_ok=True)
    todo = sorted({f for p in PATS for f in glob.glob(SRC + p) if not os.path.exists(DST + os.path.basename(f))})
    print('upscale: %d to do' % len(todo), flush=True)
    with mp.get_context('fork').Pool(os.cpu_count()) as P:
        for d, s in P.imap_unordered(one, todo): print('sr %s %.1fs' % (d, s), flush=True)
