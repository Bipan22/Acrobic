# Depth Anything V2 (ONNX, CPU) for every plate missing its depth map. Output: DST/d_<name>.npy (float32, 0..1, near=1)
# + a PNG preview in QA. Input size from job.json prep.depth.size (multiples of 14; default 518x924 portrait).
# usage: depth.py MODEL.onnx SRC_DIR DST_DIR QA_DIR W H GLOB
import sys, os, glob, time, numpy as np
from PIL import Image
import onnxruntime as ort

MODEL, SRC, DST, QA = sys.argv[1], sys.argv[2].rstrip('/') + '/', sys.argv[3].rstrip('/') + '/', sys.argv[4].rstrip('/') + '/'
w, h = int(sys.argv[5]), int(sys.argv[6]); PAT = sys.argv[7] if len(sys.argv) > 7 else 'p_*.png'
os.makedirs(DST, exist_ok=True); os.makedirs(QA, exist_ok=True)
so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
S = ort.InferenceSession(MODEL, so); inp = S.get_inputs()[0]
for f in sorted(glob.glob(SRC + PAT)):
    b = os.path.basename(f)[:-4]; out = DST + 'd_' + b + '.npy'
    if os.path.exists(out): continue
    t0 = time.time()
    x = np.asarray(Image.open(f).convert('RGB').resize((w, h), Image.BICUBIC), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    d = S.run(None, {inp.name: x})[0].reshape(h, w)
    d = (d - d.min()) / (d.max() - d.min() + 1e-6)
    np.save(out, d.astype(np.float32)); Image.fromarray((d * 255).astype(np.uint8)).save(QA + 'd_' + b + '.png')
    print('depth %s %.1fs' % (out, time.time() - t0), flush=True)
