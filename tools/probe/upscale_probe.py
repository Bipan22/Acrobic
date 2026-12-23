import time, os, urllib.request, numpy as np, cv2, torch
from spandrel import ModelLoader
os.makedirs('out', exist_ok=True)
torch.set_num_threads(4)
URL = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth'
urllib.request.urlretrieve(URL, '/tmp/m.pth')
m = ModelLoader().load_from_file('/tmp/m.pth').model.eval()
img = cv2.imread('jobs/scream-test/assets/wall_plate.png')[:, :, ::-1].astype(np.float32) / 255
H, W = img.shape[:2]; T = 256; out = np.zeros((H * 4, W * 4, 3), np.float32); t = time.time()
with torch.inference_mode():
    for y in range(0, H, T):
        for x in range(0, W, T):
            y0, x0 = max(0, y - 16), max(0, x - 16); y1, x1 = min(H, y + T + 16), min(W, x + T + 16)
            r = m(torch.from_numpy(img[y0:y1, x0:x1].copy()).permute(2, 0, 1)[None])[0].permute(1, 2, 0).numpy()
            oy, ox = (y - y0) * 4, (x - x0) * 4; hh, ww = min(T, H - y) * 4, min(T, W - x) * 4
            out[y * 4:y * 4 + hh, x * 4:x * 4 + ww] = r[oy:oy + hh, ox:ox + ww]
el = time.time() - t
o2 = cv2.resize(np.clip(out, 0, 1), (W * 2, H * 2), interpolation=cv2.INTER_AREA)
cv2.imwrite('out/wall_x2.png', (o2[:, :, ::-1] * 255).astype(np.uint8))
cv2.imwrite('out/crop_before.png', cv2.resize(cv2.imread('jobs/scream-test/assets/wall_plate.png')[500:756, 200:456], (512, 512), interpolation=cv2.INTER_CUBIC))
cv2.imwrite('out/crop_after.png', (o2[1000:1512, 400:912, ::-1] * 255).astype(np.uint8))
print('realesr-general-x4v3', W, 'x', H, '->', W * 2, 'x', H * 2, 'in', round(el, 1), 's on 4 threads')
