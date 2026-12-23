"""Real footage lane: a clip placed full-frame (screen space), trimmed to the seconds the cut needs.
Frames are read on demand (seek per frame, cached by source frame index), cropped to cover 9:16."""
import numpy as np, cv2
from .film import Layer, W, H


class _Clip:
    def __init__(self, path):
        self.path = path; self.cap = None; self.cache = {}
        c = cv2.VideoCapture(path)
        self.fps = c.get(cv2.CAP_PROP_FPS) or 30.0; self.n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        c.release()

    def frame(self, idx):
        idx = max(0, min(self.n - 1, idx))
        if idx in self.cache: return self.cache[idx]
        if self.cap is None: self.cap = cv2.VideoCapture(self.path)
        if int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != idx: self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = self.cap.read()
        if not ok: raise RuntimeError(f'cannot read frame {idx} of {self.path}')
        h, w = bgr.shape[:2]; s = max(W / w, H / h)
        im = cv2.resize(bgr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        y0, x0 = (im.shape[0] - H) // 2, (im.shape[1] - W) // 2
        im = im[y0:y0 + H, x0:x0 + W, ::-1].astype(np.float32) / 255
        out = np.concatenate([im, np.ones(im.shape[:2] + (1,), np.float32)], -1)
        if len(self.cache) > 8: self.cache.clear()
        self.cache[idx] = out
        return out


def video_layer(name, path, start, end, src_in=0.0, speed=1.0, x=540, y=960, z=-200, **kw):
    clip = _Clip(path)
    def content(t):
        idx = int(round((src_in + (t - start) * speed) * clip.fps))
        return clip.frame(idx), ('v', idx)
    return Layer(name, content, start=start, end=end, x=x, y=y, z=z, ppu=1.0, screen=True, mblur=False, dof=False,
                 role='footage', **kw)
