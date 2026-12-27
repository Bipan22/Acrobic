"""2D affine geometry shared by compile (checks) and render (drawing), so both see the same picture.

Frame coordinates: pixels of the output frame at camera rest. A layer at depth d sees the camera as
zoom**d (log-space parallax) and pan*d; roll, whip, shake and drift are camera ROTATION-like moves, so they
move every depth equally (the prototype found that per-depth whips leave the far plate sharp and show the cut).
"""
from __future__ import annotations

import math

import numpy as np


def mat(a, b, c, d, e, f) -> np.ndarray:
    return np.array([[a, b, c], [d, e, f], [0.0, 0.0, 1.0]])


def translate(tx, ty):
    return mat(1, 0, tx, 0, 1, ty)


def scale(sx, sy=None):
    return mat(sx, 0, 0, 0, sx if sy is None else sy, 0)


def rotate(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return mat(c, -s, 0, s, c, 0)


def camera_matrix(cam: dict, i: int, depth: float, W: int, H: int, extra_off=(0.0, 0.0)) -> np.ndarray:
    """cam: per-frame camera arrays (zoom, panx, pany, roll, offx, offy); i: index into them."""
    z = cam['zoom'][i] ** depth
    cx, cy = W / 2, H / 2
    px, py = cam['panx'][i] * W * depth, cam['pany'][i] * H * depth
    ox = cam['offx'][i] + extra_off[0]
    oy = cam['offy'][i] + extra_off[1]
    return translate(cx + ox, cy + oy) @ rotate(cam['roll'][i]) @ scale(z) @ translate(-cx - px, -cy - py)


def element_matrix(x, y, s, rot_deg, flip, src_w, src_h) -> np.ndarray:
    """Source-image pixels -> frame pixels for an element centred at (x, y)."""
    return translate(x, y) @ rotate(rot_deg) @ scale(-s if flip else s, s) @ translate(-src_w / 2, -src_h / 2)


def pivot_matrix(px, py, theta_deg) -> np.ndarray:
    """Rotate source-image pixels about a pivot (follow-through, joints)."""
    return translate(px, py) @ rotate(theta_deg) @ translate(-px, -py)


def apply(M: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return (M[:2, :2] @ pts.T).T + M[:2, 2]


def rect_corners(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
