"""Colour: one working space (linear-light sRGB/BT.709 primaries), explicit conversions at the edges.

In  : stills are sRGB (PIL decode, ICC ignored -> documented), footage is decoded by ffmpeg with an explicit
      BT.709 matrix (never OpenCV, which decodes with BT.601: audit C2).
Work: float32 linear light (blends, blurs, motion blur, dissolves are physically right: audit R3).
Out : sRGB-encoded 8-bit after dithering, then ffmpeg converts with an EXPLICIT bt709 matrix in the filter
      graph and writes all four tags (audit C1: tags alone are wrong on ffmpeg 7.0.2).
Also: the house colour rule (no orange / yellow / gold / amber in text or graphics) as a function.
"""
from __future__ import annotations

import colorsys
import re

import numpy as np

HEX = re.compile(r'^#[0-9A-Fa-f]{6}$')

# 8-bit sRGB -> linear lookup (exact, no per-pixel pow on the hot path)
_LUT = np.array([(c / 255) / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4
                 for c in range(256)], np.float32)


def srgb8_to_linear(img_u8: np.ndarray) -> np.ndarray:
    return _LUT[img_u8]


def srgb_to_linear(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def hex_rgb(h: str) -> tuple[int, int, int]:
    if not HEX.match(h):
        raise ValueError(f'colour must be #RRGGBB, got {h!r}')
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def hex_linear(h: str) -> np.ndarray:
    return srgb_to_linear(np.array(hex_rgb(h), np.float32) / 255.0)


# ---------- house rule: no orange / yellow / gold / amber in text or graphics ----------
# lolly 13 Nov 2026: "never offer orange or yellow (or gold/amber)". Hue window 18-72 deg (HSV) covers
# amber #FFA23A (32), gold #FFC14D (41), warm yellow #FFE15C (51), orange #FF8C00 (33). Low-saturation
# warm whites (ivory #F4EEE3, S = 7 %) are not "a colour" and pass. Coral #FF5A4E (4 deg) passes.
BANNED_HUE = (18.0, 72.0)
BANNED_MIN_SAT = 0.25
BANNED_MIN_VAL = 0.30


def banned_warm(h: str) -> bool:
    r, g, b = (c / 255 for c in hex_rgb(h))
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    return BANNED_HUE[0] <= hue * 360 <= BANNED_HUE[1] and sat >= BANNED_MIN_SAT and val >= BANNED_MIN_VAL


# ---------- contrast (WCAG 2 relative luminance) ----------
def rel_lum(h: str) -> float:
    lin = hex_linear(h)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def rel_lum_linear(rgb_lin) -> float:
    rgb_lin = np.asarray(rgb_lin, np.float32)
    return float(0.2126 * rgb_lin[0] + 0.7152 * rgb_lin[1] + 0.0722 * rgb_lin[2])


def contrast_ratio(la: float, lb: float) -> float:
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# ---------- CIE Lab + CIEDE2000 (QA colour gate) ----------
def srgb8_to_lab(rgb) -> np.ndarray:
    c = np.asarray(rgb, np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de2000(lab1, lab2) -> float:
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = h2p - h1p
    if C1p * C2p == 0:
        dhp = 0
    elif dhp > 180:
        dhp -= 360
    elif dhp < -180:
        dhp += 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    else:
        hbp = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-((hbp - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return float(np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh)))


# ---------- ffmpeg colour arguments (single source of truth) ----------
ENCODE_VF = ('scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,'
             'setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv')
TAG_ARGS = ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
DECODE_VF = 'scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,format=rgb24'
