"""Keyframes and easing. Every value is a pure function of time (seconds), so any frame can be
rendered on any machine in any order (needed for cost-balanced distribution)."""
import math

def linear(u): return u
def cubic_in(u): return u * u * u
def cubic_out(u): return 1 - (1 - u) ** 3
def cubic_inout(u): return 4 * u ** 3 if u < .5 else 1 - (-2 * u + 2) ** 3 / 2
def expo_out(u): return 1.0 if u >= 1 else 1 - 2 ** (-10 * u)
def expo_in(u): return 0.0 if u <= 0 else 2 ** (10 * u - 10)
def expo_inout(u):
    if u <= 0: return 0.0
    if u >= 1: return 1.0
    return 2 ** (20 * u - 10) / 2 if u < .5 else (2 - 2 ** (-20 * u + 10)) / 2
def quint_out(u): return 1 - (1 - u) ** 5
def back_out(u, s=1.70158): u -= 1; return u * u * ((s + 1) * u + s) + 1
def spring(u, zeta=0.42, w=11.0):
    """Damped spring settle: overshoots then settles (measured on refs: frames land, overshoot, settle ~0.5 s)."""
    if u >= 1: return 1.0
    wd = w * math.sqrt(1 - zeta * zeta)
    return 1 - math.exp(-zeta * w * u) * (math.cos(wd * u) + zeta * w / wd * math.sin(wd * u))
def hold(u): return 0.0 if u < 1 else 1.0

EASE = {k: v for k, v in globals().items() if callable(v) and not k.startswith('_') and k not in ('EASE',)}


class Track:
    """Keys: list of (time, value, ease_into_this_key). Values may be numbers or tuples."""
    def __init__(self, keys):
        self.keys = sorted(keys, key=lambda k: k[0])
        for i in range(1, len(self.keys)):
            if self.keys[i][0] <= self.keys[i - 1][0]:  # keys computed from word times may coincide: nudge
                self.keys[i] = (self.keys[i - 1][0] + 1e-3,) + tuple(self.keys[i][1:])

    def __call__(self, t):
        k = self.keys
        if t <= k[0][0]: return k[0][1]
        if t >= k[-1][0]: return k[-1][1]
        for i in range(1, len(k)):
            if t <= k[i][0]:
                t0, v0 = k[i - 1][0], k[i - 1][1]
                t1, v1 = k[i][0], k[i][1]
                e = k[i][2] if len(k[i]) > 2 else 'cubic_inout'
                f = EASE[e] if isinstance(e, str) else e
                u = f((t - t0) / (t1 - t0))
                if isinstance(v0, tuple):
                    return tuple(a + (b - a) * u for a, b in zip(v0, v1))
                return v0 + (v1 - v0) * u
        return k[-1][1]


def val(p, t):
    return p(t) if callable(p) else p


def K(*keys):
    return Track(list(keys))
