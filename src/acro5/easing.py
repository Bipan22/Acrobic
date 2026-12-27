"""Motion maths as pure functions of time. No state, no dt integration at render time.

- cubic_bezier: Remotion / React-Native solver (sample table, Newton, bisection). Text and camera curves.
- spring_step: closed-form unit step response of a damped spring. zeta >= 1 is critically/over damped
  (no overshoot, the default for everything); zeta < 1 gives a directed overshoot + settle.
  Overshoot = exp(-pi*zeta/sqrt(1-zeta^2)): zeta 0.5 -> 16.3 %, 0.7 -> 4.6 %, 0.8 -> 1.5 %.
- log_lerp: zoom interpolated in log space (constant perceived speed; linear scale visibly brakes).
- to_frame: seconds -> integer frame ONCE, half-up (Python's round() is banker's rounding).
"""
from __future__ import annotations

import math

NEWTON_ITERATIONS, NEWTON_MIN_SLOPE, SUBDIV_PREC, SUBDIV_MAX = 4, 0.001, 1e-7, 10
TABLE = 11

# named curves (cubic-bezier control points). Text uses ENTER (no overshoot is possible with y<=1).
CURVES = {
    'enter': (0.16, 1.0, 0.3, 1.0),    # expo-out: fast in, long settle (most common shape in the refs)
    'exit': (0.3, 0.0, 0.8, 0.15),     # accelerate away
    'move': (0.8, 0.0, 0.2, 1.0),      # 80 % influence ease-in-out for object-to-object moves
    'settle': (0.05, 0.7, 0.1, 1.0),
    'in': (0.55, 0.0, 1.0, 0.45),      # accelerate into a transition (whip, zoom-through)
    'linear': (0.0, 0.0, 1.0, 1.0),
}


def cubic_bezier(x1, y1, x2, y2):
    if not (0 <= x1 <= 1 and 0 <= x2 <= 1):
        raise ValueError('bezier x values must be in [0, 1]')

    def A(a1, a2): return 1 - 3 * a2 + 3 * a1
    def B(a1, a2): return 3 * a2 - 6 * a1
    def C(a1): return 3 * a1
    def calc(t, a1, a2): return ((A(a1, a2) * t + B(a1, a2)) * t + C(a1)) * t
    def slope(t, a1, a2): return 3 * A(a1, a2) * t * t + 2 * B(a1, a2) * t + C(a1)

    step = 1 / (TABLE - 1)
    samples = [calc(i * step, x1, x2) for i in range(TABLE)]

    def t_for_x(x):
        start, i = 0.0, 1
        while i != TABLE - 1 and samples[i] <= x:
            start += step
            i += 1
        i -= 1
        dist = (x - samples[i]) / (samples[i + 1] - samples[i])
        guess = start + dist * step
        s = slope(guess, x1, x2)
        if s >= NEWTON_MIN_SLOPE:
            for _ in range(NEWTON_ITERATIONS):
                s = slope(guess, x1, x2)
                if s == 0:
                    return guess
                guess -= (calc(guess, x1, x2) - x) / s
            return guess
        if s == 0:
            return guess
        a, b = start, start + step
        for _ in range(SUBDIV_MAX):
            guess = a + (b - a) / 2
            cx = calc(guess, x1, x2) - x
            if abs(cx) <= SUBDIV_PREC:
                break
            if cx > 0:
                b = guess
            else:
                a = guess
        return guess

    def f(p):
        if p <= 0:
            return 0.0
        if p >= 1:
            return 1.0
        if x1 == y1 and x2 == y2:
            return p
        return calc(t_for_x(p), y1, y2)
    return f


_CACHE: dict = {}


def curve(name_or_pts):
    key = tuple(CURVES[name_or_pts]) if isinstance(name_or_pts, str) else tuple(name_or_pts)
    if key not in _CACHE:
        _CACHE[key] = cubic_bezier(*key)
    return _CACHE[key]


def spring_step(t: float, zeta: float = 1.0, freq_hz: float = 1.0) -> float:
    """Unit step response x(t) of m x'' + c x' + k x = k, x(0)=0, x'(0)=0. Pure function of t (seconds)."""
    if t <= 0:
        return 0.0
    w = 2 * math.pi * freq_hz
    if zeta < 1.0:
        wd = w * math.sqrt(1 - zeta * zeta)
        return 1 - math.exp(-zeta * w * t) * (math.cos(wd * t) + zeta * w / wd * math.sin(wd * t))
    if zeta == 1.0:
        return 1 - math.exp(-w * t) * (1 + w * t)
    r1 = -w * (zeta - math.sqrt(zeta * zeta - 1))
    r2 = -w * (zeta + math.sqrt(zeta * zeta - 1))
    return 1 + (r2 * math.exp(r1 * t) - r1 * math.exp(r2 * t)) / (r1 - r2)


def overshoot_for_zeta(z: float) -> float:
    return 0.0 if z >= 1 else math.exp(-math.pi * z / math.sqrt(1 - z * z))


def settle_time(zeta: float, freq_hz: float, tol: float = 0.02) -> float:
    """First time after which |x-1| stays below tol (numeric, 1 ms steps, max 10 s)."""
    last_out = 0.0
    for i in range(1, 10001):
        t = i / 1000
        if abs(spring_step(t, zeta, freq_hz) - 1) > tol:
            last_out = t
    return last_out


def directed_move(t: float, t0: float, anticipation: float, ant_s: float, zeta: float, freq_hz: float) -> float:
    """Progress (0 -> 1, may overshoot) of an object move starting at t0:
    anticipation (moves -anticipation of the travel backwards, ease-out over ant_s), then a spring from
    there to the target. This is the measured 'with' shape of the Peak reel (lean back, fast, overshoot, settle).
    """
    if t <= t0:
        return 0.0
    u = t - t0
    if anticipation > 0 and u < ant_s:
        e = 1 - (1 - u / ant_s) ** 3
        return -anticipation * e
    u -= ant_s if anticipation > 0 else 0.0
    start = -anticipation
    return start + (1 - start) * spring_step(u, zeta, freq_hz)


def lerp(a, b, t):
    return a + (b - a) * t


def log_lerp(a: float, b: float, t: float) -> float:
    if a <= 0 or b <= 0:
        raise ValueError('zoom must be > 0')
    return math.exp(math.log(a) + (math.log(b) - math.log(a)) * t)


def to_frame(t_s: float, fps: int) -> int:
    """Seconds -> frame, half-up, once. round(42.5) == 42 in Python; this gives 43."""
    return int(math.floor(t_s * fps + 0.5 + 1e-9))


def progress(frame: float, start: float, dur: float) -> float:
    """Half-open [start, start+dur). 0 before, 1 at and after the end."""
    if dur <= 0:
        return 1.0 if frame >= start else 0.0
    return min(1.0, max(0.0, (frame - start) / dur))
