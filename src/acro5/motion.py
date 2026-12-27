"""Per-frame tracks for camera and elements, computed ONCE at compile and stored in the timeline.

Render workers only read these arrays (render is a pure function of (timeline, frame)); nothing here runs
per frame on a runner. That also makes the follow-through pendulum (an ODE) deterministic and seekable.
"""
from __future__ import annotations

import math

import numpy as np

from . import easing as E


def element_tracks(el: dict, frames: np.ndarray, fps: int, W: int, H: int) -> dict:
    """el: baked element dict with motion events already resolved to frames.
    Returns x, y (px, frame coords at camera rest), scale (multiplier), rot (deg) per frame."""
    n = len(frames)
    t = frames / fps
    x = np.full(n, el['at'][0] * W, np.float64)
    y = np.full(n, el['at'][1] * H, np.float64)
    sc = np.ones(n)
    rot = np.full(n, float(el.get('rot_deg', 0.0)))
    # positional events in time order; each starts from where the previous one ended
    cur = np.array([el['at'][0] * W, el['at'][1] * H])
    pos_events = sorted([m for m in el['motion'] if m['kind'] in ('enter', 'move', 'exit')], key=lambda m: m['frame'])
    if pos_events and pos_events[0]['kind'] == 'enter':
        cur = np.array([pos_events[0]['from'][0] * W, pos_events[0]['from'][1] * H])
        x[:] = cur[0]
        y[:] = cur[1]
    for m in pos_events:
        t0 = m['frame'] / fps
        if m['kind'] == 'enter':
            src = np.array([m['from'][0] * W, m['from'][1] * H])
            dst = np.array([el['at'][0] * W, el['at'][1] * H])
            p = np.array([E.directed_move(tt, t0, m['anticipation'], m['ant_s'], m['zeta'], m['freq_hz']) for tt in t])
        else:
            src = cur.copy()
            dst = np.array([m['to'][0] * W, m['to'][1] * H])
            f = E.curve(m['curve'])
            p = np.array([f(E.progress(tt, t0, m['dur_s'])) for tt in t])
        act = t >= t0
        x[act] = src[0] + (dst[0] - src[0]) * p[act]
        y[act] = src[1] + (dst[1] - src[1]) * p[act]
        cur = dst
    for kind, arr, key, log in (('scale', sc, 'to', True), ('rotate', rot, 'to_deg', False)):
        ev = sorted([m for m in el['motion'] if m['kind'] == kind], key=lambda m: m['frame'])
        v0 = arr[0]
        for m in ev:
            t0 = m['frame'] / fps
            f = E.curve(m['curve'])
            p = np.array([f(E.progress(tt, t0, m['dur_s'])) for tt in t])
            act = t >= t0
            if log:
                arr[act] = np.exp(np.log(v0) + (np.log(m[key]) - np.log(v0)) * p[act])
            else:
                arr[act] = v0 + (m[key] - v0) * p[act]
            v0 = m[key]
    for m in el['motion']:
        if m['kind'] == 'bob':
            ph = float(el.get('phase', 0.0))     # drawn at compile from the seed (never Python's hash())
            x += m['amp'][0] * W * np.sin(2 * math.pi * m['hz'] * t + ph)
            y += m['amp'][1] * H * np.sin(2 * math.pi * m['hz'] * t + ph + 1.1)
    return {'x': x, 'y': y, 'scale': sc, 'rot': rot}


def pendulum(pivot_x: np.ndarray, pivot_y: np.ndarray, fps: int, length_px: float, freq_hz: float, zeta: float,
             max_deg: float, gain: float = 1.0, sub: int = 8) -> np.ndarray:
    """Follow-through angle (deg) of a part hanging from a moving pivot: theta'' = -w0^2 sin(theta)
    - 2 zeta w0 theta' - (a_x cos(theta) + a_y sin(theta)) / L. Driven by the parent's acceleration, so it
    swings after the parent stops (lower frequency than the primary motion). Soft-capped to max_deg."""
    n = len(pivot_x)
    if n < 3:
        return np.zeros(n)
    dt = 1.0 / (fps * sub)
    tf = np.arange(n)
    ts = np.arange(n * sub) / sub
    px = np.interp(ts, tf, pivot_x)
    py = np.interp(ts, tf, pivot_y)
    ax = np.gradient(np.gradient(px, dt), dt) * gain
    ay = np.gradient(np.gradient(py, dt), dt) * gain
    w0 = 2 * math.pi * freq_hz
    L = max(length_px, 1.0)
    th = om = 0.0
    out = np.zeros(n * sub)
    for i in range(n * sub):
        al = -w0 * w0 * math.sin(th) - 2 * zeta * w0 * om - (ax[i] * math.cos(th) + ay[i] * math.sin(th)) / L
        om += al * dt
        th += om * dt
        out[i] = th
    lim = math.radians(max_deg)
    out = lim * np.tanh(out / lim)            # soft cap: no hard clamp kink
    return np.degrees(out[::sub])


def camera_tracks(keys: list[dict], frames: np.ndarray, fps: int, drift: dict, shakes: list[dict], seed: int) -> dict:
    """keys: [{'frame', 'zoom', 'pan', 'roll_deg', 'curve', 'spring'}] sorted by frame.
    Zoom is interpolated in LOG space; spring keys overshoot and settle into their value."""
    n = len(frames)
    t = frames / fps
    zoom = np.full(n, keys[0]['zoom'])
    panx = np.full(n, keys[0]['pan'][0])
    pany = np.full(n, keys[0]['pan'][1])
    roll = np.full(n, keys[0]['roll_deg'])
    for a, b in zip(keys, keys[1:]):
        ta, tb = a['frame'] / fps, b['frame'] / fps
        if b['spring']:
            prog = np.array([E.spring_step(tt - ta, b['spring']['zeta'], b['spring']['freq_hz']) for tt in t])
        else:
            f = E.curve(b['curve'])
            prog = np.array([f(E.progress(tt, ta, max(tb - ta, 1e-6))) for tt in t])
        act = t >= ta
        zoom[act] = np.exp(math.log(a['zoom']) + (math.log(b['zoom']) - math.log(a['zoom'])) * prog[act])
        panx[act] = a['pan'][0] + (b['pan'][0] - a['pan'][0]) * prog[act]
        pany[act] = a['pan'][1] + (b['pan'][1] - a['pan'][1]) * prog[act]
        roll[act] = a['roll_deg'] + (b['roll_deg'] - a['roll_deg']) * prog[act]
    rng = np.random.default_rng([seed, 7])
    ph = rng.random(2) * 2 * math.pi
    offx = drift['amp_px'] * np.sin(2 * math.pi * drift['hz'] * t + ph[0])
    offy = drift['amp_px'] * 0.6 * np.sin(2 * math.pi * drift['hz'] * 0.77 * t + ph[1])
    for s in shakes:
        t0 = s['frame'] / fps
        u = np.clip(t - t0, 0, None)
        env = np.where(t >= t0, np.exp(-u / (s['decay_s'] / 3.0)), 0.0)
        offx += s['amp_px'] * env * np.sin(2 * math.pi * s['hz'] * u)
        offy += s['amp_px'] * 0.7 * env * np.sin(2 * math.pi * s['hz'] * 1.13 * u + 0.9)
    return {'zoom': zoom, 'panx': panx, 'pany': pany, 'roll': roll, 'offx': offx, 'offy': offy}


def whip_profile(frames_in: int, frames_out: int, peak_px: float):
    """Camera whip = a rotation-velocity spike. Velocity ramps cubic-in to the peak at the cut, cubic-out after.
    Returns (offsets_before[frames_in], vel_before, offsets_after[frames_out], vel_after) in px, where the
    offsets are the world displacement added to every layer (rotation: all depths move together)."""
    vin = np.array([peak_px * ((i + 1) / frames_in) ** 3 for i in range(frames_in)])
    oin = np.cumsum(vin)
    vout = np.array([peak_px * (1 - (i + 1) / (frames_out + 1)) ** 3 for i in range(frames_out)])
    rem = np.cumsum(vout[::-1])[::-1]          # distance still to travel when arriving
    oout = -rem
    return oin, vin, oout, vout
