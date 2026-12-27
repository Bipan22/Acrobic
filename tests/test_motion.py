"""Springs, easing, log zoom, frame snapping, follow-through: the motion maths the renderer trusts."""
import math

import numpy as np

from acro5 import easing as E
from acro5 import motion as M


def numeric_overshoot(z, f=1.0):
    return max(E.spring_step(i / 1000, z, f) for i in range(1, 8000)) - 1


def test_spring_overshoot_matches_formula():
    for z in (0.4, 0.5, 0.7, 0.8):
        assert abs(numeric_overshoot(z) - E.overshoot_for_zeta(z)) < 2e-3


def test_named_overshoots():
    assert abs(E.overshoot_for_zeta(0.5) - 0.163) < 1e-3     # Remotion's default spring
    assert abs(E.overshoot_for_zeta(0.7) - 0.046) < 1e-3     # our default cap for objects


def test_critically_damped_never_overshoots_and_settles():
    xs = [E.spring_step(i / 100, 1.0, 1.5) for i in range(0, 400)]
    assert max(xs) <= 1.0 + 1e-9
    assert all(b >= a - 1e-12 for a, b in zip(xs, xs[1:]))
    assert abs(xs[-1] - 1) < 1e-3
    assert max(E.spring_step(i / 100, 1.6, 1.5) for i in range(400)) <= 1.0 + 1e-9   # over-damped too


def test_spring_is_pure_and_starts_at_rest():
    assert E.spring_step(0, 0.5, 1) == 0.0
    assert E.spring_step(0.37, 0.6, 1.2) == E.spring_step(0.37, 0.6, 1.2)
    h = 1e-5
    assert abs((E.spring_step(h, 0.6, 1.2) - E.spring_step(0, 0.6, 1.2)) / h) < 1e-2   # zero initial velocity


def test_directed_move_anticipates_then_overshoots_then_settles():
    p = [E.directed_move(i / 100, 0.0, 0.12, 0.18, 0.55, 0.7) for i in range(0, 600)]
    assert min(p[:25]) < -0.10                 # leans back first
    assert max(p) > 1.05                       # overshoots
    assert abs(p[-1] - 1) < 0.02               # settles


def test_text_curve_never_overshoots():
    f = E.curve('enter')
    vals = [f(i / 1000) for i in range(1001)]
    assert max(vals) <= 1.0 and min(vals) >= 0.0
    assert vals[330] > 0.88                    # expo-out: ~90 % of travel by a third of the time


def test_log_zoom_constant_relative_speed():
    z = [E.log_lerp(1.0, 1.3, i / 60) for i in range(61)]
    rel = [z[i + 1] / z[i] for i in range(60)]
    assert max(rel) - min(rel) < 1e-9


def test_to_frame_is_half_up_not_bankers():
    assert round(42.5) == 42                   # Python's banker's rounding: the bug we avoid
    assert E.to_frame(42.5 / 30, 30) == 43
    assert E.to_frame(43.5 / 30, 30) == 44
    assert E.to_frame(0.1, 30) == 3


def test_pendulum_follow_through_capped_and_decays():
    fps = 30
    t = np.arange(0, 6 * fps)
    x = np.where(t < 30, 1500 - 1200 * (1 - (1 - t / 30) ** 3), 300.0)     # fast stop at 1 s
    th = M.pendulum(x.astype(float), np.zeros_like(x, float), fps, 120, 0.9, 0.22, 8)
    assert np.abs(th).max() <= 8.0 + 1e-6      # soft cap
    assert np.abs(th[40:70]).max() > 2         # it swings after the parent stops (follow-through)
    assert np.abs(th[-20:]).max() < np.abs(th[40:70]).max() / 3    # and decays


def test_whip_profile_peaks_at_cut_and_lands_at_rest():
    oin, vin, oout, vout = M.whip_profile(9, 9, 260)
    assert vin[-1] == 260 and np.all(np.diff(vin) > 0)
    assert np.all(np.diff(vout) < 0) and abs(oout[-1]) < 1.0 + vout[-1]
