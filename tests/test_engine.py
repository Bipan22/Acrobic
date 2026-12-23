import os, sys, json, subprocess, unittest, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'engine'))
from acro.anim import K, EASE
from acro.render import Renderer

class Engine(unittest.TestCase):
    def test_easing_bounds(self):
        for n, f in EASE.items():
            if n in ('spring', 'back_out'): continue
            self.assertAlmostEqual(f(0), 0, 5, n); self.assertAlmostEqual(f(1), 1, 5, n)
    def test_track_seek_independent(self):
        k = K((0, 0), (1, 100, 'spring'), (2, 0))
        a = k(0.7); k(1.9); self.assertEqual(k(0.7), a)
    def test_frame_deterministic(self):
        from acro.cli import load_job
        _, film = load_job(os.path.join(os.path.dirname(__file__), '..', 'jobs', 'scream-test'))
        r1, r2 = Renderer(film, 0.25), Renderer(film, 0.25)
        for i in (10, 160, 290):
            self.assertEqual(hashlib.md5(r1.frame(i)).hexdigest(), hashlib.md5(r2.frame(i)).hexdigest())
    def test_lpt_balance(self):
        import random
        cc = [random.Random(i).random() ** 4 * 10 for i in range(300)]
        W = 20; loads = [0.0] * W
        for c in sorted(cc, reverse=True):
            j = min(range(W), key=lambda k: loads[k]); loads[j] += c
        self.assertLess(max(loads) - min(loads), max(cc) + 1e-9)

if __name__ == '__main__':
    unittest.main()
