import copy
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.environ.setdefault('ACRO5_ROOT', ROOT)
SMOKE = os.path.join(ROOT, 'videos', 'test-smoke', 'plan.json')


def fake_words(plan: dict, step=0.32, gap=0.35):
    """Deterministic stand-in for TTS word times (tests never call the network)."""
    out, t = [], 0.1
    for i, line in enumerate(plan['voice']['lines']):
        for w in line.split():
            out.append({'w': w, 's': round(t, 3), 'e': round(t + step - 0.02, 3), 'line': i})
            t += step
        t += gap
    return out, round(t + plan['voice'].get('tail_s', 0.6), 3)


@pytest.fixture
def smoke():
    return json.load(open(SMOKE))


@pytest.fixture
def write_plan(tmp_path):
    def _w(d, name='plan.json'):
        p = tmp_path / name
        p.write_text(json.dumps(d))
        return str(p)
    return _w


@pytest.fixture
def deep():
    return copy.deepcopy
