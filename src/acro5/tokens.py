"""Design tokens: layered files -> one resolved, typed, frozen theme.

Format: a pragmatic subset of the DTCG Format Module 2025.10 (designtokens.org/TR/2025.10/format/):
  * a token is an object with "$value" (and "$type", inherited from the nearest group that sets it);
  * "{group.token}" is an alias that resolves to the target token's whole $value;
  * types used here: color (hex string), dimension, fontFamily, fontWeight, duration, cubicBezier, number,
    plus composite "typography" and two of our own ($type "camera", "file").
  * our own dimension unit "ss" = percent of the frame's SHORT side, so a theme never knows the resolution.

Layering, borrowed from Style Dictionary (lib/utils/combineJSON.js + deepExtend): source files are deep-merged
in order (base -> theme -> job overrides), a collision is reported, and aliases are resolved AFTER the merge,
so overriding one primitive (color.ruby) re-colours every semantic role that points at it.
Cycles fail loudly with the chain (Style Dictionary resolveReferences.js does the same).
"""
from __future__ import annotations
import copy, json, os, re

REF = re.compile(r'^\{([^{}]+)\}$')
INLINE_REF = re.compile(r'\{([^{}]+)\}')

class TokenError(ValueError):
    pass

def load(path):
    with open(path) as f:
        return json.load(f)

def deep_merge(base: dict, over: dict, path='', collisions=None):
    """Style-Dictionary-like deep merge. A token ($value object) is replaced whole, never merged
    property-by-property (DTCG 2025.10 section 6.4 'Complete replacement')."""
    collisions = [] if collisions is None else collisions
    out = copy.deepcopy(base)
    for k, v in over.items():
        p = f'{path}.{k}' if path else k
        if k in out and isinstance(out[k], dict) and isinstance(v, dict) and '$value' not in v and '$value' not in out[k]:
            out[k], _ = deep_merge(out[k], v, p, collisions)
        else:
            if k in out and not k.startswith('$'):
                collisions.append(p)
            out[k] = copy.deepcopy(v)
    return out, collisions

def flatten(tree: dict, prefix='', inherited_type=None, out=None):
    """-> {'color.ruby': {'$value':..., '$type':...}, ...}; group $type is inherited (DTCG 6.3)."""
    out = {} if out is None else out
    gtype = tree.get('$type', inherited_type)
    for k, v in tree.items():
        if k.startswith('$'):
            continue
        name = f'{prefix}.{k}' if prefix else k
        if isinstance(v, dict) and '$value' in v:
            tok = dict(v); tok.setdefault('$type', gtype)
            if tok['$type'] is None:
                raise TokenError(f'token {name} has no $type (set it on the token or its group)')
            out[name] = tok
        elif isinstance(v, dict):
            flatten(v, name, gtype, out)
        else:
            raise TokenError(f'{name}: expected a token object or group, got {type(v).__name__}')
    return out

def resolve(flat: dict):
    """Resolve every alias; returns {name: (type, value)}. Detects missing targets and cycles."""
    done, stack = {}, []

    def res_value(v, owner):
        if isinstance(v, str):
            m = REF.match(v)
            if m:
                return get(m.group(1), owner)
            return v
        if isinstance(v, list):
            return [res_value(x, owner) for x in v]
        if isinstance(v, dict):
            return {k: res_value(x, owner) for k, x in v.items()}
        return v

    def get(name, owner):
        if name in done:
            return done[name][1]
        if name not in flat:
            raise TokenError(f'{owner}: alias {{{name}}} points at a token that does not exist')
        if name in stack:
            raise TokenError('circular alias: ' + ' -> '.join(stack[stack.index(name):] + [name]))
        stack.append(name)
        val = res_value(flat[name]['$value'], name)
        stack.pop()
        done[name] = (flat[name]['$type'], val)
        return val

    for n in flat:
        get(n, n)
    return done

# ---------- type checks (fail at load time, never at frame 1,200) ----------
HEX = re.compile(r'^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$')

def check_types(resolved: dict):
    errs = []
    for name, (t, v) in resolved.items():
        try:
            if t == 'color':
                assert isinstance(v, str) and HEX.match(v), 'color must be #RRGGBB or #RRGGBBAA'
            elif t == 'dimension':
                assert isinstance(v, dict) and v.get('unit') in ('ss', 'px') and isinstance(v.get('value'), (int, float)), "dimension needs {value, unit: 'ss'|'px'}"
            elif t == 'duration':
                assert isinstance(v, dict) and v.get('unit') in ('ms', 's') and v.get('value', -1) >= 0, "duration needs {value>=0, unit: 'ms'|'s'}"
            elif t == 'cubicBezier':
                assert isinstance(v, list) and len(v) == 4 and 0 <= v[0] <= 1 and 0 <= v[2] <= 1, 'cubicBezier [x1,y1,x2,y2] with x in [0,1]'
            elif t == 'fontWeight':
                assert isinstance(v, (int, float)) and 1 <= v <= 1000, 'fontWeight 1..1000'
            elif t == 'number':
                assert isinstance(v, (int, float)), 'number'
            elif t == 'fontFamily':
                assert isinstance(v, dict) and 'file' in v, 'fontFamily here is {file, fallback?[]} (a file, never a system name)'
            elif t == 'typography':
                for key in ('fontFamily', 'fontWeight', 'fontSize'):
                    assert key in v, f'typography needs {key}'
        except AssertionError as e:
            errs.append(f'{name} ({t}): {e}; got {v!r}')
    if errs:
        raise TokenError('token type errors:\n  ' + '\n  '.join(errs))

def build(paths, overrides=None):
    """Merge layered token files, resolve, type-check. Returns (resolved, report)."""
    tree, collisions = {}, []
    sources = []
    for p in paths:
        data = load(p) if isinstance(p, str) else p
        sources.append(p if isinstance(p, str) else '<inline>')
        tree, collisions = deep_merge(tree, data, '', collisions)
    if overrides:
        tree, collisions = deep_merge(tree, overrides, '', collisions)
    flat = flatten(tree)
    resolved = resolve(flat)
    check_types(resolved)
    return resolved, {'sources': sources, 'overridden': collisions, 'count': len(resolved)}


class TokenView:
    """Read-only access that RECORDS which tokens a shot reads. The recorded set becomes part of that
    shot's cache key, so changing color.ruby only invalidates shots that actually draw with it."""

    def __init__(self, resolved: dict):
        self._r = resolved
        self.read = set()

    def __call__(self, name):
        if name not in self._r:
            raise TokenError(f'renderer asked for token {name!r}, which this theme does not define')
        self.read.add(name)
        return self._r[name][1]

    def has(self, name):
        return name in self._r

    def fork(self):
        v = TokenView(self._r); return v
