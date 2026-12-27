"""Numbers <-> words, so '2,000' on screen matches 'two thousand' in the narration and whisper's '188'
matches 'one hundred and eighty-eight' (audit T1: numbers broke alignment and got interpolated times)."""
from __future__ import annotations

import re

ONES = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
NUM = re.compile(r'^\d{1,3}(?:,\d{3})+$|^\d+$|^\d+\.\d+$')


def _below_1000(n: int) -> list[str]:
    out = []
    if n >= 100:
        out += [ONES[n // 100], 'hundred']
        n %= 100
    if n >= 20:
        out.append(TENS[n // 10])
        if n % 10:
            out.append(ONES[n % 10])
    elif n or not out:
        out.append(ONES[n])
    return out


def cardinal(n: int) -> list[str]:
    if n == 0:
        return ['zero']
    out = []
    for value, name in ((10 ** 9, 'billion'), (10 ** 6, 'million'), (1000, 'thousand')):
        if n >= value:
            out += _below_1000(n // value) + [name]
            n %= value
    if n:
        out += _below_1000(n)
    return out


def year(n: int) -> list[str] | None:
    if not 1100 <= n <= 2099:
        return None
    hi, lo = divmod(n, 100)
    if lo == 0:
        return _below_1000(hi) + ['hundred']
    if 2000 <= n <= 2009:
        return cardinal(n)
    return _below_1000(hi) + (['oh'] + _below_1000(lo) if lo < 10 else _below_1000(lo))


def spellings(tok: str) -> list[list[str]]:
    """All word spellings of a numeric token (cardinal, with/without 'and', year style, decimals)."""
    if not NUM.match(tok):
        return [[tok]]
    if '.' in tok:
        a, b = tok.split('.')
        return [cardinal(int(a)) + ['point'] + [ONES[int(d)] for d in b]]
    n = int(tok.replace(',', ''))
    out = [cardinal(n)]
    c = cardinal(n)
    if 'hundred' in c and c[-1] != 'hundred':
        i = len(c) - 1 - c[::-1].index('hundred')
        out.append(c[:i + 1] + ['and'] + c[i + 1:])
    y = year(n)
    if y:
        out.append(y)
    return out


def norm_tokens(tokens: list[str]) -> list[str]:
    """Canonical form: numbers spelled as cardinals, hyphens split, lower case."""
    out = []
    for t in tokens:
        t = t.lower().replace('-', ' ')
        for p in t.split():
            if NUM.match(p):
                out += spellings(p)[0]
            else:
                out.append(p)
    return out


def match_at(text_tokens: list[str], spoken: list[str], i: int) -> int:
    """If text_tokens (may hold numerals) are spoken starting at spoken[i], return how many spoken tokens they
    cover, else 0. Tries every spelling of each number."""
    def rec(ti, si):
        if ti == len(text_tokens):
            return si - i
        tok = text_tokens[ti]
        for sp in ([[tok]] + spellings(tok) if NUM.match(tok) else [[tok]]):
            n = len(sp)
            seg = [s.lower().replace('-', ' ') for s in spoken[si:si + n]]
            # allow 'eighty-eight' spoken as one hyphenated token
            flat = ' '.join(seg).split()
            if flat[:n] == sp and len(seg) == n:
                r = rec(ti + 1, si + n)
                if r:
                    return r
            # hyphenated spoken token covering two number words
            k = 1
            while si + k <= len(spoken):
                flat2 = ' '.join(s.lower().replace('-', ' ') for s in spoken[si:si + k]).split()
                if flat2 == sp:
                    r = rec(ti + 1, si + k)
                    if r:
                        return r
                    break
                if len(flat2) >= len(sp):
                    break
                k += 1
        return 0
    return rec(0, i)
