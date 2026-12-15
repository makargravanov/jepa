"""Positive polynomials of degree at most two over a fixed set of penalties."""

from hashlib import sha256
import json
from math import isfinite


PENALTIES = {
    'std': 'mean squared deviation of global per-coordinate std from 1',
    'cov': 'sum of squared off-diagonal global covariances / latent dim',
    'within': 'like std, separately within each training episode, then averaged',
    'drift': 'mean square of per-episode latent means minus the global mean',
    'spread': 'like std, across predicted actions per input, then averaged',
    'orth': 'mean squared deviation of predictor W.T @ W from identity',
}
Formula = tuple[tuple[str, str, float], ...]


def canonical(terms) -> Formula:
    if not isinstance(terms, list) or not 1 <= len(terms) <= 6:
        raise ValueError('expected 1..6 terms')
    result = {}
    for term in terms:
        if not isinstance(term, dict) or term.keys() != {'a', 'b', 'weight'}:
            raise ValueError('expected a, b, weight')
        a, b, w = term['a'], term['b'], term['weight']
        if not isinstance(a, str) or not isinstance(b, str) or a not in PENALTIES or (
            b != 'unit' and b not in PENALTIES
        ):
            raise ValueError('unknown penalty')
        if type(w) not in (int, float) or not 0.001 <= w <= 10 or not isfinite(w):
            raise ValueError('weight outside [0.001, 10]')
        pair = (a, b) if b == 'unit' else tuple(sorted((a, b)))
        if pair in result:
            raise ValueError('repeated monomial')
        result[pair] = round(float(w), 6)
    return tuple((a, b, w) for (a, b), w in sorted(result.items()))


def key(formula: Formula) -> str:
    return sha256(json.dumps(formula).encode()).hexdigest()[:16]


def describe(formula: Formula) -> str:
    return 'pred' + ''.join(f' + {w:g}*{a}' + ('' if b == 'unit' else f'*{b}')
                            for a, b, w in formula)


BASELINES = {
    'prediction': (),
    'global': canonical([dict(a='std', b='unit', weight=1), dict(a='cov', b='unit', weight=0.1)]),
    'episode': canonical([dict(a='within', b='unit', weight=1), dict(a='cov', b='unit', weight=0.1)]),
}
