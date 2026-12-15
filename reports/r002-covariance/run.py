"""A paired ablation of the covariance penalty from the pilot's episode loss."""

import argparse
import json
from pathlib import Path
import platform
from statistics import fmean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.formula import BASELINES, canonical
from lab.model import fit
from lab.pilot import compare, evaluate


SEEDS = range(2000, 2032)
FULL = BASELINES['episode']
WITHIN = canonical([dict(a='within', b='unit', weight=1)])


def check_pairs():
    if FULL != (('cov', 'unit', 0.1), *WITHIN):
        raise ValueError('expected only 0.1 cov to differ')
    for seed in SEEDS:
        full = fit(seed, FULL, steps=0)
        reduced = fit(seed, WITHIN, steps=0)
        for a, b in zip(full, reduced, strict=True):
            np.testing.assert_array_equal(a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write the per-seed JSON report')
    args = parser.parse_args()
    check_pairs()
    scores = evaluate(dict(episode=FULL, within=WITHIN), SEEDS)
    full, reduced = (s['runs'] for s in scores.values())
    for rows in (full, reduced):
        if [r['seed'] for r in rows] != list(SEEDS):
            raise ValueError('unexpected seeds')
    pairs = [(a['rank'], b['rank']) for a, b in zip(full, reduced, strict=True)
             if a['rank'] is not None and b['rank'] is not None]
    comparison = compare(full, reduced)
    comparison.update(rank_pairs=len(pairs),
                      rank_delta=fmean(a - b for a, b in pairs) if pairs else None)
    for name, score in scores.items():
        print(name, 'mean rank', score['mean']['rank'])
    print('episode minus within', comparison)
    if args.output:
        report = dict(base='c4430e1', python=platform.python_version(), numpy=np.__version__,
                      steps=200, bootstrap=dict(draws=10000, seed=20261215),
                      episode_minus_within=comparison, scores=scores)
        with args.output.open('w', encoding='utf-8') as stream:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=stream)


if __name__ == '__main__':
    main()
