"""Paired 2 x 2 test of decorrelation and action classification with no matches."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import platform
from statistics import fmean
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from lab.formula import BASELINES
from lab.metrics import metrics
from lab.model import fit
from lab.pilot import compare


action = import_module('reports.r002-action.run')
SEEDS = range(32000, 32128)
CASES = dict(within=(0., 0.), episode=(0.1, 0.), action=(0., 0.1), both=(0.1, 0.1))
FIELDS = ('transfer', 'unseen', 'strong', 'rank')
ARCHIVE = Path(__file__).with_name('scores.json')


def train(seed, cov, ce, steps=200):
    # Keep the same computation graph in all four conditions. Zero coefficients
    # remove the corresponding gradients while retaining their computation cost.
    formula = (('cov', 'unit', cov), ('within', 'unit', 1.0))
    with patch.object(action, 'EPISODE', formula), patch.object(action, 'CE_WEIGHT', ce):
        outputs, _ = action.train(seed, match=False, action=True, steps=steps)
    return outputs


def verify():
    # Compare each padded run with a direct implementation omitting zero terms.
    initial = fit(42, BASELINES['episode'], steps=0)
    for cov, ce in CASES.values():
        np.testing.assert_equal(train(42, cov, ce, steps=0), initial)
        formula = BASELINES['episode'] if cov else (('within', 'unit', 1.0),)
        if ce:
            with patch.object(action, 'EPISODE', formula):
                expected, _ = action.train(42, match=False, action=True)
        else:
            expected = fit(42, formula)
        np.testing.assert_equal(train(42, cov, ce), expected)


def run():
    rows = []
    for seed in SEEDS:
        entry = {'seed': seed}
        for name, weights in CASES.items():
            tr, new, strong, w, _ = train(seed, *weights)
            score = metrics(tr, new, strong, w)
            np.testing.assert_allclose(score['null'], 1 / 6, atol=1e-12, rtol=0)
            entry[name] = {key: score[key] for key in FIELDS}
        rows.append(entry)
    return rows


def summarize(rows):
    np.testing.assert_equal([r['seed'] for r in rows], list(SEEDS))
    means = {name: {k: fmean(row[name][k] for row in rows) for k in FIELDS}
             for name in CASES}
    scores = {name: np.array([row[name]['transfer'] for row in rows]) for name in CASES}
    primary = scores['both'] - scores['episode']
    no_cov = scores['action'] - scores['within']
    contrasts = dict(both_minus_episode=primary, action_minus_within=no_cov,
                     both_minus_action=scores['both'] - scores['action'],
                     episode_minus_within=scores['episode'] - scores['within'],
                     both_minus_within=scores['both'] - scores['within'],
                     interaction=primary - no_cov)
    indices = np.random.default_rng(20261215).integers(0, len(rows), (10000, len(rows)))
    effects = {}
    for name, delta in contrasts.items():
        low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
        effects[name] = dict(delta_pp=100 * float(delta.mean()),
                             ci95_pp=[100 * float(low), 100 * float(high)])
    groups = [[dict(seed=r['seed'], transfer=r[name]['transfer']) for r in rows]
              for name in ('both', 'episode')]
    reference = compare(*groups)
    np.testing.assert_equal(effects['both_minus_episode'],
                            {k: reference[k] for k in ('delta_pp', 'ci95_pp')})
    return dict(means=means, transfer_effects=effects, advance=reference['advance'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true', help='reproduce and check archived results')
    modes.add_argument('--save', action='store_true', help='write scores.json in this directory')
    modes.add_argument('--check-only', action='store_true', help='run only the regression tests')
    args = parser.parse_args()
    verify()
    print('All four cases matched reference runs at 0 and 200 steps.', flush=True)
    if args.check_only:
        return
    rows = run()
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.check:
        saved = json.loads(ARCHIVE.read_text(encoding='utf-8'))
        np.testing.assert_equal(rows, saved['runs'])
        np.testing.assert_equal(summary, saved['summary'])
        print('All results reproduced.')
    if args.save:
        report = dict(python=platform.python_version(), numpy=np.__version__, blas_threads=1,
                      steps=200, bootstrap=dict(seed=20261215, draws=10000),
                      summary=summary, runs=rows)
        with ARCHIVE.open('w', encoding='utf-8') as stream:
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)


if __name__ == '__main__':
    main()
