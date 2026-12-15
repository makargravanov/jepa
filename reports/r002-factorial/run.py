"""Two-by-two background and texture interventions on the second batch only."""

import argparse
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np


count = import_module('reports.r002-background-count.run')
OUTPUT = Path(__file__).with_name('scores.json')
SEEDS = range(2400, 2464)
CELLS = ('00', '01', '10', '11')


def batches(seed):
    main = np.random.default_rng(seed)
    pos = main.standard_normal((6, 16))
    second = np.random.default_rng([seed, 2])
    bg = [r.standard_normal((4, 1, 16)) for r in (main, second)]
    noise = [0.08 * r.standard_normal((4, 6, 16)) for r in (main, second)]
    data = {k: pos + bg[int(k[0])] + noise[int(k[1])] for k in CELLS}
    np.testing.assert_array_equal(data['11'], count.second_group(seed))
    np.testing.assert_allclose(data['11'] - data['01'], data['10'] - data['00'],
                               atol=4e-15, rtol=0)
    return data


def evaluate(seed):
    data = batches(seed)
    # A repeated first batch is the unmodified baseline in count.train.
    scores, snapshot = count.train(seed)
    np.testing.assert_array_equal(data['00'], snapshot['first'])
    cells = {'00': scores}
    for k in CELLS[1:]:
        cells[k], other = count.train(seed, data[k])
        np.testing.assert_equal(snapshot, other)
    return dict(seed=seed, **cells)


def summarize(rows):
    idx = np.random.default_rng(20261215).integers(len(rows), size=(10000, len(rows)))
    result = {}
    for metric in ['within', 'between']:
        x = {k: np.array([row[k][metric] for row in rows]) for k in CELLS}
        diffs = {f'{b}-{a}': x[b] - x[a] for a, b in combinations(CELLS, 2)}
        diffs['interaction'] = diffs['11-01'] - diffs['10-00']
        contrasts = {}
        for name, diff in diffs.items():
            bounds = np.quantile(100 * diff[idx].mean(axis=1), [0.025, 0.975])
            contrasts[name] = dict(pp=float(100 * diff.mean()), ci95_pp=bounds.tolist())
        result[metric] = dict(means={k: float(a.mean()) for k, a in x.items()}, contrasts=contrasts)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='verify saved rows and original endpoints')
    args = parser.parse_args()
    np.testing.assert_equal(count.STEPS, 200)
    rows = [evaluate(seed) for seed in SEEDS]
    summary = summarize(rows)
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    print(versions)
    print(json.dumps(summary, indent=2))
    if args.check:
        saved = json.loads(OUTPUT.read_text(encoding='utf-8'))
        np.testing.assert_equal(rows, saved['runs'])
        np.testing.assert_equal(summary, saved['summary'])
        for row in rows:
            original = count.evaluate(row['seed'])
            np.testing.assert_equal(row['00'], original['four'])
            np.testing.assert_equal(row['11'], original['eight'])
        print(f'All {len(rows)} runs per cell, summary and both reference endpoints match.')
    else:
        document = dict(versions=versions, summary=summary, runs=rows)
        OUTPUT.write_text(json.dumps(document, allow_nan=False, indent=2) + chr(10), encoding='utf-8')


if __name__ == '__main__':
    main()
