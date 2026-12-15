"""Independent endpoint schedule and paired interval checks on the saved seed set."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab import model
from lab.formula import BASELINES
from lab.metrics import metrics


def endpoint(seed, alternate):
    if alternate:
        rng = np.random.default_rng([seed, 2])
        positions = np.random.default_rng(seed).standard_normal((6, 16))
        x2 = positions + rng.normal(size=(4, 1, 16)) + 0.08 * rng.normal(size=(4, 6, 16))
        # Select by step in both passes instead of writing to the training array.
        encode, backward = model._encode, model._backward
        step = 0

        def select(x):
            return x2 if step % 2 else x

        def forward(x, *params):
            return encode(select(x), *params)

        def gradients(x, *args):
            nonlocal step
            result = backward(select(x), *args)
            step += 1
            return result

        with patch.object(model, '_encode', forward), patch.object(model, '_backward', gradients):
            fit = model.fit(seed, BASELINES['episode'])
        np.testing.assert_equal(step, 200)
    else:
        fit = model.fit(seed, BASELINES['episode'])
    score = metrics(*fit[:4])
    return dict(within=score['unseen'], between=score['transfer'])


def main():
    saved = json.loads(Path(__file__).with_name('scores.json').read_text(encoding='utf-8'))
    rows = saved['runs']
    np.testing.assert_equal([r['seed'] for r in rows], list(range(2400, 2464)))
    for row in rows:
        for cell in ('00', '11'):
            np.testing.assert_equal(row[cell], endpoint(row['seed'], cell == '11'))
    for metric, result in saved['summary'].items():
        for name, stats in result['contrasts'].items():
            def contrast(row):
                if name == 'interaction':
                    return ((row['11'][metric] - row['10'][metric]) -
                            (row['01'][metric] - row['00'][metric]))
                b, a = name.split('-')
                return row[b][metric] - row[a][metric]

            values = [contrast(row) for row in rows]
            samples = np.random.default_rng(20261215).choice(values, (10000, 64))
            bounds = np.percentile(samples.mean(axis=1) * 100, [2.5, 97.5])
            np.testing.assert_allclose(bounds, stats['ci95_pp'], atol=1e-12, rtol=0)
            np.testing.assert_allclose(100 * np.mean(values), stats['pp'], atol=1e-12, rtol=0)
    print('Both endpoint schedules and all paired summaries match.')


if __name__ == '__main__':
    main()
