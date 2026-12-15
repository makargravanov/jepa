"""Fixed-budget episode training with one or two alternating batches."""

import argparse
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np

from lab import model
from lab.formula import BASELINES
from lab.metrics import metrics


OUTPUT = Path(__file__).with_name('scores.json')
STEPS = 200
SEEDS = range(2300, 2332)


def second_group(seed):
    # Positions are the first draw in fit. Use an independent stream for
    # additional backgrounds and textures to leave all pilot inputs unchanged.
    positions = np.random.default_rng(seed).standard_normal((6, 16))
    rng = np.random.default_rng([seed, 2])
    return positions + rng.standard_normal((4, 1, 16)) + 0.08 * rng.standard_normal((4, 6, 16))


def train(seed, extra=None):
    """Reuse fit and its Adam state. Swap its input only between complete steps."""
    encode, backward, loss_grad = model._encode, model._backward, model.loss_grad
    snapshot = {}
    batches = []

    def observe(x, *params):
        if not snapshot:
            snapshot['first'] = x.copy()
            snapshot['encoder'] = tuple(p.copy() for p in params)
        if len(x) == 6:
            snapshot.setdefault('new', []).append(x.copy())
        return encode(x, *params)

    def observe_loss(z, w, formula):
        if 'predictor' not in snapshot:
            snapshot['predictor'] = w.copy()
        return loss_grad(z, w, formula)

    def rotate(x, hidden, v, dz):
        # Both forward and backward passes have consumed x before replacement.
        # The returned gradients own their data. Adam never reads x directly.
        grads = backward(x, hidden, v, dz)
        first = snapshot['first']
        if np.array_equal(x, first):
            batches.append(0)
        elif extra is not None and np.array_equal(x, extra):
            batches.append(1)
        else:
            raise AssertionError('unexpected training batch')
        if extra is not None:
            x[:] = extra if len(batches) % 2 else first
        return grads

    # Scoped to this single-threaded run. No other lab code is changed.
    with (patch.object(model, '_encode', observe), patch.object(model, '_backward', rotate),
          patch.object(model, 'loss_grad', observe_loss)):
        z, new, strong, w, _ = model.fit(seed, BASELINES['episode'], steps=STEPS)
    expected = [0] * STEPS if extra is None else [0, 1] * (STEPS // 2)
    np.testing.assert_equal(batches, expected)
    np.testing.assert_equal(len(snapshot['new']), 2)
    scores = metrics(z, new, strong, w)
    np.testing.assert_allclose(scores['null'], 1 / 6, rtol=0, atol=1e-12)
    return dict(within=scores['unseen'], between=scores['transfer']), snapshot


def evaluate(seed):
    extra = second_group(seed)
    four, control = train(seed)
    eight, treatment = train(seed, extra)
    np.testing.assert_equal(control, treatment)
    return dict(seed=seed, four=four, eight=eight)


def summarize(rows):
    idx = np.random.default_rng(20261215).integers(len(rows), size=(10000, len(rows)))
    summary = {}
    for name in ['within', 'between']:
        four = np.array([r['four'][name] for r in rows])
        eight = np.array([r['eight'][name] for r in rows])
        diff = 100 * (eight - four)
        bounds = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
        summary[name] = dict(four=float(four.mean()), eight=float(eight.mean()),
                             gain_pp=float(diff.mean()), ci95_pp=bounds.tolist())
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='compare against archived runs')
    args = parser.parse_args()
    rows = [evaluate(seed) for seed in SEEDS]
    summary = summarize(rows)
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    print(versions)
    print(json.dumps(summary, indent=2))
    if args.check:
        saved = json.loads(OUTPUT.read_text(encoding='utf-8'))
        np.testing.assert_equal(rows, saved['runs'])
        np.testing.assert_equal(summary, saved['summary'])
        print(f'All {len(rows)} pairs and the summary match.')
    else:
        document = dict(versions=versions, summary=summary, runs=rows)
        OUTPUT.write_text(json.dumps(document, allow_nan=False, indent=2) + chr(10), encoding='utf-8')


if __name__ == '__main__':
    main()
