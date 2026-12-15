"""Compare three correspondence graphs on the pilot's six-position ring."""

import argparse
import json
from pathlib import Path
import platform
from statistics import fmean
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from lab import model
from lab.formula import BASELINES
from lab.loss import loss_grad
from lab.metrics import _policy, metrics
from lab.pilot import compare


EPISODE = BASELINES['episode']
EDGES = {'none': (), 'pair': ((0, 1),), 'chain': ((0, 1), (1, 2), (2, 3))}
SEEDS = range(2200, 2232)


def anchor(z, edges):
    """Mean square over edges and coordinates, evaluated at position zero."""
    grad = np.zeros_like(z)
    if not edges:
        return 0., grad
    left, right = np.array(edges).T
    diff = z[left, 0] - z[right, 0]
    g = (2 / diff.size) * diff
    np.add.at(grad[:, 0], left, g)
    np.add.at(grad[:, 0], right, -g)
    return float((diff**2).mean()), grad


def train(seed, edges, steps=200):
    # Reuse the pilot's draws, optimizer and evaluation unchanged. The override
    # is scoped to this call in the single-process sequential experiment.
    def objective(z, w, formula):
        loss, dz, dw = loss_grad(z, w, formula)
        if formula == EPISODE:  # fit also calls loss_grad with () to report MSE
            if z.shape != (4, 6, 4):
                raise ValueError('expected only the four training episodes')
            extra, gradient = anchor(z, edges)
            return loss + extra, dz + gradient, dw
        return loss, dz, dw

    with patch.object(model, 'loss_grad', objective):
        return model.fit(seed, EPISODE, steps=steps)


def cross_accuracy(z, w):
    policy = _policy(z, w, cross=True)
    pos = np.arange(z.shape[1])
    labels = (pos[None, :] - pos[:, None]) % len(pos)
    correct = np.take_along_axis(policy, labels[None, :, :, None], axis=-1)
    return float(correct.mean()), float(correct[:, 1:, 1:].mean())


def checks():
    z = np.random.default_rng(42).normal(size=(4, 6, 4))
    errors = {}
    for name, edges in EDGES.items():
        loss, analytic = anchor(z, edges)
        expected = fmean(float(np.mean((z[a, 0] - z[b, 0])**2)) for a, b in edges) if edges else 0.
        np.testing.assert_allclose(loss, expected, atol=1e-14, rtol=0)
        numeric = np.zeros_like(z)
        for index in np.ndindex(z.shape):
            h = np.zeros_like(z)
            h[index] = 1e-6
            numeric[index] = (anchor(z + h, edges)[0] - anchor(z - h, edges)[0]) / 2e-6
        np.testing.assert_allclose(analytic, numeric, atol=1e-8, rtol=0)
        errors[name] = float(np.abs(analytic - numeric).max())

    # Short regression outside the evaluation seeds. Check all latents, W and MSE.
    ref = model.fit(42, EPISODE, steps=8)
    for a, b in zip(ref, train(42, (), steps=8), strict=True):
        np.testing.assert_array_equal(a, b)
    ring = np.stack([np.eye(6)] * 2)
    rotations = np.stack([np.roll(np.eye(6), i, axis=1) for i in range(6)])
    np.testing.assert_array_equal(cross_accuracy(ring, rotations), [1., 1.])
    ring[1] = np.roll(ring[1], 1, axis=0)
    np.testing.assert_array_equal(cross_accuracy(ring, rotations), [0., 0.])
    return dict(max_gradient_error=errors, zero_matches_fit=True)


def measure(seed, edges):
    tr, new, strong, w, _ = train(seed, edges)
    reference = metrics(tr, new, strong, w)
    all_train, rest_train = cross_accuracy(tr, w)
    transfer, rest_new = cross_accuracy(new, w)
    np.testing.assert_equal(reference['transfer'], transfer)
    np.testing.assert_allclose(reference['null'], 1 / 6, atol=1e-12, rtol=0)
    return dict(seed=seed, train_cross=all_train, train_cross_1_5=rest_train,
                transfer=transfer, transfer_1_5=rest_new, null=reference['null'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write the per-seed JSON report')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    verified = checks()
    print(verified, flush=True)
    if args.check_only:
        return

    runs = {name: [measure(seed, edges) for seed in SEEDS] for name, edges in EDGES.items()}
    means = {name: {k: fmean(row[k] for row in rows) for k in rows[0] if k != 'seed'}
             for name, rows in runs.items()}
    comparison = compare(runs['chain'], runs['pair'])
    print(json.dumps(dict(means=means, chain_minus_pair=comparison), indent=2))
    if args.output:
        report = dict(base='c4430e1', python=platform.python_version(), numpy=np.__version__,
                      steps=200, edges=EDGES, weight=1, checks=verified,
                      bootstrap=dict(draws=10000, seed=20261215), chain_minus_pair=comparison,
                      means=means, runs=runs)
        with args.output.open('w', encoding='utf-8') as stream:
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)


if __name__ == '__main__':
    main()
