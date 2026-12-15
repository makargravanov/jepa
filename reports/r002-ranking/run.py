"""Compare action selection and cost ordering on unseen backgrounds."""

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.formula import BASELINES
from lab.metrics import metrics
from lab.model import fit


SEEDS = range(2500, 2564)
BOOTSTRAP = 20261215
DRAWS = 10000


def score(z, w, cross):
    n = z.shape[1]
    src, dst = np.nonzero(np.eye(len(z), dtype=bool) != cross)
    predictions = np.einsum('epi,aij->epaj', z, w)
    # Dimensions: episode pair, start position, goal position, action.
    diff = predictions[src, :, None, :, :] - z[dst, None, :, None, :]
    cost = np.sum(diff**2, axis=-1)
    pos = np.arange(n)
    ideal = (pos[None, :] - pos[:, None]) % n
    # Reorder costs relative to the ideal action so index 0 always reaches the goal.
    order = (ideal[:, :, None] + pos) % n
    aligned = np.take_along_axis(cost, order[None], axis=-1)
    best = aligned == aligned.min(axis=-1, keepdims=True)
    top1 = (best[..., 0] / best.sum(axis=-1)).mean()

    # Each pair of physically different outcomes occurs once, nearer action first.
    distance = np.minimum(pos, n - pos)
    near, far = np.nonzero(distance[:, None] < distance[None, :])
    gap = aligned[..., far] - aligned[..., near]
    wins = (gap > 0) + 0.5 * (gap == 0)
    return dict(top1=float(top1), correct_vs_wrong=float(wins[..., near == 0].mean()),
                physical=float(wins.mean()), wrong_vs_wrong=float(wins[..., near != 0].mean()))


def checks():
    # A regular hexagon has chord lengths strictly increasing with physical error.
    angles = np.arange(6) * np.pi / 3
    coord = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    w = np.stack([coord, np.stack([-np.sin(angles), np.cos(angles)], axis=1)], axis=1)
    ring = np.stack([coord, np.roll(coord, 3, axis=0)])
    np.testing.assert_allclose(list(score(ring, w, False).values()), 1)
    np.testing.assert_allclose(list(score(ring, w, True).values()), 0)
    np.testing.assert_allclose(list(score(np.zeros_like(ring), w, True).values()),
                               [1 / 6, 0.5, 0.5, 0.5])
    # With one-hot codes every wrong action has the same cost, even at distance 3.
    z = np.stack([np.eye(6)] * 2)
    w = np.stack([np.roll(np.eye(6), i, axis=1) for i in range(6)])
    np.testing.assert_allclose(list(score(z, w, True).values()), [1, 1, 9 / 13, 0.5])


def measure(seed):
    train, z, strong, w, _ = fit(seed, BASELINES['episode'])
    reference = metrics(train, z, strong, w)
    within = score(z, w, False)
    cross = score(z, w, True)
    np.testing.assert_equal(within['top1'], reference['unseen'])
    np.testing.assert_equal(cross['top1'], reference['transfer'])
    return dict(seed=seed, within=within, cross=cross)


def summarize(rows):
    rng = np.random.default_rng(BOOTSTRAP)
    indices = rng.integers(0, len(rows), size=(DRAWS, len(rows)))
    summary = {}
    for key in rows[0]['within']:
        within = np.array([r['within'][key] for r in rows])
        cross = np.array([r['cross'][key] for r in rows])
        delta_pp = 100 * (cross - within)
        ci = np.quantile(delta_pp[indices].mean(axis=1), [0.025, 0.975])
        summary[key] = dict(within=float(within.mean()), cross=float(cross.mean()),
                            delta_pp=float(delta_pp.mean()), ci95_pp=ci.tolist())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write summary and per-seed measurements')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    checks()
    print('Synthetic checks passed')
    if args.check_only:
        return
    rows = [measure(seed) for seed in SEEDS]
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.output:
        report = dict(python=platform.python_version(), numpy=np.__version__,
                      baseline='episode', steps=200, bootstrap=dict(seed=BOOTSTRAP, draws=DRAWS),
                      cross_minus_within=summary, runs=rows)
        with args.output.open('w', encoding='utf-8') as stream:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=stream)


if __name__ == '__main__':
    main()
