"""Paired sweep of unseen background strength for the fixed episode baseline."""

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
LEVELS = {'0': 0, '0.5': 0.5, '1': 1, '2': 2}
SEEDS = range(2100, 2132)


def evaluate(seed):
    # fit returns latents only. Keep references to its final encoder in this
    # single-threaded process without replacing any computation or retraining.
    encoder = None
    encode = model._encode

    def observe(x, *params):
        nonlocal encoder
        encoder = params
        return encode(x, *params)

    with patch.object(model, '_encode', observe):
        train, ordinary, strong, w, _ = model.fit(seed, BASELINES['episode'])

    def latent(x):
        return encode(x, *encoder)[0]

    # Replay the input generator, skipping exactly the three weight draws.
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((6, 16))
    bg = rng.standard_normal((4, 1, 16))
    noise = 0.08 * rng.standard_normal((4, 6, 16))
    np.testing.assert_array_equal(train, latent(pos + bg + noise))
    for shape in [(16, 24), (24, 4), (6, 4, 4)]:
        rng.standard_normal(shape)
    new_bg = rng.standard_normal((6, 1, 16))
    fresh = 0.08 * rng.standard_normal((6, 6, 16))
    z = {key: latent(pos + factor * new_bg + fresh) for key, factor in LEVELS.items()}
    np.testing.assert_array_equal(ordinary, z['1'])
    np.testing.assert_array_equal(strong, z['2'])

    levels = {}
    for key, state in z.items():
        scores = metrics(train, state, strong, w)
        np.testing.assert_allclose(scores['null'], 1 / 6, rtol=0, atol=1e-12)
        levels[key] = dict(within=scores['unseen'], between=scores['transfer'])

    refreshed = latent(pos + bg + fresh[:4])
    control = metrics(train, refreshed, strong, w)
    new_four = metrics(train, ordinary[:4], strong, w)
    return dict(seed=seed, levels=levels, original=control['same'],
                train_fresh=control['unseen'], new_fresh=new_four['unseen'])


def summarize(rows):
    def at(level, name):
        return np.array([r['levels'][level][name] for r in rows])

    within = at('1', 'within') - at('2', 'within')
    between = at('1', 'between') - at('2', 'between')
    gap_change = between - within
    controls = {k: np.array([r[k] for r in rows]) for k in ['original', 'train_fresh', 'new_fresh']}
    rng = np.random.default_rng(20261215)
    idx = rng.integers(len(rows), size=(10000, len(rows)))

    def paired(diff):
        draws = 100 * diff[idx].mean(axis=1)
        return dict(mean_pp=float(100 * diff.mean()),
                    ci95_pp=np.quantile(draws, [0.025, 0.975]).tolist())

    levels = {level: {k: float(at(level, k).mean()) for k in ['within', 'between']}
              for level in LEVELS}
    return dict(levels=levels, controls={k: float(v.mean()) for k, v in controls.items()},
                gap_change=paired(gap_change), within_drop=paired(within),
                between_drop=paired(between), dominance=paired(within - gap_change),
                noise_drop=paired(controls['original'] - controls['train_fresh']),
                new_bg_drop=paired(controls['train_fresh'] - controls['new_fresh']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='verify saved measurements without writing')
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
        print(f'All {len(rows)} runs and the summary match.')
    else:
        document = dict(versions=versions, summary=summary, runs=rows)
        OUTPUT.write_text(json.dumps(document, allow_nan=False, indent=2) + chr(10), encoding='utf-8')


if __name__ == '__main__':
    main()
