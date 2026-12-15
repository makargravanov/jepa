"""Paired CPU pilot for one shared training cell and four-step planning."""

import argparse
from importlib import import_module
from itertools import product
import json
import os
from pathlib import Path
import platform

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

from lab.loss import _std
from lab.model import _backward, _encode


grid = import_module('reports.r003-grid-reset.run')
CELLS, transitions = grid.layout(('....', '.##.', '..#.', '....'))
TRANS = np.array(transitions)
N = len(CELLS)
WORDS = [w for length in range(1, 5) for w in product(range(4), repeat=length)]
ENDS = np.array([[grid.follow(TRANS, s, word) for word in WORDS] for s in range(N)])
DIST = np.full((N, N), N, dtype=int)
np.fill_diagonal(DIST, 0)
for s, row in enumerate(TRANS):
    for t in row:
        if s != t:
            DIST[s, t] = 1
for k in range(N):
    DIST = np.minimum(DIST, DIST[:, k, None] + DIST[None, k, :])
TASKS = [(s, g) for s in range(N) for g in range(N) if 3 <= DIST[s, g] <= 4]
S, G = np.array(TASKS).T
SUCCESS = ENDS[S] == G[:, None]
LEFT, RIGHT = np.arange(3), np.arange(1, 4)
ANCHOR = CELLS.index((0, 0))
WRONG = CELLS.index((0, 1))
CASES = {'episode': (0.0, ANCHOR), 'matched': (1.0, ANCHOR), 'mismatched': (1.0, WRONG)}
SEEDS = range(33100, 33132)
STEPS = 300
ARCHIVE = Path(__file__).with_name('scores.json')


def problem(seed):
    rng = np.random.default_rng(seed)
    position = rng.standard_normal((N, 16))
    bg = rng.standard_normal((10, 1, 16))
    obs = position + bg + 0.08 * rng.standard_normal((10, N, 16))

    def weight(d, h):
        return rng.standard_normal((d, h)) / np.sqrt(d)

    enc = (weight(16, 32), np.zeros(32), weight(32, 8), np.zeros(8))
    pred = tuple((weight(8, 16), np.zeros(16), weight(16, 8), np.zeros(8)) for _ in range(4))
    return obs[:4], obs[4:], enc + tuple(p for block in pred for p in block)


def objective(train, params, weight, right_cell):
    z, hidden = _encode(train, *params[:4])
    dz = np.zeros_like(z)
    pgrads = []
    mse = 0.0
    for a in range(4):
        block = params[4+4*a:8+4*a]
        pred, ph = _encode(z, *block)
        successor = TRANS[:, a]
        err = pred - z[:, successor]
        mse += (err**2).mean() / 4
        dp = err * (2 / (4 * err.size))
        pgrads.extend(_backward(z, ph, block[2], dp))
        dz += ((dp @ block[2].T) * (1 - ph**2)) @ block[0].T
        # Blocked moves can produce repeated successors.
        np.add.at(dz, (slice(None), successor), -dp)
    within, dwithin = _std(z, 1)
    flat = z.reshape(-1, z.shape[-1])
    centered = flat - flat.mean(0)
    cov = centered.T @ centered / len(flat)
    np.fill_diagonal(cov, 0)
    cov_loss = (cov**2).sum() / z.shape[-1]
    dz += dwithin + (0.4 / z.size) * (centered @ cov).reshape(z.shape)
    diff = z[LEFT, ANCHOR] - z[RIGHT, right_cell]
    dmatch = 2 * weight * diff / diff.size
    dz[LEFT, ANCHOR] += dmatch
    dz[RIGHT, right_cell] -= dmatch
    loss = mse + within + 0.1 * cov_loss + weight * (diff**2).mean()
    return float(loss), _backward(train, hidden, params[2], dz) + tuple(pgrads)


def fit(train, init, case):
    params = tuple(x.copy() for x in init)
    first = [np.zeros_like(x) for x in params]
    second = [np.zeros_like(x) for x in params]
    for t in range(1, STEPS + 1):
        loss, grads = objective(train, params, *case)
        if not np.isfinite(loss):
            raise FloatingPointError(f'non-finite objective at step {t}')
        for x, g, m, v in zip(params, grads, first, second, strict=True):
            m *= 0.9
            m += 0.1*g
            v *= 0.999
            v += 0.001*g*g
            x -= 0.01 * (m / (1-0.9**t)) / (np.sqrt(v / (1-0.999**t)) + 1e-8)
    return params


def rollouts(z, params):
    # Shape of each level: (background, start, sequence, latent coordinate).
    level = z[:, :, None, :]
    levels = []
    for _ in range(4):
        next_codes = [_encode(level, *params[4+4*a:8+4*a])[0] for a in range(4)]
        level = np.stack(next_codes, axis=-2).reshape(*z.shape[:2], -1, z.shape[-1])
        levels.append(level)
    return np.concatenate(levels, axis=2)


def choice(cost):
    best = cost == cost.min(axis=-1, keepdims=True)
    return ((best & SUCCESS).sum(-1) / best.sum(-1)).mean()


def ranking(cost):
    metrics = []
    for row, ok in zip(cost.transpose(1, 0, 2), SUCCESS, strict=True):
        diff = row[:, ok, None] - row[:, None, ~ok]
        metrics.append(np.mean((diff < 0) + 0.5*(diff == 0)))
    return float(np.mean(metrics))


def evaluate(new, params):
    z = _encode(new, *params[:4])[0]
    predicted = rollouts(z, params)
    same = np.arange(len(z))
    src, dst = np.where(~np.eye(len(z), dtype=bool))

    def cost(outcomes, f, g):
        return ((outcomes[f[:, None], S] - z[g[:, None], G, None, :])**2).mean(-1)

    trans = cost(predicted, src, dst)
    exact = z[:, ENDS]
    oracle = cost(exact, src, dst)
    return dict(transfer=float(choice(trans)), unseen=float(choice(cost(predicted, same, same))),
                oracle=float(choice(oracle)), ranking=ranking(trans),
                oracle_ranking=ranking(oracle),
                gap=float(np.mean((z[src] - z[dst])**2)))


def verify():
    assert len(WORDS) == 340 and len(TASKS) == 56
    assert np.all(SUCCESS.any(1) & (~SUCCESS).any(1))
    assert np.isclose(choice(np.zeros((2, len(TASKS), len(WORDS)))), SUCCESS.mean())
    assert ranking(np.zeros((2, len(TASKS), len(WORDS)))) == 0.5
    onehot = np.eye(N)[None, :, :]
    perfect = ((onehot[:, ENDS[S]] - onehot[:, G, None, :])**2).sum(-1)
    assert choice(perfect) == ranking(perfect) == 1.0
    train, new, params = problem(42)
    rng = np.random.default_rng(43)
    eps = 1e-5
    for case in CASES.values():
        _, grads = objective(train, params, *case)
        for i, g in enumerate(grads):
            direction = rng.standard_normal(g.shape)
            direction /= np.linalg.norm(direction)
            up, down = list(params), list(params)
            up[i], down[i] = params[i] + eps*direction, params[i] - eps*direction
            derivative = (objective(train, up, *case)[0]-objective(train, down, *case)[0])/(2*eps)
            np.testing.assert_allclose(np.sum(direction*g), derivative, atol=2e-9, rtol=1e-5)
    out = rollouts(_encode(new, *params[:4])[0], params)
    for i, word in enumerate(WORDS):
        state = _encode(new[0, 0], *params[:4])[0]
        for a in word:
            state = _encode(state, *params[4+4*a:8+4*a])[0]
        np.testing.assert_allclose(out[0, 0, i], state, atol=1e-12, rtol=0)


def run():
    rows = []
    for seed in SEEDS:
        train, new, init = problem(seed)
        rows.append(dict(seed=seed, **{name: evaluate(new, fit(train, init, case))
                                     for name, case in CASES.items()}))
    return rows


def summarize(rows):
    np.testing.assert_equal([r['seed'] for r in rows], list(SEEDS))
    means = {case: {k: float(np.mean([row[case][k] for row in rows]))
                    for k in rows[0][case]} for case in CASES}
    idx = np.random.default_rng(20261215).integers(len(rows), size=(10000, len(rows)))
    effects = {}
    for compare in ('episode', 'mismatched'):
        delta = 100 * np.array([r['matched']['transfer'] - r[compare]['transfer'] for r in rows])
        lo, hi = np.quantile(delta[idx].mean(1), (0.025, 0.975))
        effects[f'matched_minus_{compare}'] = dict(pp=float(delta.mean()), ci95_pp=[float(lo), float(hi)])
    primary = effects['matched_minus_episode']
    return dict(means=means, effects=effects, task_pairs=len(TASKS), words=len(WORDS),
                random_success=float(SUCCESS.mean()),
                advance=primary['pp'] >= 5 and primary['ci95_pp'][0] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--save', action='store_true')
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    verify()
    print(f'Checks passed. {len(TASKS)} start-goal pairs, {len(WORDS)} candidates.', flush=True)
    if args.check_only:
        return
    rows = run()
    summary = summarize(rows)
    print(json.dumps(summary, indent=2), flush=True)
    if args.save:
        data = dict(python=platform.python_version(), numpy=np.__version__,
                    steps=STEPS, summary=summary, runs=rows)
        ARCHIVE.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.check:
        data = json.loads(ARCHIVE.read_text(encoding='utf-8'))
        np.testing.assert_allclose([row[c][k] for row in rows for c in CASES for k in row[c]],
                                   [row[c][k] for row in data['runs'] for c in CASES for k in row[c]],
                                   atol=1e-12, rtol=0)
        np.testing.assert_equal([r['seed'] for r in rows], [r['seed'] for r in data['runs']])
        np.testing.assert_equal(summary, data['summary'])
        print('Archived metrics reproduced.')


if __name__ == '__main__':
    main()
