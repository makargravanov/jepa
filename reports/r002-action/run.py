"""Two by two: matching representations across backgrounds and classifying actions."""

import argparse
import json
from pathlib import Path
import platform
from statistics import fmean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.formula import BASELINES
from lab.loss import loss_grad
from lab.metrics import metrics
from lab.model import _backward, _encode, fit


SEEDS = range(3000, 3064)
VARIANTS = dict(base=(False, False), match=(True, False), action=(False, True), both=(True, True))
EPISODE = BASELINES['episode']
CE_WEIGHT = 0.1
DRAWS = 10000
BOOT_SEED = 20261215


def matching(z):
    # Average over unordered pairs via sum_{i<j} ||x_i-x_j||^2 = E sum_i ||x_i-mean||^2.
    episodes = len(z)
    residual = z - z.mean(axis=0, keepdims=True)
    scale = 2 * episodes / (episodes - 1)
    return scale * (residual**2).mean(), (2 * scale / z.size) * residual


def make_head(seed):
    rng = np.random.default_rng([seed, 1])
    return (rng.standard_normal((4, 24)) / np.sqrt(4), np.zeros(24),
            rng.standard_normal((24, 6)) / np.sqrt(24), np.zeros(6))


def inverse(z, head):
    # Axes are episode, start, end, coordinate. Include the zero action.
    delta = z[:, None, :, :] - z[:, :, None, :]
    logits, hidden = _encode(delta, *head)
    n = z.shape[1]
    pos = np.arange(n)
    action = (pos[None, :] - pos[:, None]) % n
    target = np.eye(n)[action]
    logits -= logits.max(axis=-1, keepdims=True)
    prob = np.exp(logits)
    normalizer = prob.sum(axis=-1, keepdims=True)
    logprob = logits - np.log(normalizer)
    loss = -CE_WEIGHT * (target * logprob).sum(axis=-1).mean()
    accuracy = float((logits.argmax(axis=-1) == action).mean())
    dlogit = (CE_WEIGHT / (len(z) * n * n)) * (prob / normalizer - target)
    grads = _backward(delta, hidden, head[2], dlogit)
    ddelta = ((dlogit @ head[2].T) * (1 - hidden**2)) @ head[0].T
    dz = ddelta.sum(axis=1) - ddelta.sum(axis=2)
    return loss, dz, grads, accuracy


def train(seed, match, action, steps=200):
    # Match lab.model.fit's exact draws and Adam update order, adding optional parameters.
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((6, 16))
    bg = rng.standard_normal((4, 1, 16))
    x = pos + bg + 0.08 * rng.standard_normal((4, 6, 16))
    u = rng.standard_normal((16, 24)) / np.sqrt(16)
    v = rng.standard_normal((24, 4)) / np.sqrt(24)
    w = rng.standard_normal((6, 4, 4)) / np.sqrt(4)
    encoder = (u, np.zeros(24), v, np.zeros(4))
    head = make_head(seed) if action else ()
    params = (*encoder, w, *head)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        z, hidden = _encode(x, *encoder)
        loss, dz, dw = loss_grad(z, w, EPISODE)
        if match:
            extra, grad = matching(z)
            loss += extra
            dz += grad
        head_grads = ()
        if action:
            extra, grad, head_grads, _ = inverse(z, head)
            loss += extra
            dz += grad
        if not np.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at step {t}')
        grads = (*_backward(x, hidden, v, dz), dw, *head_grads)
        for p, g, m, s in zip(params, grads, first, second, strict=True):
            m *= 0.9
            m += 0.1 * g
            s *= 0.999
            s += 0.001 * g**2
            p -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)

    train_z, _ = _encode(x, *encoder)
    mse = loss_grad(train_z, w, ())[0]
    head_score = inverse(train_z, head)[3] if action else None
    new_bg = rng.standard_normal((6, 1, 16))
    texture = 0.08 * rng.standard_normal((6, 6, 16))
    new, _ = _encode(pos + new_bg + texture, *encoder)
    strong, _ = _encode(pos + 2 * new_bg + texture, *encoder)
    return (train_z, new, strong, w, mse), head_score


def max_error(fn, param, analytic):
    numeric = np.zeros_like(param)
    for index in np.ndindex(param.shape):
        value = param[index]
        param[index] = value + 1e-6
        plus = fn()
        param[index] = value - 1e-6
        minus = fn()
        param[index] = value
        numeric[index] = (plus - minus) / 2e-6
    np.testing.assert_allclose(analytic, numeric, rtol=0, atol=1e-8)
    return float(np.max(np.abs(analytic - numeric)))


def checks():
    z = np.random.default_rng(42).normal(size=(4, 6, 4))
    loss, grad = matching(z)
    pairs = np.triu_indices(4, 1)
    np.testing.assert_allclose(loss, ((z[pairs[0]] - z[pairs[1]])**2).mean())
    errors = dict(match=max_error(lambda: matching(z)[0], z, grad))
    head = make_head(42)
    loss, dz, grads, _ = inverse(z, head)
    errors['action_z'] = max_error(lambda: inverse(z, head)[0], z, dz)
    errors['head'] = max(max_error(lambda: inverse(z, head)[0], p, g)
                         for p, g in zip(head, grads, strict=True))
    # Independent loop over start and rotation checks the labels and change direction.
    nll = []
    for episode in z:
        for x in range(6):
            for a in range(6):
                delta = episode[(x + a) % 6] - episode[x]
                logits = np.tanh(delta @ head[0] + head[1]) @ head[2] + head[3]
                nll.append(np.logaddexp.reduce(logits) - logits[a])
    np.testing.assert_allclose(loss, CE_WEIGHT * np.mean(nll))
    for steps in (0, 200):
        reference = fit(42, EPISODE, steps=steps)
        cases = VARIANTS.values() if steps == 0 else [VARIANTS['base']]
        for case in cases:
            outputs, _ = train(42, *case, steps=steps)
            for actual, expected in zip(outputs, reference, strict=True):
                np.testing.assert_array_equal(actual, expected)
    return dict(max_gradient_error=errors, base_matches_fit=True, same_initial_outputs=True)


def measure(seed, match, action):
    (tr, new, strong, w, mse), head_score = train(seed, match, action)
    row = metrics(tr, new, strong, w)
    np.testing.assert_allclose(row['null'], 1 / 6, rtol=0, atol=1e-12)
    return dict(seed=seed, **row, mse=mse, head_train_accuracy=head_score)


def summary(runs):
    means = {}
    for name, rows in runs.items():
        if [row['seed'] for row in rows] != list(SEEDS):
            raise ValueError('unexpected seeds')
        means[name] = {}
        for key in rows[0]:
            if key != 'seed':
                values = [r[key] for r in rows if r[key] is not None]
                means[name][key] = fmean(values) if values else None
    t = {name: np.array([r['transfer'] for r in rows]) for name, rows in runs.items()}
    primary = t['both'] - t['match']
    independent = t['action'] - t['base']
    diffs = dict(both_minus_match=primary, action_minus_base=independent,
                 match_minus_base=t['match'] - t['base'], both_minus_base=t['both'] - t['base'],
                 interaction=primary - independent)
    indices = np.random.default_rng(BOOT_SEED).integers(0, len(SEEDS), size=(DRAWS, len(SEEDS)))
    effects = {}
    for name, diff in diffs.items():
        ci = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
        effects[name] = dict(delta_pp=100 * float(diff.mean()), ci95_pp=(ci * 100).tolist())
    return means, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write the per-seed JSON report')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    verified = checks()
    print(verified, flush=True)
    if args.check_only:
        return
    runs = {name: [measure(seed, *case) for seed in SEEDS] for name, case in VARIANTS.items()}
    means, effects = summary(runs)
    for name, row in means.items():
        print(name, row)
    print(effects)
    if args.output:
        report = dict(python=platform.python_version(), numpy=np.__version__, checks=verified,
                      steps=200, action_weight=CE_WEIGHT, matching_weight=1,
                      bootstrap=dict(seed=BOOT_SEED, draws=DRAWS), means=means,
                      transfer_contrasts=effects, runs=runs)
        with args.output.open('w', encoding='utf-8') as stream:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=stream)


if __name__ == '__main__':
    main()
