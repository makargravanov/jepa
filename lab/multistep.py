"""Differentiable teacher-forced and recursive prediction, using NumPy only."""

import numpy as np

from .loss import _std
from .model import _backward, _encode


CASES = ('teacher', 'rollout', 'terminal')


def prediction_loss(z, predictors, transitions, words, case):
    """Return MSE, latent gradients and four predictor blocks' gradients.

    Every word starts at every observed state in every background. Targets
    remain differentiable; recursive inputs are differentiated through time.
    Scatter-add is essential because blocked moves repeat physical states.
    """
    words = np.asarray(words)
    if case not in CASES or words.ndim != 2 or not words.size:
        raise ValueError('expected a known case and nonempty (word, depth) actions')
    if np.any((words < 0) | (words >= 4)):
        raise ValueError('actions must be integers between zero and three')
    if not np.issubdtype(words.dtype, np.integer):
        raise ValueError('actions must be integers')
    qcount, horizon = words.shape
    if transitions.shape != (z.shape[1], 4) or len(predictors) != 16:
        raise ValueError('inconsistent transition table or predictor blocks')
    dz = np.zeros_like(z)
    grads = [np.zeros_like(x) for x in predictors]
    loss = 0.0
    for word in words:
        state = np.arange(z.shape[1])
        current = z
        cache = []
        for depth, action in enumerate(word):
            source = z[:, state] if case == 'teacher' else current
            block = predictors[4*action:4*action+4]
            current, hidden = _encode(source, *block)
            successor = transitions[state, action]
            error = current - z[:, successor]
            weight = (float(depth == horizon-1) / qcount if case == 'terminal'
                      else 1 / (qcount * horizon))
            loss += weight * np.mean(error**2)
            dp = (2 * weight / error.size) * error
            np.add.at(dz, (slice(None), successor), -dp)
            cache.append((state, action, source, hidden, dp))
            state = successor
        carry = np.zeros_like(z)
        for state, action, source, hidden, dp in reversed(cache):
            block = predictors[4*action:4*action+4]
            dout = dp + carry
            for i, grad in enumerate(_backward(source, hidden, block[2], dout)):
                grads[4*action+i] += grad
            din = ((dout @ block[2].T) * (1-hidden**2)) @ block[0].T
            if case == 'teacher':
                np.add.at(dz, (slice(None), state), din)
            else:
                carry = din
        if case != 'teacher':
            dz += carry
    return float(loss), dz, tuple(grads)


def objective(train, params, transitions, words, case):
    z, hidden = _encode(train, *params[:4])
    mse, dz, pgrads = prediction_loss(z, params[4:], transitions, words, case)
    within, dwithin = _std(z, 1)
    flat = z.reshape(-1, z.shape[-1])
    centered = flat-flat.mean(0)
    cov = centered.T @ centered / len(flat)
    np.fill_diagonal(cov, 0)
    cov_loss = np.sum(cov**2) / z.shape[-1]
    dz += dwithin + (0.4 / z.size) * (centered @ cov).reshape(z.shape)
    loss = mse + within + 0.1*cov_loss
    return float(loss), _backward(train, hidden, params[2], dz) + pgrads


def schedule(seed, steps=300, horizon=4):
    """Separate RNG stream; all cases receive precisely the same trajectories."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4, 20261215]))
    base = rng.integers(4, size=(steps, 1, horizon))
    return (base + np.arange(4)[None, :, None]) % 4


def fit(train, init, transitions, words_by_step, case):
    params = tuple(x.copy() for x in init)
    first = [np.zeros_like(x) for x in params]
    second = [np.zeros_like(x) for x in params]
    for t, words in enumerate(words_by_step, 1):
        loss, grads = objective(train, params, transitions, words, case)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads):
            raise FloatingPointError(f'non-finite objective/gradient at step {t}')
        for x, g, m, v in zip(params, grads, first, second, strict=True):
            m *= 0.9
            m += 0.1*g
            v *= 0.999
            v += 0.001*g*g
            x -= 0.01 * (m / (1-0.9**t)) / (np.sqrt(v / (1-0.999**t)) + 1e-8)
    if not all(np.isfinite(x).all() for x in params):
        raise FloatingPointError('non-finite fitted parameters')
    return params
