"""Full-batch training on six rotations with a shared NumPy encoder."""

import numpy as np

from .formula import Formula
from .loss import loss_grad


def _encode(x, u, b, v, c):
    hidden = np.tanh(x @ u + b)
    return hidden @ v + c, hidden


def _backward(x, hidden, v, dz):
    # dz already includes the predictor and target branches of every transition.
    x = x.reshape(-1, x.shape[-1])
    hidden = hidden.reshape(-1, hidden.shape[-1])
    dz = dz.reshape(-1, dz.shape[-1])
    dh = (dz @ v.T) * (1 - hidden**2)
    return x.T @ dh, dh.sum(axis=0), hidden.T @ dz, dz.sum(axis=0)


def fit(seed: int, formula: Formula, steps: int = 200):
    """Return train, new, doubled-background latents, action matrices and train MSE."""
    if steps < 0:
        raise ValueError('negative training steps')
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((6, 16))
    bg = rng.standard_normal((4, 1, 16))
    train = pos + bg + 0.08 * rng.standard_normal((4, 6, 16))

    # Independent Gaussian weights with variance 1 / fan_in, zero encoder biases.
    u = rng.standard_normal((16, 24)) / np.sqrt(16)
    v = rng.standard_normal((24, 4)) / np.sqrt(24)
    w = rng.standard_normal((6, 4, 4)) / np.sqrt(4)
    encoder = (u, np.zeros(24), v, np.zeros(4))
    params = (*encoder, w)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]

    for t in range(1, steps + 1):
        z, hidden = _encode(train, *encoder)
        loss, dz, dw = loss_grad(z, w, formula)
        if not np.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {t}')
        grads = (*_backward(train, hidden, v, dz), dw)
        for p, g, m, s in zip(params, grads, first, second, strict=True):
            m *= 0.9
            m += 0.1 * g
            s *= 0.999
            s += 0.001 * g**2
            p -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)

    z_train, _ = _encode(train, *encoder)
    pred_mse = float(loss_grad(z_train, w, ())[0])
    new_bg = rng.standard_normal((6, 1, 16))
    texture = 0.08 * rng.standard_normal((6, 6, 16))
    z_new, _ = _encode(pos + new_bg + texture, *encoder)
    z_strong, _ = _encode(pos + 2 * new_bg + texture, *encoder)
    if not all(np.isfinite(a).all() for a in (z_train, z_new, z_strong, w, pred_mse)):
        raise FloatingPointError('non-finite model output')
    return z_train, z_new, z_strong, w, pred_mse
