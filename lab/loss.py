"""Action-conditioned ring loss and its analytic gradients, using NumPy only."""

import numpy as np

from .formula import Formula


def _std(x, axis):
    centered = x - x.mean(axis=axis, keepdims=True)
    sd = np.sqrt((centered ** 2).mean(axis=axis, keepdims=True) + 1e-6)
    return ((sd - 1) ** 2).mean(), (2 / x.size) * centered * ((sd - 1) / sd)


def loss_grad(z: np.ndarray, w: np.ndarray, formula: Formula):
    """Return scalar loss, dz and dw for z[episode, position, dim], w[action, dim, dim]."""
    episodes, n, d = z.shape
    if w.shape != (n, d, d):
        raise ValueError(f'expected w.shape={(n, d, d)}, got {w.shape}')
    positions = np.arange(n)
    actions = positions[:, None]
    pred = z[:, None] @ w  # (episode, action, position, dim)
    error = pred - z[:, (positions + actions) % n]
    loss = (error ** 2).mean()
    dpred = (2 / error.size) * error
    # Each target at p receives gradients from starts p-a. Only the MSE uses this path.
    dz = -dpred[:, actions, (positions - actions) % n].sum(axis=1)

    needed = {name for a, b, _ in formula for name in (a, b)}
    values = {'unit': 1.0}
    gradients = {}
    if 'std' in needed:
        values['std'], gradients['std'] = _std(z, (0, 1))
    if 'within' in needed:
        values['within'], gradients['within'] = _std(z, 1)
    if 'spread' in needed:
        values['spread'], gradients['spread'] = _std(pred, 1)
    if 'drift' in needed:
        offsets = z.mean(axis=1, keepdims=True) - z.mean(axis=(0, 1), keepdims=True)
        values['drift'] = (offsets ** 2).mean()
        gradients['drift'] = (2 / z.size) * offsets
    if 'cov' in needed:
        centered = z.reshape(-1, d) - z.mean(axis=(0, 1))
        cov = centered.T @ centered / (episodes * n)
        np.fill_diagonal(cov, 0)
        values['cov'] = (cov ** 2).sum() / d
        gradients['cov'] = (4 / z.size) * (centered @ cov).reshape(z.shape)
    if 'orth' in needed:
        diff = w.swapaxes(-1, -2) @ w - np.eye(d, dtype=w.dtype)
        values['orth'] = (diff ** 2).mean()
        gradients['orth'] = (4 / w.size) * (w @ diff)

    # Accumulate both derivatives of each product, including repeated factors.
    coeff = {name: 0.0 for name in needed}
    for a, b, weight in formula:
        loss += weight * values[a] * values[b]
        coeff[a] += weight * values[b]
        coeff[b] += weight * values[a]
    for name in ('std', 'within', 'drift', 'cov'):
        if name in gradients:
            dz += coeff[name] * gradients[name]
    if 'spread' in gradients:
        dpred += coeff['spread'] * gradients['spread']
    dz += (dpred @ w.swapaxes(-1, -2)).sum(axis=1)
    dw = (z[:, None].swapaxes(-1, -2) @ dpred).sum(axis=0)
    if 'orth' in gradients:
        dw += coeff['orth'] * gradients['orth']
    return float(loss), dz, dw
