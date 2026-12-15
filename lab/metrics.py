"""Exhaustive one-step planning on a ring with all rotations available."""

import numpy as np


def _policy(z, w, cross):
    # Axes are ordered episode pair, start, goal, action, coordinate.
    mask = np.eye(len(z), dtype=bool)
    src, dst = np.nonzero(~mask if cross else mask)
    predicted = np.einsum('epi,aij->epaj', z, w)
    delta = predicted[src, :, None, :, :] - z[dst, None, :, None, :]
    distance = np.sum(delta ** 2, axis=-1)
    best = distance == distance.min(axis=-1, keepdims=True)
    return best / best.sum(axis=-1, keepdims=True)


def metrics(z_train, z_new, z_strong, w) -> dict[str, float | None]:
    """Use row-vector latents and average uniformly over ordered pairs and positions."""
    z_train, z_new, z_strong, w = [np.asarray(x, dtype=float) for x in
                                  (z_train, z_new, z_strong, w)]
    _, n, d = z_train.shape
    if w.shape != (n, d, d) or any(z.shape[1:] != (n, d) for z in (z_new, z_strong)):
        raise ValueError('inconsistent ring or latent dimensions')
    if min(len(z_new), len(z_strong)) < 2:
        raise ValueError('cross-background planning needs at least two episodes')
    pos = np.arange(n)
    action = (pos[None, :] - pos[:, None]) % n

    def accuracy(policy):
        return float(np.take_along_axis(policy, action[None, :, :, None], axis=-1).mean())

    cross = _policy(z_new, w, True)
    # Rotate goal observations while preserving labels. Averaging every offset
    # must recover chance even for nonuniform action probabilities and ties.
    null = sum(accuracy(np.roll(cross, k, axis=2)) for k in range(n)) / n
    centered = z_train.reshape(-1, d) - z_train.mean(axis=(0, 1))
    cov = centered.T @ centered / len(centered)
    rank = None
    if np.trace(cov) >= 1e-10:
        values = np.linalg.eigvalsh(cov)
        positive = values[values > 0]
        p = positive / positive.sum()
        rank = float(np.exp(-p @ np.log(p)))
    return {
        'same': accuracy(_policy(z_train, w, False)),
        'unseen': accuracy(_policy(z_new, w, False)),
        'transfer': accuracy(cross),
        'strong': accuracy(_policy(z_strong, w, True)),
        'null': null,
        'sd': float(np.sqrt(np.trace(cov) / d)),
        'within_sd': float(np.sqrt(z_train.var(axis=1).mean())),
        'rank': rank,
    }
