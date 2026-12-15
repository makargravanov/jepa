"""Exhibit aligned and shifted global optima on the pilot's 24 training inputs."""

import numpy as np

from lab.formula import PENALTIES
from lab.loss import loss_grad
from lab.metrics import metrics
from lab.model import _encode
from lab.pilot import candidates


def rotations():
    w = np.zeros((6, 4, 4))
    for h in (1, 2):
        block = slice(2 * h - 2, 2 * h)
        for action in range(6):
            angle = h * np.pi * action / 3
            c, s = np.cos(angle), np.sin(angle)
            w[action, block, block] = [[c, s], [-s, c]]  # row vectors
    return w


def interpolate(x, targets):
    # Thresholds separate the sorted observations. In the steep limit columns
    # are step functions, the first being constant +1; row differences span
    # the other 23 coordinates. Solve for a finite, well-conditioned slope.
    t = np.sort(x[..., 0].reshape(-1))
    gap = np.diff(t).min()
    if gap <= 0:
        raise ValueError('need distinct projections')
    thresholds = np.r_[t[0] - gap, (t[1:] + t[:-1]) / 2]
    u = np.zeros((16, 24))
    u[0] = 6 / gap
    b = -u[0] * thresholds
    hidden = np.tanh(x @ u + b).reshape(24, 24)
    v = np.linalg.solve(hidden, targets.reshape(24, 4))
    z, _ = _encode(x, u, b, v, np.zeros(4))
    np.testing.assert_allclose(z, targets, atol=1e-12, rtol=0)
    return z


def check(seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((6, 16)) + rng.standard_normal((4, 1, 16))
         + 0.08 * rng.standard_normal((4, 6, 16)))
    w = rotations()
    formulas = list(candidates().values()) + [((p, 'unit', 1.0),) for p in PENALTIES]
    for offset, expected in [(np.zeros(4), 1), (np.arange(4), 0)]:
        theta = (np.arange(6) + offset[:, None]) * (np.pi / 3)
        targets = np.sqrt(2 * (1 - 1e-6)) * np.stack(
            [np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta)], axis=-1)
        z = interpolate(x, targets)
        # The same four observed backgrounds are used in every slot on purpose.
        scores = metrics(z, z, z, w)
        maximum = max(loss_grad(z, w, f)[0] for f in formulas)
        np.testing.assert_allclose([scores['rank'], scores['same'], scores['transfer']],
                                   [4, 1, expected], atol=1e-12, rtol=0)
        if not 0 <= maximum < 1e-20:
            raise ArithmeticError(maximum)
        print(f"offset={offset.tolist()} max_loss={maximum:.3g} rank={scores['rank']:.6f} "
              f"same={scores['same']:.1%} cross_train={scores['transfer']:.1%}")


if __name__ == '__main__':
    check()
