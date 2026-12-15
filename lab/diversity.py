"""Background groups and persistent Adam for the round 005 factorial study."""

import numpy as np

from .multistep import objective


CASES = {'teacher4': ('teacher', 1), 'rollout4': ('rollout', 1),
         'teacher16': ('teacher', 4), 'rollout16': ('rollout', 4)}


def problem(seed, states=13):
    """Generate all regimes together with separate random streams.

    Groups have independent background vectors but precisely the same
    observation noise in each of the four slots. Test noise is independent.
    No test background enters any training group.
    """
    streams = np.random.SeedSequence([seed, 5, 20261215]).spawn(5)
    position_rng, background_rng, noise_rng, test_rng, weight_rng = [
        np.random.default_rng(stream) for stream in streams]
    position = position_rng.standard_normal((states, 16))
    backgrounds = background_rng.standard_normal((4, 4, 1, 16))
    noise = 0.08*noise_rng.standard_normal((4, states, 16))
    groups = position[None, None]+backgrounds+noise[None]
    new = (position+test_rng.standard_normal((6, 1, 16)) +
           0.08*test_rng.standard_normal((6, states, 16)))

    def weight(d, h):
        return weight_rng.standard_normal((d, h))/np.sqrt(d)

    encoder = (weight(16, 32), np.zeros(32), weight(32, 8), np.zeros(8))
    predictors = tuple(x for _ in range(4) for x in
                       (weight(8, 16), np.zeros(16), weight(16, 8), np.zeros(8)))
    return groups, new, encoder+predictors


def group_schedule(case, steps):
    if case not in CASES or steps < 0:
        raise ValueError('unknown regime or negative steps')
    return np.arange(steps) % CASES[case][1]


def fit(groups, init, transitions, words_by_step, case):
    """Keep one Adam state across every change of the four-background batch."""
    params = tuple(x.copy() for x in init)
    first = [np.zeros_like(x) for x in params]
    second = [np.zeros_like(x) for x in params]
    indices = group_schedule(case, len(words_by_step))
    mode = CASES[case][0]
    for t, (group, words) in enumerate(zip(indices, words_by_step, strict=True), 1):
        loss, grads = objective(groups[group], params, transitions, words, mode)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in grads):
            raise FloatingPointError(f'non-finite objective/gradient at step {t}')
        for x, g, m, v in zip(params, grads, first, second, strict=True):
            m *= 0.9
            m += 0.1*g
            v *= 0.999
            v += 0.001*g*g
            x -= 0.01*(m/(1-0.9**t))/(np.sqrt(v/(1-0.999**t))+1e-8)
    if not all(np.isfinite(x).all() for x in params):
        raise FloatingPointError('non-finite fitted parameters')
    return params
