"""Observation families for the round 006 factorial study."""

import numpy as np

FAMILIES = ('vector', 'bilinear', 'pixels')
LAYOUT = ('....', '.##.', '..#.', '....')
CELLS = tuple((r, c) for r, row in enumerate(LAYOUT) for c, cell in enumerate(row)
              if cell == '.')
WALLS = tuple((r, c) for r, row in enumerate(LAYOUT) for c, cell in enumerate(row)
              if cell == '#')
FREE_PIXELS = tuple(4*r+c for r, c in CELLS)
WALL_PIXELS = tuple(4*r+c for r, c in WALLS)
MIX = 0.5
MARKER = 4.0
WALL_VALUE = -1.0


def _base(seed, states):
    """Return shared positions, backgrounds, noise and initialization."""
    if states != len(CELLS):
        raise ValueError(f'expected {len(CELLS)} states, got {states}')
    streams = np.random.SeedSequence([seed, 5, 20261215]).spawn(5)
    position_rng, background_rng, noise_rng, test_rng, weight_rng = [
        np.random.default_rng(stream) for stream in streams]
    position = position_rng.standard_normal((states, 16))
    backgrounds = background_rng.standard_normal((4, 4, 1, 16))
    noise = 0.08*noise_rng.standard_normal((4, states, 16))
    new_backgrounds = test_rng.standard_normal((6, 1, 16))
    new_noise = 0.08*test_rng.standard_normal((6, states, 16))

    def weight(d, h):
        return weight_rng.standard_normal((d, h))/np.sqrt(d)

    encoder = (weight(16, 32), np.zeros(32), weight(32, 8), np.zeros(8))
    predictors = tuple(x for _ in range(4) for x in
                       (weight(8, 16), np.zeros(16), weight(16, 8), np.zeros(8)))
    return (position, backgrounds, noise, new_backgrounds, new_noise,
            encoder+predictors)


def problem(seed, family, states=13):
    """Generate all regimes for one observation family.

    Every family uses the same position, background, noise and weight streams.
    The vector family is exactly the round 005 problem; the other families
    apply a fixed observation map to the same underlying nuisance variables.
    """
    if family not in FAMILIES:
        raise ValueError(f'unknown family {family!r}')
    position, backgrounds, noise, new_backgrounds, new_noise, init = _base(seed, states)
    if family == 'vector':
        groups = position[None, None]+backgrounds+noise[None]
        new = position+new_backgrounds+new_noise
    elif family == 'bilinear':
        groups = (position[None, None]+backgrounds +
                  MIX*position[None, None]*backgrounds+noise[None])
        new = position+new_backgrounds+MIX*position*new_backgrounds+new_noise
    else:
        marker = np.zeros((states, 16))
        marker[np.arange(states), FREE_PIXELS] = MARKER
        walls = np.full(16, WALL_VALUE)
        walls[list(FREE_PIXELS)] = 0.0
        image = marker+walls[None]
        groups = image[None, None]+backgrounds+noise[None]
        new = image+new_backgrounds+new_noise
    return groups, new, init
