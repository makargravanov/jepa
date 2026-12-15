"""Exact finite analogue of action-conditioned latent prediction. No training.

Observations are (background, position). A goal specifies the desired position
on a possibly different background. Actions rotate the ring by 0 through n-1.
Every code occurs exactly twice. Renaming codes leaves all scores unchanged.
"""

from itertools import product


def encoders(remaining, codes=()):
    # Pair the first unused observation with each possible partner in turn.
    if not remaining:
        yield {obs: i for i, pair in enumerate(codes) for obs in pair}
        return
    for j in range(1, len(remaining)):
        pair = (remaining[0], remaining[j])
        rest = remaining[1:j] + remaining[j + 1:]
        yield from encoders(rest, codes + (pair,))


def fit(code, n):
    """Return lookup tables only if both prediction tasks have zero error."""
    forward, inverse = {}, {}
    for (bg, x), z in code.items():
        for action in range(n):
            target = code[bg, (x + action) % n]
            if forward.setdefault((z, action), target) != target:
                return None
            if inverse.setdefault((z, target), action) != action:
                return None
    return forward, inverse


def successes(code, inverse, n, change_bg):
    hits = 0
    for bg, x, goal in product(range(2), range(n), range(n)):
        action = inverse[code[bg, x], code[bg ^ change_bg, goal]]
        hits += (x + action) % n == goal
    return hits


def probe(n):
    observations = tuple(product(range(2), range(n)))
    trials = 2 * n * n
    total = perfect = transfer = anchored = 0
    for code in encoders(observations):
        total += 1
        tables = fit(code, n)
        if tables is None:
            continue
        perfect += 1
        forward, inverse = tables
        same = successes(code, inverse, n, 0)
        changed = successes(code, inverse, n, 1)
        transfer += changed == trials
        # Extra data: one zero-motion transition with a background switch.
        anchor = forward[code[0, 0], 0] == code[1, 0]
        anchored += anchor
        assert same == trials and changed in (0, trials)
        assert anchor == (changed == trials)
        if n == 4:
            rows = [tuple(code[b, x] for x in range(n)) for b in range(2)]
            print(f'{rows}  same={same}/{trials}  changed={changed}/{trials}  anchor={anchor}')
    print(f'n={n}  balanced={total}  perfect={perfect}  transfer={transfer}  anchored={anchored}')
    return total, perfect, transfer, anchored


if __name__ == '__main__':
    for size in range(2, 7):
        probe(size)
