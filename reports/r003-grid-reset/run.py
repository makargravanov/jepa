"""Exhaustively check reset words for small maps of blocked cells."""

from collections import Counter, deque
from itertools import combinations_with_replacement


DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
ACTIONS = 'LRUD'


def layout(rows):
    """Return free positions and a state-by-action transition table."""
    cells = [(r, c) for r, row in enumerate(rows) for c, cell in enumerate(row) if cell == '.']
    index = {p: i for i, p in enumerate(cells)}
    table = [tuple(index.get((r + dr, c + dc), i) for dr, dc in DIRECTIONS)
             for i, (r, c) in enumerate(cells)]
    return cells, table


def reachable(table):
    if not table:
        return set()
    todo = [0]
    seen = {0}
    for i in todo:
        for j in table[i]:
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return seen


def pair_routes(table):
    """Map each mergeable pair to a first move and next pair on a shortest route."""
    pairs = list(combinations_with_replacement(range(len(table)), 2))
    reverse = {p: [] for p in pairs}
    for i, j in pairs:
        for a, (x, y) in enumerate(zip(table[i], table[j], strict=True)):
            reverse[min(x, y), max(x, y)].append(((i, j), a))
    queue = deque((i, i) for i in range(len(table)))
    routes = dict.fromkeys(queue)
    while queue:
        pair = queue.popleft()
        for before, action in reverse[pair]:
            if before not in routes:
                routes[before] = (action, pair)
                queue.append(before)
    return routes


def reset_word(table, routes):
    """Compose pair merges and track all possible starts at each step."""
    image = set(range(len(table)))
    word = []
    while len(image) > 1:
        i, j = sorted(image)[:2]
        pair = (i, j)
        while routes[pair] is not None:
            action, pair = routes[pair]
            word.append(action)
            image = {table[s][action] for s in image}
    return word, image


def follow(table, start, word):
    for action in word:
        start = table[start][action]
    return start


def census(n):
    counts = Counter(connected=0, unsynchronized=0)
    for bits in range(1, 1 << (n * n)):
        rows = [''.join('.' if bits & (1 << (r * n + c)) else '#' for c in range(n))
                for r in range(n)]
        _, table = layout(rows)
        size = len(table)
        if len(reachable(table)) != size:
            continue
        counts['connected'] += 1
        routes = pair_routes(table)
        if len(routes) != size * (size + 1) // 2:
            counts['unsynchronized'] += 1
    return counts['connected'], counts['unsynchronized']


def main():
    # Diagonal-only routes provide a negative control for reversible dynamics.
    ring = [((i - 1) % 6, (i + 1) % 6) for i in range(6)]
    assert len(pair_routes(ring)) == 6
    for n in (2, 3, 4):
        print(n, *census(n))
    cells, table = layout(('....', '.##.', '..#.', '....'))
    word, terminal = reset_word(table, pair_routes(table))
    assert {follow(table, i, word) for i in range(len(table))} == terminal
    assert len(terminal) == 1
    print('reset', ''.join(ACTIONS[a] for a in word), cells[next(iter(terminal))])


if __name__ == '__main__':
    main()
