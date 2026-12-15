import json
import unittest

from lab.codex import parse
from lab.pilot import DEV, TEST, best, candidates, compare


class PilotTest(unittest.TestCase):
    def test_selection(self):
        self.assertTrue(set(DEV).isdisjoint(TEST))
        self.assertEqual(len(set(candidates().values())), 11)
        scores = {name: {'mean': {'transfer': x}} for name, x in
                  [('c', 0.5), ('b', 0.5), ('a', 0.4)]}
        self.assertEqual(best(scores, scores), 'b')

    def test_invalid_proposals(self):
        for a, w in [('bad', 1), ('cov', True), ('std', -1), ('std', float('nan'))]:
            row = dict(terms=[dict(a=a, b='unit', weight=w)], rationale='test')
            with self.assertRaises(ValueError):
                parse(json.dumps(dict(candidates=[row])), 1)

    def test_paired_effect(self):
        base = [dict(seed=i, transfer=i / 8) for i in range(5)]
        other = [dict(seed=i, transfer=(i + 1) / 8) for i in range(5)]
        self.assertEqual(compare(other, base), dict(delta_pp=12.5, ci95_pp=[12.5, 12.5],
                                                   advance=True))
        self.assertFalse(compare(base, base)['advance'])
        with self.assertRaises(ValueError):
            compare(other[::-1], base)
