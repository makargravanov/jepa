import unittest

import numpy as np

from lab.metrics import metrics


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.z = np.stack([np.eye(6)] * 3)
        self.w = np.stack([np.roll(np.eye(6), i, axis=1) for i in range(6)])

    def test_ideal_and_independently_rotated_backgrounds(self):
        strong = self.z.copy()
        strong[0] = np.roll(strong[0], 1, axis=0)
        result = metrics(self.z, self.z, strong, self.w)
        for key in ('same', 'unseen', 'transfer'):
            self.assertEqual(result[key], 1.0)
        self.assertAlmostEqual(result['strong'], 2 / 6)
        self.assertAlmostEqual(result['rank'], 5.0)
        self.assertAlmostEqual(result['sd'], np.sqrt(5) / 6)
        self.assertAlmostEqual(result['within_sd'], result['sd'])
        self.assertAlmostEqual(result['null'], 1 / 6)
        shifted = metrics(self.z, strong[:2], self.z, self.w)
        self.assertEqual(shifted['unseen'], 1.0)
        self.assertEqual(shifted['transfer'], 0.0)
        self.assertAlmostEqual(shifted['null'], 1 / 6)

    def test_collapse(self):
        z = np.zeros_like(self.z)
        result = metrics(z, z, z, self.w)
        self.assertIsNone(result['rank'])
        self.assertEqual(result['sd'], 0.0)
        self.assertEqual(result['within_sd'], 0.0)
        for key in ('same', 'unseen', 'transfer', 'strong', 'null'):
            self.assertAlmostEqual(result[key], 1 / 6)
        self.assertIsNone(metrics(self.z * 1e-6, z, z, self.w)['rank'])

    def test_background_only(self):
        z = np.broadcast_to(np.eye(6)[:3, None], self.z.shape)
        result = metrics(z, z, z, self.w)
        self.assertAlmostEqual(result['rank'], 2.0)
        self.assertEqual(result['within_sd'], 0.0)
        self.assertAlmostEqual(result['transfer'], 1 / 6)

    def test_partial_tie(self):
        z = np.array([[[1.], [2.]]] * 2)
        w = np.array([[[1.]], [[3.]]])
        # At start 0, goal 1, both predictions are one unit from the target.
        result = metrics(z, z, z, w)
        self.assertEqual(result['transfer'], (1 + 0.5 + 0 + 1) / 4)
        self.assertEqual(result['null'], 0.5)

    def test_random_negative_control(self):
        rng = np.random.default_rng(11)
        z = rng.normal(size=(5, 7, 4))
        w = rng.normal(size=(7, 4, 4))
        self.assertAlmostEqual(metrics(z, z, z, w)['null'], 1 / 7)


if __name__ == '__main__':
    unittest.main()
