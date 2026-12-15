import unittest

import numpy as np

from lab.formula import BASELINES
from lab.model import _backward, _encode, fit


class ModelTest(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(85271)
        x = rng.standard_normal((2, 6, 3))
        params = [rng.standard_normal(shape) for shape in [(3, 5), (5,), (5, 4), (4,)]]
        z, hidden = _encode(x, *params)
        dz = rng.standard_normal(z.shape)
        gradients = _backward(x, hidden, params[2], dz)
        eps = 1e-6
        for p, grad in zip(params, gradients, strict=True):
            expected = np.empty_like(p)
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + eps
                plus = _encode(x, *params)[0]
                p[idx] = old - eps
                minus = _encode(x, *params)[0]
                p[idx] = old
                expected[idx] = ((plus - minus) * dz).sum() / (2 * eps)
            np.testing.assert_allclose(grad, expected, rtol=1e-6, atol=1e-8)

    def test_reproducibility(self):
        seed = 85272
        formula = BASELINES['episode']
        for steps, other in [(0, ()), (8, formula)]:
            a, b = fit(seed, formula, steps), fit(seed, other, steps)
            for first, second in zip(a, b, strict=True):
                np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(a[3], fit(seed + 1, formula, 8)[3]))

    def test_shapes_and_final_prediction_error(self):
        z, new, strong, w, mse = fit(85273, BASELINES['global'], steps=7)
        self.assertEqual(z.shape, (4, 6, 4))
        self.assertEqual(new.shape, (6, 6, 4))
        self.assertEqual(strong.shape, new.shape)
        self.assertEqual(w.shape, (6, 4, 4))
        expected = np.mean([(z @ w[a] - np.roll(z, -a, axis=1))**2 for a in range(6)])
        self.assertAlmostEqual(mse, expected, places=12)


if __name__ == '__main__':
    unittest.main()
