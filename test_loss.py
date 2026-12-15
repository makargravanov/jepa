import unittest

import numpy as np

from lab.formula import PENALTIES
from lab.loss import loss_grad


LINEAR = tuple((name, 'unit', 0.25) for name in PENALTIES)
PRODUCTS = (('std', 'within', 1.2), ('orth', 'spread', 0.7),
            ('cov', 'drift', 0.3), ('spread', 'spread', 2.0))


class LossTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.z = rng.normal(size=(2, 4, 3))
        self.w = rng.normal(size=(4, 3, 3))

    def test_reference_values(self):
        z, w = self.z, self.w
        _, n, d = z.shape
        pred = np.stack([z @ matrix for matrix in w], axis=2)
        targets = np.stack([np.roll(z, -a, axis=1) for a in range(n)], axis=2)
        mse = np.mean((pred - targets) ** 2)
        self.assertAlmostEqual(loss_grad(z, w, ())[0], mse)

        def penalty(x, axis):
            return np.mean((np.sqrt(x.var(axis=axis) + 1e-6) - 1) ** 2)

        cov = np.cov(z.reshape(-1, d).T, bias=True)
        expected = {
            'std': penalty(z, (0, 1)),
            'within': penalty(z, 1),
            'spread': penalty(pred, 2),
            'cov': np.sum(cov[~np.eye(d, dtype=bool)] ** 2) / d,
            'drift': z.mean(axis=1).var(axis=0).mean(),
            'orth': np.mean([(matrix.T @ matrix - np.eye(d)) ** 2 for matrix in w]),
        }
        for name, value in expected.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(loss_grad(z, w, ((name, 'unit', 1),))[0], mse + value)

    def test_finite_differences(self):
        step = 1e-5
        for formula in [(), LINEAR, PRODUCTS]:
            with self.subTest(formula=formula):
                _, dz, dw = loss_grad(self.z, self.w, formula)
                for x, grad in [(self.z, dz), (self.w, dw)]:
                    numerical = np.empty_like(x)
                    for i in np.ndindex(x.shape):
                        original = x[i]
                        x[i] = original + step
                        hi = loss_grad(self.z, self.w, formula)[0]
                        x[i] = original - step
                        lo = loss_grad(self.z, self.w, formula)[0]
                        x[i] = original
                        numerical[i] = (hi - lo) / (2 * step)
                    np.testing.assert_allclose(grad, numerical, atol=1e-8, rtol=1e-6)

    def test_independent_episode_shifts(self):
        def shift(x):
            return np.stack([np.roll(x[0], 1, axis=0), np.roll(x[1], -2, axis=0)])

        for formula in [(), LINEAR, PRODUCTS]:
            with self.subTest(formula=formula):
                base, dz, dw = loss_grad(self.z, self.w, formula)
                changed, shifted_dz, shifted_dw = loss_grad(shift(self.z), self.w, formula)
                self.assertAlmostEqual(base, changed)
                np.testing.assert_allclose(shifted_dz, shift(dz), atol=1e-12)
                np.testing.assert_allclose(shifted_dw, dw, atol=1e-12)

    def test_zero_representation_is_stationary_with_identity_predictors(self):
        z = np.zeros_like(self.z)
        w = np.broadcast_to(np.eye(3), self.w.shape)
        loss, dz, dw = loss_grad(z, w, LINEAR)
        self.assertAlmostEqual(loss, 0.25 * 3 * (1 - 0.001) ** 2)
        np.testing.assert_array_equal(dz, 0)
        np.testing.assert_array_equal(dw, 0)


if __name__ == '__main__':
    unittest.main()
