"""Cross-check the small-library Lasso and the two linear heat solvers."""
from itertools import product
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from research import heat, selection
from research.lasso import lasso


def enumerate_signs(x, y, penalty):
    """Independent check by solving every possible four-variable sign pattern."""
    for sign in product((-1, 0, 1), repeat=x.shape[1]):
        active = np.flatnonzero(sign)
        z = x[:, active]
        w = np.zeros(x.shape[1])
        w[active] = np.linalg.solve(z.T @ z, z.T @ y - len(y) * penalty * np.take(sign, active))
        if not np.array_equal(np.sign(w), sign):
            continue
        if np.max(abs(x.T @ (y - x @ w) / len(y))) <= penalty + 1e-10:
            return w
    raise AssertionError("No optimum found")


class Lasso(unittest.TestCase):
    def test_exact_soft_threshold(self):
        x = np.eye(4) * 2
        y = x @ np.array([-.5, 0., 1., 2.])
        assert_allclose(lasso(x, y, .5), [0., 0., .5, 1.5])
        assert_allclose(lasso(x, y, 4), 0.)
        with self.assertRaises(ValueError):
            lasso(x, y, 0.)

    def test_correlated_library_against_enumeration(self):
        rng = np.random.default_rng(815)
        for _ in range(12):
            x = rng.normal(size=(64, 4))
            x[:, 1] = x[:, 0] + .1 * x[:, 1]
            y = x @ rng.normal(size=4) + rng.normal(size=64)
            for penalty in (.001, .01, .1, 1.):
                assert_allclose(lasso(x, y, penalty), enumerate_signs(x, y, penalty), atol=1e-9)

    def test_mask_is_selected_before_refit(self):
        trial = selection.generate("pendulum", 1402007)
        x, y = trial.design("cut")
        sx, sy = selection.scale_trial(trial)
        target = lasso(x / sx, y / sy, .03)
        beta, mask = selection.fit(x, y, (sx, sy), "lasso", .03)
        assert_array_equal(mask, target != 0)
        assert_allclose(x[:, mask].T @ (y - x @ beta), 0., atol=1e-9)

    def test_kkt_across_catalogue(self):
        for i, family in enumerate(selection.LAWS, 1):
            trial = selection.generate(family, i * 100_000 + 2000)
            sx, sy = selection.scale_trial(trial)
            for arm in selection.ARMS:
                x, y = trial.design(arm)
                x, y = x / sx, y / sy
                for penalty in (1e-5, .033, .2):
                    w = lasso(x, y, penalty)
                    cor = x.T @ (y - x @ w) / len(x)
                    assert_allclose(cor[w != 0.], penalty * np.sign(w[w != 0.]), atol=1e-9)
                    self.assertTrue(np.all(abs(cor[w == 0.]) <= penalty + 1e-9))


class Solver(unittest.TestCase):
    def test_linear_update_matches_newton(self):
        class SameLaw:
            def __call__(self, g):
                return 3e-5 * g

            def slope(self, g):
                return np.full_like(g, 3e-5)

        t, u = heat.load("al28.csv")
        runs = [heat.predict(t[:17], u[0], u[:17, [0, -1]], .0127, law, 5)
                for law in (heat.Linear(3e-5), SameLaw())]
        assert_allclose(*runs, atol=1e-11)

    def test_reject_anti_diffusion(self):
        pair = heat.PAIRS[1]
        rows = heat.windows(pair)
        alpha = rows.linear_coefficient("raw")
        self.assertLess(alpha, 0.)
        curves, scores = heat.evaluate(pair, rows, {"linear_raw": heat.Linear(alpha)})
        self.assertNotIn("linear_raw", curves)
        self.assertIsNone(scores["linear_raw"]["rmse_C"])
        self.assertLess(scores["linear_raw"]["alpha_mm2_s"], 0.)

    def test_offset_invariance_on_records(self):
        for pair in heat.PAIRS:
            t, u = heat.load(pair.train)
            rows = heat.windows(pair)
            u[:, 3] += .2
            shifted = heat.Balances(t, u, pair.h, tests=rows.tests)
            assert_allclose(shifted.linear_coefficient("both"), rows.linear_coefficient("both"),
                            rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
