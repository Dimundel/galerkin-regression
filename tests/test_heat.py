"""Run with python -m unittest discover -s tests -v from the bundle root."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from research import heat as rod


class Records(unittest.TestCase):
    def test_records_and_splits(self):
        for pair, (n, k, m, dt) in zip(rod.PAIRS, [(168, 268, 8, 10),
                                                  (495, 494, 8, 10),
                                                  (2000, 2700, 7, 1)]):
            for name, length in ((pair.train, n), (pair.test, k)):
                t, u = rod.load(name)
                self.assertEqual(u.shape, (length, m))
                self.assertTrue(np.isfinite(u).all())
                assert_allclose(np.diff(t), dt)
                self.assertEqual(t[0], 0)
        # Cu sensor 1 is omitted. Sensors 2 and 8 supply the endpoints.
        assert_allclose(rod.load("Cu_vent.txt")[1][-1, [0, -1]], [56.1, 41.7])

    def test_ch4_and_short_window(self):
        t, u = rod.load("al26.csv")
        rows = rod.Balances(t, u, .0127)
        self.assertEqual(rows.Y.shape, (28, 6))
        assert_allclose(rows.d, [60] * 27 + [50])
        self.assertAlmostEqual(rows.Y[1, 2], 2.9 / 6)
        self.assertAlmostEqual(rows.X[1, 2], 114700.22940045872, places=5)
        assert_allclose(rows.integral(np.ones_like(t)), rows.d)
        self.assertAlmostEqual(rows.fit_linear("raw").alpha * 1e6, .7127785, 6)
        self.assertAlmostEqual(rows.fit_linear("both").alpha * 1e6, 39.716781, 5)

    def test_invalid_quadrature(self):
        t, u = rod.load("br26.csv")
        with self.assertRaises(ValueError):
            rod.Balances(t, u, .0127, seconds=17)
        t[1] += .2
        with self.assertRaises(ValueError):
            rod.Balances(t, u, .0127)


class Identification(unittest.TestCase):
    def test_offsets_including_both_boundaries(self):
        rng = np.random.default_rng(16)
        for pair in rod.PAIRS:
            t, u = rod.load(pair.train)
            delta = rng.normal(0, .2, u.shape[1])
            r = rod.Balances(t, u, pair.h)
            shifted = rod.Balances(t, u + delta, pair.h)
            assert_allclose(shifted.Y, r.Y, atol=1e-12)
            assert_allclose(shifted.X - r.X, np.outer(r.d, np.diff(delta, n=2) / pair.h**2),
                            atol=1e-7)
            for mode in ("time", "both"):
                self.assertAlmostEqual(shifted.fit_linear(mode).alpha * 1e6,
                                       r.fit_linear(mode).alpha * 1e6, places=8)

    def test_chord_identity_and_profiled_loss(self):
        t, u = rod.load("br26.csv")
        r = rod.Balances(t, u, .0127)
        expected = -r.integral((u - rod.chord(u))[:, 1:-1]) / r.h**2
        assert_allclose(r.X @ r.G, expected, atol=1e-7)
        raw = r.Y - 1e-5 * r.X
        c = np.linalg.lstsq(r.d[:, None], raw, rcond=None)[0]
        assert_allclose(r.transform(raw, "both"), (raw - r.d[:, None] @ c) @ r.G,
                        atol=1e-12)

    def test_loss_of_identifiability(self):
        # A steady curved profile has a nonzero design entirely in span(d).
        t = np.arange(10.)
        u = np.tile([0., 1., 3., 6.], (len(t), 1))
        r = rod.Balances(t, u, .01, 4)
        self.assertGreater(np.linalg.norm(r.X), 0)
        with self.assertRaisesRegex(ValueError, "identifiable"):
            r.fit_linear("both")

    def test_known_diffusivity(self):
        # Crank–Nicolson is exactly compatible with trapezoidal balances.
        h, alpha = .02, 4e-5
        t = np.arange(152.)
        M, D = rod.matrices(8, h)
        mass = M[1:-1, 1:-1]
        K = (D.T @ D)[1:-1, 1:-1] * (alpha / h)
        step = np.linalg.solve(mass + K / 2, mass - K / 2)
        u = np.zeros((len(t), 8))
        u[0, 1:-1] = [1., 1., 4., 3., 2., 1.]
        for i in range(len(t) - 1):
            u[i + 1, 1:-1] = step @ u[i, 1:-1]
        r = rod.Balances(t, u, h, seconds=10)
        for mode in rod.MODES:
            assert_allclose(r.fit_linear(mode).alpha, alpha, rtol=1e-10)


class ForwardProblem(unittest.TestCase):
    def setUp(self):
        self.p = rod.START
        self.net = rod.Network(4.8e-5, 45., *np.split(np.exp(self.p), 2))

    def test_network_derivatives(self):
        g = np.array([-60., -10., 0., 15., 80.])
        assert_allclose(self.net(-g), -self.net(g))
        self.assertTrue((self.net.slope(g) > 0).all())
        eps = 1e-5
        assert_allclose(self.net.slope(g), (self.net(g + eps) - self.net(g - eps)) / (2 * eps),
                        rtol=2e-8)
        J = self.net.jacobian(g)
        for i, diff in enumerate(eps * np.eye(8)):
            plus = rod.Network(4.8e-5, 45., *np.split(np.exp(self.p + diff), 2))
            minus = rod.Network(4.8e-5, 45., *np.split(np.exp(self.p - diff), 2))
            assert_allclose(J[:, i], (plus(g) - minus(g)) / (2 * eps), atol=1e-12)

    def test_constant_gradient_is_stationary(self):
        u = np.linspace(13., 19., 7)
        t = np.arange(5.)
        expected = np.tile(u, (len(t), 1))
        for law in (rod.Linear(4.8e-5), self.net):
            pred = rod.predict(t, u, expected[:, [0, -1]], .015, law, 2)
            assert_allclose(pred, expected, atol=1e-12)

    def test_one_step_with_moving_boundaries(self):
        h, tau, alpha = .015, 2., 4.8e-5
        initial = np.array([14., 15., 16., 16.])
        ends = np.array([[14., 16.], [14.2, 17.]])
        pred = rod.predict(np.array([0., tau]), initial, ends, h, rod.Linear(alpha), 1)
        M, D = rod.matrices(4, h)
        K = M + tau * alpha * D.T @ D / h
        rhs = M @ initial - K[:, [0, -1]] @ ends[1]
        assert_allclose(pred[1, 1:-1], np.linalg.solve(K[1:-1, 1:-1], rhs[1:-1]))
        assert_allclose(pred[:, [0, -1]], ends)

    def test_held_out_values_are_only_scored(self):
        t, u = rod.load("al28.csv")
        changed = u.copy()
        changed[1:, 1:-1] += 5
        curves = [rod.predict(t[:10], a[0], a[:10, [0, -1]], .0127, self.net, 5)
                  for a in (u, changed)]
        assert_allclose(*curves)
        self.assertEqual(rod.score(u, changed), {"rmse_C": 5., "mae_C": 5.})
        changed[0] = 100
        changed[:, [0, -1]] = 100
        self.assertEqual(rod.score(u, changed)["rmse_C"], 5.)

    def test_reported_aluminum_errors(self):
        pair = rod.PAIRS[0]
        t, u = rod.load(pair.train)
        r = rod.Balances(t, u, pair.h)
        laws = {"linear_both": r.fit_linear("both"),
                "network_raw": r.fit_network(pair.reference, "raw")}
        _, scores = rod.evaluate(pair, r, laws, refine=False)
        self.assertAlmostEqual(scores["linear_both"]["rmse_C"], .215163, 5)
        self.assertAlmostEqual(scores["network_raw"]["rmse_C"], 3.26537, 3)


if __name__ == "__main__":
    unittest.main()
