"""Algebraic, reference and forward checks for the temporal tests."""
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from research import heat, reference, selection, trajectories as tr, weak


class TimeOperators(unittest.TestCase):
    def test_derivative_sign_and_endpoints(self):
        t = .01 * np.arange(401)
        for method in ("box", "fd", "polynomial", "weak", "wsindy"):
            tests = weak.time_tests(401, .01, method, 40, 10)
            assert_allclose(tests.D @ np.ones_like(t), 0., atol=1e-12)
            # A linear ramp differentiates to one. The polynomial bump retains
            # a small quadrature error from replacing the integrals by sums.
            assert_allclose(tests.D @ t, tests.mass, rtol=2e-5, atol=1e-12)
        with self.assertRaises(ValueError):
            weak.time_tests(401, .01, "weak", 5, 1)
        with self.assertRaises(ValueError):
            weak.time_tests(401, .01, "weak", 40, 1, degree=0)

    def test_composite_trapezoid_for_exponent_one(self):
        test = weak.time_tests(5, .5, "weak", 4, 1, degree=1)
        assert_allclose(test.V.toarray(), [[0., .375, .5, .375, 0.]])
        assert_allclose(test.D.toarray(), [[-.5, -.5, 0., .5, .5]])

    def test_white_noise_and_gls_normal_matrix(self):
        tests = weak.time_tests(401, .01, "weak", 40, 10)
        gls = weak.time_tests(401, .01, "wsindy", 40, 10)
        assert_allclose(gls.D @ gls.D.T, np.eye(len(gls.D)), atol=2e-14)
        # Compare with explicit GLS on correlated rows.
        sigma = (tests.D @ tests.D.T).toarray()
        x = tests.V.toarray()
        assert_allclose(gls.V.T @ gls.V, x.T @ np.linalg.solve(sigma, x), atol=1e-13)
        assert_allclose(tests.mass, tests.mass[0])

    def test_observation_map_matches_window_balance(self):
        t, u = heat.load("al26.csv")
        for kind in ("box", "wsindy"):
            tests = weak.time_tests(len(t), t[1], kind, 12, 3)
            rows = heat.Balances(t, u, .0127, tests=tests)
            for mode in heat.MODES:
                X, Y = weak.heat_library(u, .0127, tests, mode=mode)
                assert_allclose(X[..., 0], rows.transform(rows.X, mode), atol=3e-7)
                assert_allclose(Y, rows.transform(rows.Y, mode), atol=3e-12)

    def test_single_mode_ambiguity(self):
        x, t = np.linspace(0, 1, 8), np.linspace(0, 4, 401)
        field = tr.solution(x, t, np.array([.05, .6, 0., 0.]), np.ones(1), np.ones(1))
        tests = weak.time_tests(len(t), t[1], "wsindy", 40, 10)
        X, _ = weak.heat_library(field.u, x[1], tests)
        z = np.pi * x[1]
        rate = 12 * np.sin(z/2)**2 / (x[1]**2 * (2 + np.cos(z)))
        assert_allclose(X[..., 0], rate * X[..., 1], atol=1e-11)

    def test_offsets_disappear_in_every_linear_column(self):
        field, _ = tr.sample("heat_loss_driven", 444)
        t, u, h = field.t, field.u, field.x[1]
        shift = np.random.default_rng(16).normal(size=len(field.x))
        tests = weak.time_tests(len(t), t[1], "wsindy", 40, 10)
        X, Y = weak.heat_library(u, h, tests, field.source)
        Z, W = weak.heat_library(u + shift, h, tests, field.source)
        assert_allclose(Y, W, atol=1e-12)
        assert_allclose(Z[..., 0] - X[..., 0], np.outer(tests.mass, np.diff(shift, n=2) / h**2),
                        atol=2e-11)
        for mode in ("time", "both"):
            projected = weak.transform(X, tests.mass, mode)
            assert_allclose(weak.transform(Z, tests.mass, mode), projected, atol=2e-11)
            assert_allclose(weak.transform(X, tests.mass, "time").reshape(len(tests.mass), -1).T
                            @ tests.mass, 0., atol=5e-10)
            args1 = tr.design(t, h, u, field.source, mode)
            args2 = tr.design(t, h, u + shift, field.source, mode)
            fit1 = selection.fit(*args1, "stlsq", .1)
            fit2 = selection.fit(*args2, "stlsq", .1)
            assert_array_equal(fit1[1], fit2[1])
            assert_allclose(fit1[0], fit2[0], atol=1e-11)

    def test_cost_of_random_offsets(self):
        field, _ = tr.sample("heat_loss_driven", 444)
        t, u, h = field.t, field.u, field.x[1]
        n, sd = u.shape[1], .05 * heat.rms(u)
        # The 2n equally weighted shifts have exactly mean zero and covariance sd² I.
        shifts = np.vstack([np.eye(n), -np.eye(n)]) * (sd * np.sqrt(n))
        for method in ("fd", "weak", "wsindy"):
            tests = weak.time_tests(len(u), t[1], method, 40, 10)
            for spatial in (False, True):
                mode = "space" if spatial else "raw"
                X, Y = weak.heat_library(u, h, tests, mode=mode)
                original = np.sum((Y - .03 * X[..., 0])**2)
                extra = tr.offset_energy(u, h, tests, sd, spatial) * np.sum(X[..., 0]**2)
                costs = []
                for shift in shifts:
                    Z, W = weak.heat_library(u + shift, h, tests, mode=mode)
                    costs.append(np.sum((W - .03 * Z[..., 0])**2))
                assert_allclose(np.mean(costs), original + .03**2 * extra, rtol=2e-12)

    def test_centering_for_equal_mass_tests(self):
        field, _ = tr.sample("heat_loss_driven", 42)
        u, t, h = field.u, field.t, field.x[1]
        for name, method in tr.CENTERED.items():
            tests = weak.time_tests(len(u), t[1], method, 40, 10)
            X, Y = weak.heat_library(u, h, tests, field.source, "time")
            Z, W, _ = tr.design(t, h, u + np.cos(field.x), field.source, name)
            assert_allclose(Z, X.reshape(-1, X.shape[-1]), atol=1e-11)
            assert_allclose(W, Y.ravel(), atol=1e-11)

    def test_nonconstant_drift_survives_projection(self):
        field, _ = tr.sample("heat_ideal_free", 342)
        u1 = tr.observe(field, 3, "one")
        u2 = tr.observe(field, 3, "drift")
        designs = [tr.design(field.t, field.x[1], data, field.source, "time") for data in (u1, u2)]
        self.assertGreater(np.linalg.norm(designs[0][0] - designs[1][0]), .1)

    def test_affine_correction_on_new_trajectories(self):
        field, _ = tr.sample("heat_loss_driven", 8_301_117)
        t, x = field.t, field.x
        base = tr.observe(field, 3, "one")
        shifted = tr.observe(field, 3, "drift") + np.sin(x)
        designs = [tr.design(t, x[1], u, field.source, "affine") for u in (base, shifted)]
        for old, new in zip(designs[0][:2], designs[1][:2]):
            assert_allclose(old, new, atol=1e-10)
        tests = weak.time_tests(21, .1, "wsindy", 20, 1)
        with self.assertRaisesRegex(ValueError, "contrasts"):
            weak.remove_drift(np.ones((1, 2)), tests, np.ones((21, 1)))

    def test_nonlinear_law_has_no_such_invariance(self):
        t, u = heat.load("al26.csv")
        altered = u.copy()
        altered[:, 3] += .2
        tests = weak.time_tests(len(t), t[1], "wsindy", 12, 3)
        network = heat.Network(4e-5, 48., *np.split(np.exp(heat.START), 2))
        residuals = [heat.Balances(t, temp, .0127, tests=tests).residual(network, "both")
                     for temp in (u, altered)]
        self.assertGreater(np.linalg.norm(residuals[1] - residuals[0]), .01)


class ExactSolutions(unittest.TestCase):
    def test_analytic_forcing(self):
        t = np.linspace(0, 2, 2001)
        x = np.linspace(0, 1, 20)
        a, k, b = .03, .4, 1.
        field = tr.solution(x, t, np.array([a, k, b, 0.]), np.array([2.]), np.array([1.]))
        expected = -(a * np.pi**2 + k) * field.u + field.source
        actual = np.gradient(field.u, t, axis=0, edge_order=2)
        assert_allclose(actual, expected, atol=1.5e-6)
        assert_allclose(field.u[0], 2 * np.sin(np.pi * x), atol=1e-14)

    def test_independent_splits_and_common_conditions(self):
        seeds = {s: {k for _, k, _, _ in tr.experiments(s)} for s in tr.SPLITS}
        self.assertEqual(len(seeds["validation"]), 96)
        self.assertEqual(len(seeds["test"]), 256)
        self.assertEqual(len(seeds["drift_check"]), 256)
        self.assertEqual(len(set.union(*seeds.values())), sum(map(len, seeds.values())))
        a, b = tr.sample("heat_loss_driven", 421)
        assert_array_equal(a.beta, b.beta)
        self.assertFalse(np.array_equal(a.u[0], b.u[0]))
        change = tr.observe(a, 421, "shift") - tr.observe(a, 421, "one")
        assert_allclose(np.diff(change, axis=0), 0., atol=1e-14)
        self.assertNotIn("drift", tr.PRIMARY)

    def test_solver_uses_no_future_state_or_true_parameter(self):
        _, case = tr.sample("heat_loss_driven", 552)
        modified = case.u.copy()
        modified[1:] = np.nan
        blind = replace(case, u=modified, beta=np.full(4, np.nan))
        laws = [case.beta, [.05, .5, 0., .3]]
        output = tr.predict(case, laws)
        assert_array_equal(output, tr.predict(blind, laws))
        assert_allclose(output[:, 0], np.tile(case.u[0], (2, 1)))
        assert_allclose(output[..., [0, -1]], 0.)

    def test_mesh_convergence(self):
        errors = []
        for n in (8, 15, 29):
            _, case = tr.sample("heat_loss_driven", 785, n)
            prediction = tr.predict(case, case.beta)[0]
            errors.append(np.linalg.norm(prediction - case.u) / np.linalg.norm(case.u))
        self.assertLess(errors[1], .32 * errors[0])
        self.assertLess(errors[2], .32 * errors[1])

    def test_single_mode_spatial_bias(self):
        # Insert the continuous derivative so time quadrature contributes no error.
        alpha, mode = .05, 2
        for nodes in (8, 15, 29):
            h = 1. / (nodes - 1)
            z = mode * np.pi * h
            u = np.sin(z * np.arange(nodes))[None, :]
            x = np.diff(u, n=2, axis=1) / h**2
            y = -alpha * (mode * np.pi)**2 * weak.nodal_mean(u)
            fitted = np.vdot(x, y) / np.vdot(x, x)
            ratio = z**2 * (2 + np.cos(z)) / (12 * np.sin(z/2)**2)
            assert_allclose(fitted / alpha, ratio, rtol=2e-14)

    def test_mesh_control(self):
        scores = tr.mesh_scores(tr.mesh_comparison(.15, grids=(8,), split="validation"))["8"]
        self.assertEqual(scores["n"], 96)
        self.assertGreater(scores["improved"], 48)
        self.assertGreater(scores["true_beta_error"], scores["fitted_beta_error"])

    def test_paper_benchmarks(self):
        result = reference.check()
        for trial in result["duffing"].values():
            self.assertEqual([r["degree"] for r in trial], list(range(1, 17)))
            self.assertTrue(trial[-1]["exact"])
            self.assertLess(trial[-1]["error"], 1e-8)
        self.assertTrue(result["pendulum"]["pooled_29"][-1]["exact"])
        self.assertEqual(result["pendulum"]["pooled"][-1]["rank"], 29)

    def test_paired_contrast_preserves_the_pairing(self):
        records = [dict(seed=j, family=tr.FAMILIES[0], condition="clean", method=m,
                        exact=int(j % 2), forecast_error=float(j), alpha_error=1.)
                   for j in range(7) for m in ("both", "wsindy")]
        stats = tr.paired_contrast(records, "clean", "both", draws=20)
        for result in stats.values():
            assert_allclose(result["interval"], 0.)
        with self.assertRaises(ValueError):
            tr.paired_contrast(records[:-1], "clean", "both")


if __name__ == "__main__":
    unittest.main()
