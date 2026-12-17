"""Numerical checks independent of archived results."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from research import pendulum, selection as sel, well


class Information(unittest.TestCase):
    def test_exact_threshold(self):
        # The squared projection of the second unit column onto the first equals q.
        for q in (0, .3, 2/3, .9, .99999):
            x = np.array([[1., np.sqrt(q)], [0., np.sqrt(1-q)]])
            data = sel.information(x, 1)
            assert_allclose(data["q"], q, atol=1e-14)
            repeat = np.vstack([x, x])
            cut = repeat.copy()
            cut[2:, 1] = 0.
            for key, design in (("repeat", repeat), ("cut", cut)):
                variance = np.linalg.inv(design.T @ design)[1, 1]
                assert_allclose(variance * data[key], 1., rtol=1e-9)
            if q != 2/3:
                self.assertEqual(data["cut"] > data["repeat"], q > 2/3)
            else:
                self.assertAlmostEqual(data["cut"], data["repeat"])

    def test_duplicate_column(self):
        x = np.array([[1., 1.], [2., 2.], [3., 3.]])
        info = sel.information(x, 0)
        self.assertAlmostEqual(info["repeat"], 0.)
        self.assertAlmostEqual(info["cut"], 7.)
        with self.assertRaises(ValueError):
            sel.information(np.zeros((2, 1)), 0)

    def test_independent_computation(self):
        for family in ("euler", "pendulum", "yeoh3_volume", "heat_loss_driven"):
            trial = sel.generate(family, 321)
            info = sel.check_variance(trial, repeats=12)
            for key in sel.ARMS:
                assert_allclose(info[key + "_pinv"] * info[key], 1., rtol=1e-9)

    def test_galerkin_and_strong_residual_differ(self):
        a = np.diag([1., 2.])
        v, f = np.array([1., 1.]), np.array([1., 0.])
        galerkin = (v @ f) / (v @ a @ v)
        least_squares = np.linalg.lstsq((a @ v)[:, None], f, rcond=None)[0][0]
        self.assertAlmostEqual(galerkin, 1/3)
        self.assertAlmostEqual(least_squares, 1/5)


class Design(unittest.TestCase):
    def test_repeat_and_cut_are_paired(self):
        trial = sel.generate("pendulum", 1402007)
        self.assertFalse(set(trial.train) & set(trial.test))
        self.assertEqual(len(trial.train), 96)
        self.assertEqual(len(trial.test), 32)
        j = trial.column
        assert_allclose(trial.clean_y - trial.clean_cut, trial.x[:, j] * trial.beta[j], atol=1e-12)
        assert_allclose(trial.repeated - trial.clean_y, trial.cut_y - trial.clean_cut, atol=1e-12)
        x0, y0 = trial.design("repeat")
        x1, y1 = trial.design("cut")
        assert_allclose(x0[:96], x1[:96])
        assert_allclose(y0[:96], y1[:96])
        assert_allclose(x1[96:, j], 0.)
        assert_allclose(np.delete(x0, j, axis=1), np.delete(x1, j, axis=1))

    def test_all_laws_without_noise(self):
        checked = 0
        for t in sel.trials("test"):
            row = sel.clean_check(t)
            self.assertLess(row["clean_ols"], 1e-10)
            self.assertLess(row["generator_error"], 1e-10)
            self.assertEqual(row["columns"], row["rank"])
            checked += 1
        self.assertEqual(checked, 440)

    def test_no_seed_reuse(self):
        val = {t.seed for t in sel.trials("validation")}
        test = {t.seed for t in sel.trials("test")}
        self.assertEqual((len(val), len(test)), (264, 440))
        self.assertFalse(val & test)

    def test_thresholding_and_units(self):
        x = np.eye(4) * np.array([1., .01, 100., .1])
        y = np.array([0., 1., -2., 0.])
        for method in ("ridge", "stlsq"):
            coef, mask = sel.fit(x, y, sel.scales(x, y), method, .03)
            assert_allclose(coef, [0., 100., -.02, 0.])
            self.assertEqual(mask.tolist(), [False, True, True, False])
        coef, mask = sel.fit(x, y, sel.scales(x, y), "stlsq", 10.)
        self.assertFalse(mask.any())
        assert_allclose(coef, 0.)

    def test_switched_pendulum_stays_at_rest(self):
        trial = sel.generate("pendulum", 1402007)
        t = np.linspace(0, 4, 401)
        assert_allclose(pendulum.trajectory(trial.beta, t, switch=True), 1.5)
        self.assertLess(pendulum.trajectory(trial.beta, t).min(), 0.)

    def test_well_snapshot(self):
        report, target, estimates = well.compare({"ols": 0., "ridge": .03, "stlsq": .03, "lasso": .033})
        self.assertEqual(target.shape, (60, 60))
        self.assertEqual(report["train_times"], [.015, .03])
        self.assertAlmostEqual(report["test_time"], .12)
        self.assertAlmostEqual(report["errors"]["flux"], .5444731, 6)
        self.assertAlmostEqual(report["errors"]["expanded"], .7943060, 6)
        assert_allclose(estimates["ridge"], estimates["stlsq"])


if __name__ == "__main__":
    unittest.main()
