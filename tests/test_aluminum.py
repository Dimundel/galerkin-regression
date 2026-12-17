"""Check the short reproduction against the rounded results in Table 6."""
import unittest

from scripts.aluminum import compare


class AluminumExample(unittest.TestCase):
    def test_primary_scores(self):
        scores = compare()
        for key, expected in (("chord", .2466), ("linear_both", .2278),
                              ("network_both", .2105)):
            with self.subTest(model=key):
                self.assertAlmostEqual(scores[key]["rmse_C"], expected, places=4)
