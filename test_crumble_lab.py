import unittest
from fractions import Fraction

import crumble_lab as c


class TestCrumbleLab(unittest.TestCase):
    def test_labels_exact(self):
        self.assertEqual(c.LABELS, 1_450_000)

    def test_rounding_band(self):
        lo, hi, width, rel = c.label_rounding_band()
        self.assertEqual((lo, hi, width), (1_445_000, 1_455_000, 10_000))
        self.assertEqual(rel, Fraction(1, 290))

    def test_unique_images(self):
        self.assertEqual(c.unique_images(2), 725_000)
        self.assertEqual(c.unique_images(5), 290_000)

    def test_clean_equivalent(self):
        self.assertEqual(c.clean_equivalent(Fraction(1, 10)), 1_305_000)
        self.assertEqual(c.clean_equivalent(Fraction(1, 2)), 725_000)
        self.assertEqual(c.clean_equivalent(0), c.LABELS)

    def test_effective_labels_correlation_cap(self):
        self.assertEqual(c.effective_labels(0), c.LABELS)
        self.assertAlmostEqual(float(c.effective_labels(Fraction(1, 1000))), 999.31, places=1)
        self.assertAlmostEqual(float(c.effective_labels(Fraction(1, 100))), 100.0, places=0)
        self.assertLess(c.effective_labels(Fraction(1, 10_000)), 10_000)

    def test_rank_one(self):
        self.assertEqual(c.rank_one_probability(4), Fraction(1, 5))
        self.assertEqual(c.rank_one_probability(19), Fraction(1, 20))

    def test_sign_pvalue_three_wins_not_significant(self):
        self.assertEqual(c.sign_pvalue(3), Fraction(1, 8))
        self.assertGreater(c.sign_pvalue(3), Fraction(1, 20))
        self.assertLess(c.sign_pvalue(5), Fraction(1, 20))

    def test_labeling_hours(self):
        self.assertEqual(c.labeling_hours(1), Fraction(1450, 36) * 10)
        self.assertAlmostEqual(float(c.labeling_hours(5)), 2013.8889, places=3)

    def test_breakeven(self):
        total = c.LABELS * 5
        self.assertEqual(c.breakeven_images(total, 10), 725_000)
        self.assertEqual(c.breakeven_images(total, 60), Fraction(362_500, 3))

    def test_epsilon_margin_compatible(self):
        self.assertTrue(c.margin_compatible(Fraction(1, 10**9)))
        self.assertFalse(c.margin_compatible(0))

    def test_excluded_category(self):
        claimed, unclaimed = c.excluded_category()
        self.assertEqual(len(claimed), 2)
        self.assertIn("initialization-based", unclaimed)

    def test_benchmark_counts(self):
        self.assertEqual(c.BENCHMARKS_WITH_WIN_CLAIM, 3)
        self.assertEqual(c.BENCHMARKS_TOTAL, 4)


if __name__ == "__main__":
    unittest.main()
