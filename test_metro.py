import unittest
import numpy as np
from metro import (evaluate, features, mask_timestamps, persistence,
                   synthetic_splits, verify_splits, fit_model)


class TestMetro(unittest.TestCase):
    def setUp(self):
        self.train, self.val, self.test = synthetic_splits()

    def test_temporal_order(self):
        verify_splits(self.train, self.val, self.test)
        with self.assertRaises(ValueError):
            verify_splits(self.test, self.val, self.train)

    def test_feature_shape_and_calendar(self):
        data = features(np.array([[1, 2, 3, 4]]), np.array(["2019-01-21T08:15"], dtype="datetime64[m]"))
        self.assertEqual(list(data.columns), ["lag_4", "lag_3", "lag_2", "lag_1", "slot", "weekday"])
        self.assertEqual(data["slot"].iloc[0], 33)
        self.assertEqual(data["weekday"].iloc[0], 0)

    def test_timestamp_masks_consistent_and_nonmutating(self):
        original_x, original_y = self.test.x.copy(), self.test.y.copy()
        masked, fraction = mask_timestamps(self.test.x, self.test.times, .4, 42)
        self.assertGreater(fraction, .3)
        self.assertLess(fraction, .5)
        flagged = np.isnan(masked)
        for timestamp in np.unique(self.test.times):
            values = flagged[self.test.times == timestamp]
            self.assertTrue(values.all() or (~values).all())
        np.testing.assert_array_equal(original_x, self.test.x)
        np.testing.assert_array_equal(original_y, self.test.y)

    def test_persistence_and_all_missing(self):
        _, medians, fallback = fit_model(self.train)
        counts = np.array([[100., 12., np.nan, np.nan], [np.nan]*4])
        targets = self.test.target[:2]
        predictions = persistence(counts, targets, medians, fallback)
        self.assertEqual(predictions[0], 12)
        self.assertTrue(np.isfinite(predictions).all())

    def test_evaluation_returns_finite_metrics(self):
        _, table, predictions = evaluate(self.train, self.test)
        self.assertEqual(len(table), 4)
        self.assertTrue(np.isfinite(table.to_numpy()).all())
        self.assertEqual(len(predictions[.4]), len(self.test.y))
        self.assertTrue((predictions[.4] >= 0).all())


if __name__ == "__main__":
    unittest.main()
