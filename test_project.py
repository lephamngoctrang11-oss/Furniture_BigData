from datetime import date
import unittest

import numpy as np
import pandas as pd

from forecasting import BASELINE, LAGS, feature_frame, predict
from planning import purchase_scenario


class ForecastTests(unittest.TestCase):
    def test_short_history_keeps_unknown_lags_distinct_from_zero(self):
        frame = pd.DataFrame({"week": [pd.Timestamp("2026-11-02")], **{
            key: [value] for key, value in zip(LAGS, [0, 2, 4, 6, np.nan, np.nan, np.nan, np.nan])
        }})
        result = feature_frame(frame, pd.Series([0.75])).iloc[0]
        self.assertEqual(result["lag_1"], 0)
        self.assertEqual(result["lag_8"], -1)
        self.assertEqual(result["mean_4"], 3)
        self.assertEqual(result["mean_8"], 3)

    def test_recursive_forecast_keeps_frequency_known_at_cutoff(self):
        class ConstantModel:
            def predict(self, frame):
                return np.full(len(frame), 25.0)

        history = pd.DataFrame({
            "material_id": "VT1", "unit": "Kg", "material_group": "Gỗ",
            "week": pd.date_range("2026-09-28", periods=4, freq="W-MON"), "quantity": [0.0, 2.0, 0.0, 6.0],
        })
        result = predict(history, {"RandomForest": ConstantModel(), "XGBoost": ConstantModel()},
                         pd.date_range("2026-10-26", periods=2, freq="W-MON"))
        self.assertTrue(result["active_ratio"].eq(0.5).all())
        self.assertEqual(result.loc[result["model"].eq(BASELINE), "prediction"].tolist(), [2.0, 2.5])


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.forecast = pd.DataFrame({
            "week": pd.to_datetime(["2026-11-23", "2026-11-30"]),
            "prediction": [21.0, 35.0],
        })

    def test_prorates_partial_week_and_deducts_inventory(self):
        result = purchase_scenario(self.forecast, date(2026, 11, 25), 7, 8, 4)
        self.assertEqual(result, {"covered_days": 7, "estimated_demand": 27.0, "net_shortfall": 15.0})

    def test_reports_insufficient_forecast_coverage(self):
        result = purchase_scenario(self.forecast, date(2026, 11, 25), 15, 0, 0)
        self.assertEqual(result["covered_days"], 11)
        self.assertIsNone(result["net_shortfall"])


if __name__ == "__main__":
    unittest.main()
