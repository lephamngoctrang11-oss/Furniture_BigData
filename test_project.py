from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from forecasting import BASELINE, LAGS, explicit_numeric_values, feature_frame, predict
from planning import purchase_scenario
from project_materials import (STOCK_REVIEW_REASONS, project_materials, project_purchase_plan, purchase_lines,
                               review_project_stock)


class ForecastTests(unittest.TestCase):
    def test_sparse_numeric_features_keep_observed_zero(self):
        features = explicit_numeric_values([[0, 2], [-1, 0]])
        self.assertEqual(features.nnz, 4)
        self.assertEqual(features.data.tolist(), [0, 2, -1, 0])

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


class ProjectMaterialsTests(unittest.TestCase):
    def test_purchase_supply_applies_to_order_once_when_filtering_psx(self):
        key = {"project_key": "ct", "order_id": "01", "material_id": "VT1", "unit": "Tấm"}
        demand = pd.DataFrame([
            key | {"psx_group_id": "E", "bom_quantity": 0, "estimated_quantity": 4, "priority": 1, "material_name": "Ván"},
            key | {"psx_group_id": "B", "bom_quantity": 6, "estimated_quantity": 0, "priority": 2, "material_name": "Ván"},
        ])
        purchase = pd.DataFrame([
            key | {"source_line_id": "1", "po_id": "PO01/26", "requested_quantity": 10, "to_buy_quantity": 8,
                   "received_reported": 3, "receipt_total_from_slots": 3, "pending_reported": 5,
                   "purchase_progress": "", "unit_conflicts_with_master": False, "stock_used_quantity": None},
            key | {"source_line_id": "2", "po_id": "", "requested_quantity": 1, "to_buy_quantity": 1,
                   "received_reported": 0, "receipt_total_from_slots": None, "pending_reported": 1,
                   "purchase_progress": "", "unit_conflicts_with_master": False, "stock_used_quantity": None},
        ])
        quality = pd.DataFrame([{"source_line_id": "1", "field": "stock_used_quantity", "reason": "invalid_quantity",
                                 "raw_value": "SDTK 2 tấm, mua 8 tấm"}])
        selected = demand.iloc[[0]]
        result = project_purchase_plan(demand, purchase_lines(purchase, quality), selected).iloc[0]

        self.assertEqual((result.tracked_demand, result.order_open_demand), (4, 10))
        self.assertEqual((result.ordered_quantity, result.incoming_quantity, result.stock_used_quantity), (8, 5, 2))
        self.assertEqual((result.receipt_gap, result.gap_after_incoming), (5, 0))

    def test_stock_review_keeps_unknown_balances_and_checks_other_warehouses(self):
        materials = pd.DataFrame({"material_id": ["VT1", "VT2", "VT3", "VT4", "VT5", "VT6"], "unit": "Kg",
                                  "tracked_demand": [8, 8, 8, 8, 0, 8], "priority": [2, 1, 1, 2, 1, 1]})
        inventory = pd.DataFrame([
            ("VT1", "Kg", "A", -1), ("VT2", "Kg", "A", 0), ("VT3", "Tấm", "A", 20),
            ("VT6", "Kg", "A", 3), ("VT3", "Kg", "B", 20), ("VT4", "Kg", "B", 0),
            ("VT4", "Tấm", "C", 20), ("VT6", "Kg", "B", 20),
        ], columns=["material_id", "unit", "warehouse_id", "stock_quantity"]).assign(stock_date=None)

        result = review_project_stock(materials, inventory, "A").set_index("material_id")

        self.assertEqual(result.index.tolist(), ["VT2", "VT3", "VT5", "VT6", "VT1", "VT4"])
        self.assertEqual(result.loc[["VT1", "VT2", "VT3", "VT4"], "stock_review"].tolist(), list(STOCK_REVIEW_REASONS))
        self.assertTrue(result.loc[["VT3", "VT4"], "stock_quantity"].isna().all())
        self.assertEqual(result.loc["VT5", "stock_review"], "Chưa có nhu cầu dương")
        self.assertEqual(result.loc["VT3", "other_warehouses"], "B")
        self.assertTrue(result.loc[["VT4", "VT6"], "other_warehouses"].isna().all())

    def test_bom_precedence_active_scopes_and_project_receipts(self):
        common = {"project_key": "ct", "project_name": "Công trình", "order_id": "01"}
        material = {"material_id": "VT1", "unit": "Kg", "version": "", "factory_made": "False",
                    "source_file": "source.xlsx", "eligible_for_review_totals": "True"}

        def detail(group, quantity):
            return common | material | {"psx_group_id": group, "total_quantity": quantity}

        statuses = {"B": "Chưa đồng bộ", "E": "Chưa có BOM", "D": "Đã đồng bộ", "X": "Chưa giao hàng"}
        files = {
            "psx_hang_muc.csv": [
                common | {"psx_group_id": group, "psx_member_id": f"{group}01", "status": "normal"}
                for group in statuses
            ],
            "tien_do_san_xuat.csv": [
                {"source_line_id": group, "delivery_status": status, "priority": 1}
                for group, status in statuses.items()
            ],
            "tien_do_lien_ket_psx.csv": [
                common | {"source_line_id": group, "psx_code": f"{group}01"}
                for group in statuses
            ],
            "bom_phat_hanh.csv": [
                detail("B", 10), detail("E", 100), detail("D", 100),
                detail("X", 90) | {"version": "1"}, detail("X", 80) | {"version": "2"},
            ],
            "chiet_tinh_thanh_vien.csv": [detail("B", 8), detail("E", 4)],
            "nhan_hang.csv": [common | material | {"received_quantity": 6, "received_date": "",
                                                   "unit_conflicts_with_master": "False"}],
        }
        with TemporaryDirectory() as directory:
            for name, rows in files.items():
                pd.DataFrame(rows).to_csv(Path(directory) / name, index=False)
            material_summary, audit = project_materials(Path(directory))
        row = material_summary.iloc[0]
        self.assertEqual((row["bom_quantity"], row["estimated_quantity"], row["received_quantity"]), (10, 4, 6))
        self.assertEqual(row["receipt_difference"], -8)
        self.assertEqual(row["receipts_without_date"], 1)
        self.assertEqual(audit.set_index("psx_group_id").loc["D", "result"], "Đã đóng")
        self.assertIn("phiên bản", audit.set_index("psx_group_id").loc["X", "result"])


if __name__ == "__main__":
    unittest.main()
