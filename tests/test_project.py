"""Checks on the parts most likely to go wrong. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import forecast  # noqa: E402
import inventory  # noqa: E402
import prepare  # noqa: E402


class Inventory(unittest.TestCase):
    def test_hand_worked_example(self):
        # 10 sold a week, top up to 30 weekly, two-week delivery: stock settles at 0, nothing is missed.
        level = np.full((8, 1), 30.0)
        sim = inventory.simulate(np.full((8, 1), 10.0), inventory.top_up(level))
        self.assertEqual(sim["stock"][0, :, 0].tolist(), [20, 10, 0, 0, 0, 0, 0, 0])
        self.assertEqual(sim["ordered"][0, :, 0].tolist(), [0] + [10] * 7)

    def test_late_delivery_causes_the_shortage(self):
        level, lead = np.full((8, 1), 30.0), np.full((1, 8, 1), 2)
        lead[0, 1] = 3  # the first real order arrives a week late
        sim = inventory.simulate(np.full((8, 1), 10.0), inventory.top_up(level), lead)
        self.assertEqual(sim["filled"][0, :, 0].tolist(), [10, 10, 10, 0, 10, 10, 10, 10])

    def test_units_balance(self):
        rng = np.random.default_rng(1)
        demand = rng.poisson(8, (3, 30, 12)).astype(float)
        reorder = rng.uniform(10, 40, (30, 12))
        sim = inventory.simulate(demand, (reorder, reorder + 25), rng.integers(1, 5, demand.shape))
        start = sim["stock"][:, 0] + sim["filled"][:, 0]
        arrived = sim["ordered"].sum(1) - sim["due"].sum(1)
        np.testing.assert_allclose(start + arrived, sim["filled"].sum(1) + sim["stock"][:, -1])
        self.assertTrue((sim["stock"] >= 0).all())

    def test_order_size_formula(self):
        # 1,000 a year, 5 per order, cost 10, 25% holding: sqrt(2 * 5 * 1000 / 2.5) = 63.2
        c = inventory.Costs(order=5, holding=0.25, margin=0.5)
        self.assertAlmostEqual(inventory.order_size(np.array([1000 / 52]), np.array([20.0]), c)[0], 63.2456, places=3)

    def test_costs_move_orders_the_right_way(self):
        sig, price = (np.full((1, 1), 30.0), np.full((1, 1), 10.0), np.full((1, 1), 10.0)), np.array([4.0])
        base = inventory.cost_based(sig, price, inventory.Costs())
        dear_orders = inventory.cost_based(sig, price, inventory.Costs(order=20))
        dear_stock = inventory.cost_based(sig, price, inventory.Costs(holding=0.5))
        self.assertGreater(dear_orders[1] - dear_orders[0], base[1] - base[0])
        self.assertLess(dear_stock[0], base[0])
        stopped = inventory.cost_based((sig[0], sig[1], np.zeros((1, 1))), price, inventory.Costs())
        self.assertEqual(float(stopped[1][0, 0]), 0)

    def test_safety_stock_ignores_errors_not_yet_known(self):
        data = inventory.Data(ROOT)
        t, m = data.test_start, data.info["best_ml"]
        before = inventory.signals(data, m, t, t + 1)
        data.actual = data.actual.copy()
        data.actual[data.origins + 3 > t] = 1e6
        data.Y = data.Y.copy()
        data.Y[t:] = 1e6
        for a, b in zip(before, inventory.signals(data, m, t, t + 1)):
            np.testing.assert_array_equal(a, b)


class Forecast(unittest.TestCase):
    def test_features_ignore_the_future(self):
        rng = np.random.default_rng(2)
        Y = rng.poisson(20, (90, 4)).astype(float)
        weeks, o = pd.date_range("2009-12-07", periods=90, freq="7D"), 70
        changed = Y.copy()
        changed[o:] = 9999
        np.testing.assert_array_equal(forecast.features(Y, o, weeks, np.ones(4))[0], forecast.features(changed, o, weeks, np.ones(4))[0])
        a, b = forecast.baselines(Y, o), forecast.baselines(changed, o)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_stopped_product_cannot_explode(self):
        # A dead product next to one that suddenly restarts with a huge order.
        rng = np.random.default_rng(3)
        Y = rng.poisson(20, (60, 30)).astype(float)
        Y[30:, 0] = 0
        Y[30:55, 1] = 0
        Y[55:, 1] = 5000
        weeks, o = pd.date_range("2009-12-07", periods=70, freq="7D"), 60
        cache = {s: forecast.features(Y, s, weeks, np.ones(30)) for s in range(forecast.MIN_HISTORY, o + 1)}
        for loss in ("poisson", "absolute_error"):
            f = forecast.ml_forecast(Y, o, cache, loss)
            self.assertTrue((f[:, 0] == 0).all())
            self.assertTrue((f <= Y[-52:].max(axis=0)).all() and np.isfinite(f).all())

    def test_score(self):
        s = forecast.score(np.full((1, 4, 1), 12.0), np.full((1, 4, 1), 10.0))
        self.assertAlmostEqual(s["three_week_error_pct"], 20)
        self.assertAlmostEqual(s["bias_pct"], 20)


class Cleaning(unittest.TestCase):
    def test_bulk_rule_looks_back_only(self):
        weeks = pd.date_range("2010-01-04", periods=20, freq="7D")
        sales = pd.DataFrame({"InvoiceDate": weeks, "StockCode": "11111", "Invoice": [str(i) for i in range(20)], "Quantity": 60})
        sales.loc[15, "Quantity"] = 500
        units = sales.set_index("InvoiceDate")[["Quantity"]].astype(float).set_axis(["11111"], axis=1)
        bulk, count, _ = prepare.bulk_units(sales, units)
        self.assertEqual(count, 1)
        self.assertEqual(bulk.iloc[15, 0], 500)

    def test_classes(self):
        units = pd.DataFrame({"steady": [10.0] * 52, "erratic": [0.0] * 51 + [520.0]})
        c = prepare.classify(units, units * pd.Series({"steady": 9.0, "erratic": 1.0}))
        self.assertEqual((c.abc + c.xyz).to_dict(), {"steady": "AX", "erratic": "BZ"})

    def test_quick_cancellations_and_overlap(self):
        def row(inv, code, qty, day, sheet="A"):
            return dict(Invoice=inv, StockCode=code, Description="x", Quantity=qty, InvoiceDate=pd.Timestamp(day),
                        Price=1.0, CustomerID=1.0, Country="UK", source_sheet=sheet)
        raw = pd.DataFrame([
            row("1", "11111", 500, "2010-01-04"), row("C2", "11111", -500, "2010-01-05"),  # void: removed
            row("3", "22222", 7, "2010-01-04"), row("C4", "22222", -7, "2010-03-04"),       # late return: sale stays
            row("5", "POST", 1, "2010-03-05"),                                               # postage: removed
            row("3", "22222", 7, "2010-01-04", "B"), row("6", "33333", 2, "2010-04-01", "B")])  # overlap: removed
        for c in ("Invoice", "StockCode"):
            raw[c] = raw[c].astype("string")
        sales, log = prepare.clean(raw)
        self.assertEqual(sorted(sales.Quantity), [2, 7])
        self.assertEqual(log["overlap_rows_removed"], 1)


if __name__ == "__main__":
    unittest.main()
