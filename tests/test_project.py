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
        # 10 sold a week, order up to 30, two-week delivery: stock settles at 0, nothing is missed.
        demand, targets = np.full((8, 1), 10.0), np.full((8, 1), 30.0)
        r, _, arrivals, stock, filled = inventory.simulate(targets, demand, np.array([2.0]), lead=2)
        self.assertEqual(stock[:, 0].tolist(), [20, 10, 0, 0, 0, 0, 0, 0])
        self.assertEqual(arrivals[:, 0].tolist(), [0, 0, 0] + [10] * 7)
        self.assertEqual(r["fill_rate"], 1.0)

    def test_units_balance(self):
        rng = np.random.default_rng(1)
        demand, targets = rng.poisson(8, (30, 5)).astype(float), rng.uniform(10, 40, (30, 5))
        for lead in (1, 2, 3):
            _, end, arrivals, stock, filled = inventory.simulate(targets, demand, np.ones(5), lead)
            np.testing.assert_allclose(np.ceil(targets[0]) + arrivals[:30].sum(0), filled.sum(0) + end)
            self.assertTrue((stock >= 0).all() and (filled <= demand).all())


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
