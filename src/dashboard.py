"""Build one self-contained HTML dashboard from the project's outputs.

Usage: python dashboard.py <project_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from inventory import WARMUP, at_fill_rate


def ints(a):
    return [None if np.isnan(v) else int(round(v)) for v in np.asarray(a, float)]


def main(project):
    project = Path(project)
    out = project / "outputs"
    units = pd.read_parquet(project / "data/weekly_units.parquet")
    names = pd.read_csv(project / "data/products.csv", index_col="StockCode").description.str.split().str.join(" ").reindex(units.columns)
    z, sim = np.load(project / "data/forecasts.npz"), np.load(project / "data/simulation.npz")
    fs = json.loads((out / "forecast_summary.json").read_text())
    inv = json.loads((out / "inventory_summary.json").read_text())
    dq = json.loads((out / "data_quality.json").read_text())
    test, val = (pd.read_csv(out / f"scores_{s}.csv", index_col="method").three_week_error_pct for s in ("test", "validation"))
    same = pd.read_csv(out / "inventory_same_service.csv").query("fill_rate == 0.95").set_index("policy")
    curves = pd.read_csv(out / "inventory_tradeoff.csv")
    orders = pd.read_csv(out / "order_list.csv", dtype={"StockCode": str})

    start, origins = int(z["test_start"]), list(z["origins"])
    n = len(units) - start
    week_labels = [d.strftime("%d %b").lstrip("0") for d in pd.date_range(units.index[start], periods=n + 4, freq="7D")]

    def path(method):
        p = z["preds"][list(z["names"]).index(method)][origins.index(start):]
        return np.vstack([p[:n, 0], p[n]])  # next-week forecasts, then the final 4-week forecast

    series = {"a": np.vstack([units.to_numpy(float)[start:], np.full((4, units.shape[1]), np.nan)]),
              "m": path(fs["best_ml"]), "s": path(fs["best_simple"]),
              "k": sim["stock"], "x": sim["demand"] - sim["filled"]}
    products = [{"c": c, "n": names[c], **{k: ints(v[:, j]) for k, v in series.items()}} for j, c in enumerate(units.columns)]

    ml, simple, naive = test[fs["best_ml"]], test[fs["best_simple"]], test["Same as last week"]
    policies = [("Fixed weeks of cover", "var(--s3)"), ("Simple forecast + safety stock", "var(--s2)"), ("ML forecast + safety stock", "var(--s1)")]
    levels = np.arange(0.88, 0.9801, 0.005)
    by = dict(tuple(curves.groupby("policy")))
    vs_fixed = same.loc[policies[2][0], "stock_value_vs_fixed_cover_pct"]
    vs_simple = 100 * (same.avg_stock_value[policies[2][0]] / same.avg_stock_value[policies[1][0]] - 1)
    data = {
        "intro": f"Forecasts weekly sales for {dq['products_modelled']} products of a UK online gift retailer, then turns them into an order list. "
                 f"Built from {dq['raw_rows']:,} real transaction lines (2009–2011) and tested on 24 weeks the model had not seen.",
        "tiles": [["Forecast error, hidden weeks", f"{ml:.1f}%", f"{naive:.1f}% if you just repeat last week"],
                  ["Better than a 13-week average by", f"{fs['test_gain_vs'][fs['best_simple']]['error_reduction_pct']:.0f}%",
                   "95% range: {:.0f}% to {:.0f}%".format(*fs["test_gain_vs"][fs["best_simple"]]["range_95"])],
                  ["Less stock for the same service", f"{-vs_fixed:.0f}%", "vs a fixed weeks-of-cover rule, 95% of demand met (simulated)"]],
        "methods": [["ML forecast", ml, "var(--s1)"], ["13-week average", simple, "var(--s2)"],
                    *[[m, test[m], "var(--axis)"] for m in ("4-week average", "Same as last week", "Same week last year")]],
        "tie": f"On the earlier validation weeks the 13-week average was marginally ahead ({val[fs['best_simple']]:.1f}% vs {val[fs['best_ml']]:.1f}%), "
               "so expect a modest gain, not a guaranteed one.",
        "trade": {"x": [f"{100 * v:.1f}%".replace(".0%", "%") for v in levels],
                  "s": [{"n": p, "c": c, "v": ints([at_fill_rate(by[p], v, "avg_stock_value") for v in levels])} for p, c in policies]},
        "weeks": week_labels, "n": n, "products": products,
        "all": {k: ints(v.sum(axis=1)) for k, v in series.items()},
        "orderNote": f"Orders for the week of {week_labels[n]} 2011. On-hand and on-order figures come from the simulation, because the data has no stock records.",
        "orders": [[r.StockCode, names[r.StockCode], r.status, *map(int, (r.suggested_order, r.forecast_next_4_weeks, r.order_up_to,
                    r.safety_stock, r.simulated_on_hand, r.simulated_on_order))] for r in orders.itertuples()],
        "limits": [f"Stock results are simulated. They assume weekly ordering, {inv['lead_weeks']}-week delivery and that recorded sales equal true demand. The first {WARMUP} weeks are left out.",
                   f"Most of the stock saving comes from sizing safety stock per product. The ML forecast adds about {-vs_simple:.0f}% on top of the same method with a 13-week average.",
                   "Safety settings were matched to 95% of demand met after the fact, so all three rules are compared at equal service.",
                   "Two years of data contain only one earlier Christmas, so the seasonal pattern is learned from very little."],
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = (Path(__file__).parent / "dashboard_template.html").read_text(encoding="utf-8").replace("__DATA__", text)
    (project / "dashboard.html").write_text(html, encoding="utf-8")
    print(f"dashboard.html {len(html) / 1024:.0f} KB", data["tiles"], vs_simple)


if __name__ == "__main__":
    main(sys.argv[1])
