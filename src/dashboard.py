"""Build one self-contained HTML dashboard. Its sliders rerun the planner in the browser.

Usage: python dashboard.py <project_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from inventory import LEAD_WEEKS, Data, signals

NEW, OLD = "Cost-based, ML forecast", "Weekly top-up, ML forecast (version 1)"


def nested(a, digits):
    return np.round(np.asarray(a, float), digits).tolist()


def main(project):
    project = Path(project)
    out, data = project / "outputs", Data(project)
    info, start, T = data.info, data.test_start, data.T
    first, n = int(data.origins[0]), T - start
    dq = json.loads((out / "data_quality.json").read_text())
    test, val = (pd.read_csv(out / f"scores_{s}.csv", index_col="method").three_week_error_pct for s in ("test", "validation"))
    costs, sens = pd.read_csv(out / "policy_costs.csv", index_col="policy"), pd.read_csv(out / "cost_sensitivity.csv")
    late = pd.read_csv(out / "uncertainty.csv")
    classes = pd.read_csv(out / "abc_xyz_all_products.csv", index_col="StockCode", dtype={"StockCode": str})
    code = (classes.abc + classes.xyz).reindex(data.units.columns)
    names = data.products.description.str.split().str.join(" ")
    weeks = [d.strftime("%d %b").lstrip("0") for d in pd.date_range(data.units.index[start], periods=n + 4, freq="7D")]

    rivals = costs.total_cost[~costs.index.str.startswith("Cost-based")]
    best = rivals.idxmin()
    saving, saving_old_orders = (100 * (1 - costs.total_cost[NEW] / rivals[best]), 100 * (1 - costs.orders_per_year[NEW] / costs.orders_per_year[OLD]))
    ml, simple = test[info["best_ml"]], test[info["best_simple"]]
    sigma = np.stack([signals(data, info["best_ml"], start, T + 1, lead)[1] for lead in (1, 2, 3)], axis=-1)  # weeks, products, lead
    usual = signals(data, info["best_ml"], start, T + 1)[2]
    f = data.preds[info["best_ml"]][start - first:]  # weeks, 4, products
    pair = late[late.safety_factor.isna()].set_index(["deliveries", "plan"])
    some = pair.loc["Sometimes late"]
    share = classes.groupby("abc").revenue.sum() / classes.revenue.sum()
    cz = classes[(classes.abc == "C") & (classes.xyz == "Z")]
    pct = lambda v: f"{100 * v:.1f}%"

    content = {
        "intro": f"Works out the cheapest orders to place for {dq['products_modelled']} products of a UK online gift retailer. "
                 f"Built from {dq['raw_rows']:,} real transaction lines (2009–2011) and tested on 24 weeks the model had not seen. Costs and deliveries are assumed.",
        "tiles": [["Lower yearly cost (simulated)", f"{saving:.0f}%",
                   f"vs the best simpler rule. {sens.saving_vs_best_other_pct.min():.0f}% to {sens.saving_vs_best_other_pct.max():.0f}% across 24 cost assumptions"],
                  ["Fewer orders to place", f"{saving_old_orders:.0f}%", "vs topping up every product each week"],
                  ["Forecast error, hidden weeks", f"{ml:.1f}%", f"{simple:.1f}% for the best simple method"]],
        "orderNote": f"Orders for the week of {weeks[n]} 2011. On-hand and on-order figures come from the simulation, because the data has no stock records.",
        "costs": [[i, r.ordering_cost, r.holding_cost, r.lost_margin, r.fill_rate] for i, r in costs.sort_values("total_cost", ascending=False).iterrows()],
        "methods": [["ML forecast", ml, "var(--s1)"], ["Exponential smoothing", simple, "var(--s2)"],
                    *[[m, test[m], "var(--axis)"] for m in ("4-week average", "13-week average", "Same as last week")]],
        "tie": f"Better forecasts matter less than better ordering: swapping the simple forecast for ML lowers total cost by only about {sens.saving_from_ml_pct.median():.0f}%.",
        "lateNote": f"300 simulated histories per row. When deliveries are sometimes late, planning for it cuts yearly cost by {100 * (1 - some.total_cost['Expects delays'] / some.total_cost['Assumes 2 weeks']):.0f}% "
                    "compared with assuming two weeks every time. In the bad case, only 1 run in 20 met less demand. Stock is the average, at cost.",
        "late": [[d, "Any" if d == "Always 2 weeks" else p, pct(r.fill_mean), pct(r.fill_bad_case), f"£{r.avg_stock_cost / 1000:.0f}K", f"£{r.total_cost / 1000:.0f}K"]
                 for (d, p), r in pair.iterrows() if not (d == "Always 2 weeks" and p == "Expects delays")],
        "abcNote": f"All {len(classes):,} products sold in the last year. A products earn the top 80% of revenue, B the next 15%, C the rest. Each cell shows the number of products and their share of revenue. "
                   f"The {len(cz):,} small, erratic CZ products are {100 * len(cz) / len(classes):.0f}% of the range but {100 * cz.revenue.sum() / classes.revenue.sum():.1f}% of revenue.",
        "abc": [[f"{a} ({100 * share[a]:.0f}% of revenue)", *[f"{len(g):,} ({100 * g.revenue.sum() / classes.revenue.sum():.1f}%)"
                 for x in "XYZ" for g in [classes[(classes.abc == a) & (classes.xyz == x)]]]] for a in "ABC"],
        "weeks": weeks, "n": n,
        "products": [{"c": c, "n": names[c], "k": code[c]} for c in data.units.columns],
        "sim": {"price": data.price.tolist(), "d": data.Y[start:].astype(int).T.tolist(), "f": nested(f.transpose(2, 0, 1), 2),
                "sig": nested(sigma.transpose(1, 0, 2), 2), "usual": nested(usual.T, 3),
                "es": nested(data.preds[info["best_simple"]][start - first:, 0].T, 1)},
        "limits": [f"Costs, stock and deliveries are assumed. The starting settings are £5 per order line, 25% a year to hold stock, 50% margin and {LEAD_WEEKS}-week delivery.",
                   f"The cheapest plan holds more stock, about £{costs.avg_stock_cost[NEW] / 1000:.0f}K at cost against £{costs.avg_stock_cost[OLD] / 1000:.0f}K for version 1. It pays off through fewer orders and fewer missed sales. If cash is tight, set a service level instead.",
                   f"Bulk orders (bigger than a product's average week, and at least 50 units) are left out and should be planned separately. They are {100 * dq['bulk_share_of_orders']:.1f}% of orders but {100 * dq['bulk_share_of_units']:.0f}% of units.",
                   "Recorded sales are treated as true demand, and the risk of stock going out of fashion is only covered by the holding cost.",
                   "The test weeks were also used to judge version 1, so they are no longer completely fresh."],
    }
    text = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = (Path(__file__).parent / "dashboard_template.html").read_text(encoding="utf-8").replace("__DATA__", text)
    (project / "dashboard.html").write_text(html, encoding="utf-8")
    print(f"dashboard.html {len(html) / 1024:.0f} KB", content["tiles"], content["tie"], content["lateNote"], content["abcNote"], sep="\n")


if __name__ == "__main__":
    main(sys.argv[1])
