"""Turn forecasts into weekly orders and simulate stock over the hidden test weeks.

The data has no stock levels, supplier lead times or costs. ASSUMPTIONS:
  - orders are placed once a week and arrive 2 weeks later
  - recorded sales equal true demand; unmet demand is lost
  - stock is valued at average selling price

Usage: python inventory.py <project_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LEAD_WEEKS = 2
WARMUP = 3  # opening weeks left out of the results
TARGET_FILL = 0.95


def simulate(targets, demand, price, lead=LEAD_WEEKS):
    """targets, demand: (weeks, products). Order up to the target level each week."""
    weeks = len(demand)
    on_hand = np.ceil(targets[0]).copy()
    arrivals = np.zeros((weeks + lead, demand.shape[1]))
    filled, stock = np.zeros_like(demand), np.zeros_like(demand)
    for t in range(weeks):
        on_hand += arrivals[t]
        position = on_hand + arrivals[t + 1:].sum(axis=0)
        arrivals[t + lead] += np.maximum(0, np.ceil(targets[t]) - position)
        filled[t] = np.minimum(on_hand, demand[t])
        on_hand = on_hand - filled[t]
        stock[t] = on_hand
    f, d, s = filled[WARMUP:], demand[WARMUP:], stock[WARMUP:]
    result = {"fill_rate": f.sum() / d.sum(), "stockout_rate": (f < d).sum() / (d > 0).sum(),
              "avg_stock_units": s.sum(axis=1).mean(), "avg_stock_value": (s * price).sum(axis=1).mean()}
    return result, on_hand, arrivals, stock, filled


def at_fill_rate(curve, level, column):
    """Read a policy's trade-off curve at a fill rate; blank if the policy never reaches it."""
    g = curve.sort_values("fill_rate")
    if not g.fill_rate.iloc[0] <= level <= g.fill_rate.iloc[-1]:
        return np.nan
    return float(np.interp(level, g.fill_rate, g[column]))


def main(project):
    project = Path(project)
    units = pd.read_parquet(project / "data/weekly_units.parquet")
    products = pd.read_csv(project / "data/products.csv", index_col="StockCode").reindex(units.columns)
    price, Y, T = products.avg_price.to_numpy(), units.to_numpy(float), len(units)
    z = np.load(project / "data/forecasts.npz")
    info = json.loads((project / "outputs/forecast_summary.json").read_text())
    origins, start, names = z["origins"], int(z["test_start"]), list(z["names"])
    demand = Y[start:]

    def plan(name, lead=LEAD_WEEKS):
        """Expected demand over the cover period, and its typical past error, per week."""
        cover = lead + 1  # an order must last until the next one arrives
        cum = z["preds"][names.index(name)][:, :cover].sum(axis=1)
        real = z["actual"][:, :cover].sum(axis=1)
        need, sigma = [], []
        for t in range(start, T + 1):
            seen = origins + cover <= t  # only errors already observable at week t
            sigma.append(np.sqrt(((cum[seen] - real[seen]) ** 2).mean(axis=0)))
            need.append(cum[list(origins).index(t)])
        return np.array(need), np.array(sigma)

    avg13 = np.array([Y[t - 13:t].mean(axis=0) for t in range(start, T + 1)])

    def tradeoff(lead):
        """Fill rate and stock for each policy over a range of settings."""
        ml_need, ml_sigma = plan(info["best_ml"], lead)
        sm_need, sm_sigma = plan(info["best_simple"], lead)
        grids = {
            "Fixed weeks of cover": [(k, avg13 * k) for k in np.arange(2, 16.01, 0.25)],
            "Simple forecast + safety stock": [(k, np.maximum(0, sm_need + k * sm_sigma)) for k in np.arange(-0.5, 5.01, 0.1)],
            "ML forecast + safety stock": [(k, np.maximum(0, ml_need + k * ml_sigma)) for k in np.arange(-0.5, 5.01, 0.1)],
        }
        return pd.DataFrame([{"policy": p, "setting": round(float(k), 2), **simulate(tg[:-1], demand, price, lead)[0]}
                             for p, g in grids.items() for k, tg in g])

    ml_need, ml_sigma = plan(info["best_ml"])
    sm_need, sm_sigma = plan(info["best_simple"])
    curves = tradeoff(LEAD_WEEKS)
    curves.to_csv(project / "outputs/inventory_tradeoff.csv", index=False)

    # Compare policies fairly: how much stock does each need for the same fill rate?
    rows = []
    for level in (0.90, 0.95, 0.97):
        for p, g in curves.groupby("policy", sort=False):
            rows.append({"fill_rate": level, "policy": p, **{c: at_fill_rate(g, level, c)
                         for c in ("setting", "stockout_rate", "avg_stock_units", "avg_stock_value")}})
    same = pd.DataFrame(rows)
    same["stock_value_vs_fixed_cover_pct"] = same.groupby("fill_rate").avg_stock_value.transform(lambda s: 100 * (s / s.iloc[0] - 1))
    same.round(4).to_csv(project / "outputs/inventory_same_service.csv", index=False)
    print(same.round(3).to_string())
    # Does the conclusion survive a different delivery time?
    sens = []
    for lead in (1, 2, 3):
        at = {p: at_fill_rate(g, TARGET_FILL, "avg_stock_value") for p, g in tradeoff(lead).groupby("policy")}
        ml, simple, fixed = (at[p] for p in ("ML forecast + safety stock", "Simple forecast + safety stock", "Fixed weeks of cover"))
        sens.append({"lead_weeks": lead, "fixed_cover": fixed, "simple": simple, "ml": ml,
                     "ml_vs_fixed_pct": 100 * (ml / fixed - 1), "ml_vs_simple_pct": 100 * (ml / simple - 1)})
    sens = pd.DataFrame(sens).round(1)
    sens.to_csv(project / "outputs/lead_time_sensitivity.csv", index=False)
    print("\nStock value needed for 95% fill rate, by delivery time\n" + sens.to_string())
    print("\nTextbook 95% setting (z = 1.65):")
    for label, need, sigma in (("simple", sm_need, sm_sigma), ("ML", ml_need, ml_sigma)):
        print(label, {k: round(float(v), 3) for k, v in simulate((need + 1.65 * sigma)[:-1], demand, price)[0].items()})

    # Order list for the week after the data ends, continuing the simulated ML stock position.
    k = float(same[(same.fill_rate == TARGET_FILL) & same.policy.str.startswith("ML")].setting.iloc[0])
    targets = np.maximum(0, ml_need + k * ml_sigma)
    result, on_hand, arrivals, stock, filled = simulate(targets[:-1], demand, price)
    incoming = arrivals[len(demand):]
    on_order = incoming.sum(axis=0)
    ml4 = z["preds"][names.index(info["best_ml"])][-1]
    orders = pd.DataFrame({
        "product": products.description, "forecast_next_4_weeks": ml4.sum(axis=0).round(),
        "safety_stock": np.ceil(k * ml_sigma[-1]), "order_up_to": np.ceil(targets[-1]),
        "simulated_on_hand": on_hand, "simulated_on_order": on_order,
        "suggested_order": np.maximum(0, np.ceil(targets[-1]) - on_hand - on_order),
        "weeks_of_stock_on_hand": (on_hand / np.maximum(ml4.mean(axis=0), 0.1)).round(1)}, index=units.columns)
    # Anything ordered today arrives in two weeks. Until then, will stock plus deliveries cover sales?
    short = np.zeros(len(orders), bool)
    for w in range(1, LEAD_WEEKS + 1):
        short |= on_hand + incoming[:w].sum(axis=0) < ml4[:w].sum(axis=0)
    orders["status"] = np.select([on_hand == 0, short, orders.suggested_order > 0], ["Out of stock", "At risk", "Order"], "OK")
    orders.sort_values("suggested_order", ascending=False).to_csv(project / "outputs/order_list.csv", index_label="StockCode")
    np.savez_compressed(project / "data/simulation.npz", stock=stock, filled=filled, demand=demand, targets=targets)
    (project / "outputs/inventory_summary.json").write_text(json.dumps(
        {"safety_factor": k, "lead_weeks": LEAD_WEEKS, "simulated_weeks": len(demand) - WARMUP,
         **{a: float(b) for a, b in result.items()}}, indent=2))
    print("\n", orders.status.value_counts().to_dict(), "\n", orders.nlargest(5, "suggested_order").to_string())


if __name__ == "__main__":
    main(sys.argv[1])
