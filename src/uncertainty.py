"""Monte Carlo test: what happens when deliveries run late and demand differs from history?

Each run draws a delivery time for every order and a new demand path. Demand is the forecast
plus errors copied in four-week blocks from before the test period, for all products at once,
so products that tend to miss together still do. Delivery patterns are ASSUMPTIONS.

Usage: python uncertainty.py <project_dir>
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from inventory import Costs, Data, cost_based, results, signals, simulate

RUNS = 300
SCENARIOS = {  # chance that an order takes 1, 2, 3 or 4 weeks
    "Always 2 weeks": (0, 1, 0, 0),
    "Sometimes late": (0, 0.7, 0.2, 0.1),
    "Erratic": (0.4, 0.3, 0.2, 0.1),
}


def demand_paths(data, runs, rng):
    first, start, W = int(data.origins[0]), data.test_start, data.T - data.test_start
    F = data.preds[data.info["best_ml"]]
    level = lambda o: data.Y[o - 13:o].mean(axis=0) + 0.5
    past = [o for o in data.origins if o + 4 <= start]
    errors = np.stack([data.actual[o - first] - F[o - first] for o in past])  # units: dates, 4, products
    levels = np.stack([level(o) for o in past])
    paths = np.empty((runs, W, data.Y.shape[1]))
    for t in range(0, W, 4):
        pick = rng.integers(0, len(past), runs)
        for h in range(min(4, W - t)):
            o = start + t + h
            # Rescale to today's sales level, within limits: a product that had nearly
            # stopped selling would otherwise turn a small miss into an enormous one.
            paths[:, t + h] = F[o - first, 0] + errors[pick, h] * np.clip(level(o) / levels[pick], 0.5, 2)
    return np.maximum(0, np.round(paths))


def plan_signals(data, probs, start, end):
    """Signals for an uncertain delivery time: longer average wait, plus its own safety stock."""
    weeks = np.arange(1, 5)
    mean = float(np.dot(probs, weeks))
    var = float(np.dot(probs, (weeks - mean) ** 2))
    lo = int(np.floor(mean))
    w = mean - lo
    a = signals(data, data.info["best_ml"], start, end, lo)
    b = signals(data, data.info["best_ml"], start, end, lo + 1) if w else a
    need, sigma = (1 - w) * a[0] + w * b[0], (1 - w) * a[1] + w * b[1]
    return need, np.sqrt(sigma ** 2 + a[2] ** 2 * var), a[2]


def run(args):
    project, name, probs, seed = args
    data, costs, rng = Data(project), Costs(), np.random.default_rng(seed)
    start, end = data.test_start, data.T
    demand = demand_paths(data, RUNS, rng)
    lead = rng.choice([1, 2, 3, 4], size=demand.shape, p=probs)
    rows = []

    def add(plan_name, plan, k=None):
        r = results(simulate(demand, plan, lead), data.price, costs)
        fill = r["fill_rate"]
        rows.append({"deliveries": name, "plan": plan_name, "safety_factor": k, "fill_mean": fill.mean(),
                     "fill_bad_case": np.quantile(fill, 0.05), "avg_stock_cost": r["avg_stock_cost"].mean(),
                     "total_cost": r["total_cost"].mean(), "cost_bad_case": np.quantile(r["total_cost"], 0.95)})

    naive = signals(data, data.info["best_ml"], start, end)
    aware = plan_signals(data, probs, start, end)
    add("Assumes 2 weeks", cost_based(naive, data.price, costs))
    add("Expects delays", cost_based(aware, data.price, costs))
    for k in np.arange(-1, 3.01, 0.25):
        add("Fixed safety factor", cost_based(aware, data.price, costs, k), k)
    rows[0]["demand_vs_forecast"] = demand.sum() / RUNS / sum(data.preds[data.info["best_ml"]][t - data.origins[0], 0].sum() for t in range(start, end))
    return rows


def main(project):
    jobs = [(project, n, p, i) for i, (n, p) in enumerate(SCENARIOS.items())]
    with ProcessPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
        table = pd.DataFrame([r for rows in pool.map(run, jobs) for r in rows])
    out = Path(project) / "outputs"
    table.round(4).to_csv(out / "uncertainty.csv", index=False)
    print(table[table.safety_factor.isna()].drop(columns="safety_factor").round(3).to_string())

    rows = []
    for name, g in table[table.safety_factor.notna()].groupby("deliveries", sort=False):
        for goal in (0.95, 0.98):
            for basis in ("fill_mean", "fill_bad_case"):
                g = g.sort_values(basis)
                ok = g[basis].iloc[0] <= goal <= g[basis].iloc[-1]
                rows.append({"deliveries": name, "demand_met": goal, "basis": "on average" if basis == "fill_mean" else "in 95% of runs",
                             **{c: np.interp(goal, g[basis], g[c]) if ok else np.nan for c in ("safety_factor", "avg_stock_cost", "total_cost")}})
    need = pd.DataFrame(rows)
    need.round(3).to_csv(out / "stock_for_service.csv", index=False)
    print(need.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
