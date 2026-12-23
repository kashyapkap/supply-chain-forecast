"""Turn forecasts into orders by weighing ordering, holding and lost-sale costs.

The data has no stock levels, lead times or costs, so these are ASSUMPTIONS:
  - orders are reviewed weekly and arrive 2 weeks later (uncertainty.py relaxes this)
  - products cost half their selling price; a lost sale costs the other half (the margin)
  - placing one order line costs GBP 5; holding stock costs 25% of its cost per year
  - recorded sales equal true demand, and unmet demand is lost
Bulk orders are planned separately and are not part of this demand.

Usage: python inventory.py <project_dir>
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

LEAD_WEEKS = 2
TUNE_START = 53  # simple rules are tuned from here up to the test weeks
WARMUP = 3       # opening weeks left out of the results
TARGET_FILL = 0.95


@dataclass
class Costs:
    order: float = 5.0     # per order line
    holding: float = 0.25  # per year, share of unit cost
    margin: float = 0.5    # share of selling price


class Data:
    """Everything the planner needs, loaded once."""

    def __init__(self, project):
        project = Path(project)
        self.units = pd.read_parquet(project / "data/weekly_units.parquet") - pd.read_parquet(project / "data/weekly_bulk.parquet")
        self.products = pd.read_csv(project / "data/products.csv", index_col="StockCode").reindex(self.units.columns)
        self.price = self.products.avg_price.to_numpy()
        self.Y, self.T = self.units.to_numpy(float), len(self.units)
        z = np.load(project / "data/forecasts.npz")
        self.origins, self.test_start, self.actual = z["origins"], int(z["test_start"]), z["actual"]
        self.preds = dict(zip(z["names"].tolist(), z["preds"]))
        self.info = json.loads((project / "outputs/forecast_summary.json").read_text())


def signals(data, method, start, end, lead=LEAD_WEEKS):
    """What is known at the start of each week: expected need, its typical error, usual sales."""
    first = int(data.origins[0])
    cover = lead + 1  # weekly review: stock must last until the NEXT order arrives
    cum, real = data.preds[method][:, :cover].sum(axis=1), data.actual[:, :cover].sum(axis=1)
    weeks = range(start, end)
    need = np.array([cum[t - first] for t in weeks])
    sigma = np.array([np.sqrt(((cum[:t - first - cover + 1] - real[:t - first - cover + 1]) ** 2).mean(axis=0)) for t in weeks])
    usual = np.array([data.Y[t - 13:t].mean(axis=0) for t in weeks])
    return need, sigma, usual


def order_size(usual, price, costs):
    """Economic order quantity, but never less than one week of sales."""
    holding = costs.holding * (1 - costs.margin) * price
    return np.maximum(np.sqrt(2 * costs.order * usual * 52 / holding), usual)


def cost_based(sig, price, costs, k=None):
    """Order when stock falls to `reorder`, back up to `reorder` + the economic order size.

    Safety factor: accept a stockout risk where one more unit of safety stock costs as
    much to hold as the lost sales it prevents. Pass k to use a fixed factor instead.
    """
    need, sigma, usual = sig
    q = order_size(usual, price, costs)
    if k is None:
        hold = costs.holding * (1 - costs.margin) * price * q
        lost = costs.margin * price * usual * 52
        k = np.clip(norm.isf(hold / np.maximum(hold + lost, 1e-9)), 0, 4)
    live = usual > 0  # stop ordering products that have stopped selling
    reorder = np.where(live, np.maximum(0, need + k * sigma), 0)
    return reorder, np.where(live, reorder + q, 0)


def top_up(level):
    """Order every week, back up to `level`."""
    return level, level


def simulate(demand, plan, lead=LEAD_WEEKS):
    """Run a plan week by week.

    demand: (weeks, products) or (runs, weeks, products). plan: (reorder, up_to), each
    (weeks, products). lead: weeks, or whole numbers with the shape of demand.
    """
    demand = np.asarray(demand, float)
    runs = demand if demand.ndim == 3 else demand[None]
    R, W, P = runs.shape
    lead = np.broadcast_to(np.asarray(lead, int), (R, W, P))
    reorder, up_to = np.ceil(plan[0]), np.ceil(plan[1])
    # Start products at different points of their order cycle, so orders do not all land together.
    stagger = (np.arange(P) % 10 + 0.5) / 10
    on_hand = np.repeat(np.ceil(reorder[0] + stagger * (up_to[0] - reorder[0]))[None], R, axis=0)
    due = np.zeros((R, W + int(lead.max()) + 1, P))
    filled, stock, ordered = np.zeros((R, W, P)), np.zeros((R, W, P)), np.zeros((R, W, P))
    r, p = np.meshgrid(np.arange(R), np.arange(P), indexing="ij")
    outstanding = np.zeros((R, P))
    for t in range(W):
        on_hand += due[:, t]
        outstanding -= due[:, t]
        position = on_hand + outstanding
        q = np.where(position <= reorder[t], np.maximum(0, up_to[t] - position), 0)
        due[r, t + lead[:, t], p] += q
        outstanding += q
        # An order that arrives at once (lead 0) is not modelled: lead must be at least 1.
        filled[:, t] = np.minimum(on_hand, runs[:, t])
        on_hand = on_hand - filled[:, t]
        stock[:, t], ordered[:, t] = on_hand, q
    return {"filled": filled, "stock": stock, "ordered": ordered, "demand": runs, "due": due[:, W:]}


def results(sim, price, costs):
    """Yearly costs and service, one value per run."""
    f, d, s, q = (sim[k][:, WARMUP:] for k in ("filled", "demand", "stock", "ordered"))
    per_year = 52 / d.shape[1]
    out = {
        "fill_rate": f.sum((1, 2)) / d.sum((1, 2)),
        "stockout_rate": (f < d).sum((1, 2)) / (d > 0).sum((1, 2)),
        "orders_per_year": (q > 0).sum((1, 2)) * per_year,
        "avg_stock_cost": (s * price).sum(2).mean(1) * (1 - costs.margin),
        "stock_turns": (f * price).sum((1, 2)) * per_year / np.maximum((s * price).sum(2).mean(1), 1e-9),
        "lost_margin": ((d - f) * price).sum((1, 2)) * costs.margin * per_year,
    }
    out["ordering_cost"] = out["orders_per_year"] * costs.order
    out["holding_cost"] = out["avg_stock_cost"] * costs.holding
    out["total_cost"] = out["ordering_cost"] + out["holding_cost"] + out["lost_margin"]
    return out


def tune(make_plan, grid, demand, price, costs, goal):
    """Best setting on the weeks before the test: the cheapest, or the lowest that meets the service target."""
    r = [results(simulate(demand, make_plan(x)), price, costs) for x in grid]
    if goal == "cost":
        return float(grid[int(np.argmin([v["total_cost"][0] for v in r]))])
    return float(next((x for x, v in zip(grid, r) if v["fill_rate"][0] >= TARGET_FILL), grid[-1]))


def policies(data, costs, goal="cost"):
    """Plans for the test weeks. Rules with a setting get it from earlier weeks only.

    With goal="cost" every rule may pick its own cheapest service level. Holding rivals to a
    fixed service level would flatter the cost-based planner, which chooses its own.
    """
    ml, simple = data.info["best_ml"], data.info["best_simple"]
    span = {"tune": (TUNE_START, data.test_start), "test": (data.test_start, data.T)}
    sig = {(m, w): signals(data, m, *span[w]) for m in (ml, simple) for w in span}
    make = {
        "Weekly top-up, fixed weeks of cover": lambda x, w: top_up(x * sig[ml, w][2]),
        "Monthly-size orders, fixed weeks of cover": lambda x, w: (x * sig[ml, w][2], (x + 4) * sig[ml, w][2]),
        "Weekly top-up, ML forecast (version 1)": lambda x, w: top_up(np.maximum(0, sig[ml, w][0] + x * sig[ml, w][1])),
    }
    past = data.Y[slice(*span["tune"])]
    tuned = {n: tune(lambda x: f(x, "tune"), np.arange(0, 20.01, 0.5) if "cover" in n else np.arange(0, 5.01, 0.2),
                     past, data.price, costs, goal) for n, f in make.items()}
    plans = {n: f(tuned[n], "test") for n, f in make.items()}
    plans["Cost-based, simple forecast"] = cost_based(sig[simple, "test"], data.price, costs)
    plans["Cost-based, ML forecast"] = cost_based(sig[ml, "test"], data.price, costs)
    return plans, tuned


def compare(args):
    """Yearly results of every policy on the test weeks, for one set of costs."""
    project, costs, goal = args
    data = Data(project)
    plans, tuned = policies(data, costs, goal)
    demand = data.Y[data.test_start:]
    table = pd.DataFrame({n: {k: v[0] for k, v in results(simulate(demand, p), data.price, costs).items()} for n, p in plans.items()}).T
    table.insert(0, "tuned_setting", pd.Series(tuned))
    return table


CLASS_POLICY = {  # how a planner would treat each class; the maths above is the same for all
    "AX": "Automate reorders, review weekly", "AY": "Review weekly, watch safety stock", "AZ": "Planner checks each order",
    "BX": "Automate reorders", "BY": "Automate, review monthly", "BZ": "Review monthly, order cautiously",
    "CX": "Automate, larger and fewer orders", "CY": "Larger and fewer orders", "CZ": "Order on request or drop",
}


def by_class(data, sim, costs, classes):
    """Test results per ABC-XYZ class, using classes from before the test period."""
    code = (classes.abc + classes.xyz).to_numpy()
    f, d, st = (sim[k][0, WARMUP:] for k in ("filled", "demand", "stock"))
    rows = [{"class": c, "products": int(m.sum()), "sales_share": (d[:, m] * data.price[m]).sum() / (d * data.price).sum(),
             "stock_share": (st[:, m] * data.price[m]).sum() / (st * data.price).sum(), "fill_rate": f[:, m].sum() / d[:, m].sum(),
             "lost_margin": ((d - f)[:, m] * data.price[m]).sum() * costs.margin * 52 / len(d)}
            for c in sorted(set(code)) for m in [code == c]]
    return pd.DataFrame(rows)


def order_list(data, costs, classes_now):
    """What to order in the first week after the data ends, continuing the simulated stock."""
    plan = cost_based(signals(data, data.info["best_ml"], data.test_start, data.T + 1), data.price, costs)
    sim = simulate(data.Y[data.test_start:], (plan[0][:-1], plan[1][:-1]))
    on_hand, due = sim["stock"][0, -1], sim["due"][0]
    on_order, reorder, up_to = due.sum(axis=0), np.ceil(plan[0][-1]), np.ceil(plan[1][-1])
    position = on_hand + on_order
    quantity = np.where(position <= reorder, np.maximum(0, up_to - position), 0)
    ahead = data.preds[data.info["best_ml"]][-1]
    # Anything ordered today arrives in two weeks. Until then, will stock plus deliveries cover sales?
    short = np.any([on_hand + due[:w].sum(axis=0) < ahead[:w].sum(axis=0) for w in range(1, LEAD_WEEKS + 1)], axis=0)
    cls = (classes_now.abc + classes_now.xyz).reindex(data.units.columns)
    table = pd.DataFrame({"product": data.products.description, "class": cls, "policy": cls.map(CLASS_POLICY),
                          "forecast_next_4_weeks": ahead.sum(axis=0).round(), "reorder_point": reorder, "order_up_to": up_to,
                          "simulated_on_hand": on_hand, "simulated_on_order": on_order, "suggested_order": quantity}, index=data.units.columns)
    table["status"] = np.select([(on_hand == 0) & (ahead[0] >= 0.5), short, quantity > 0], ["Out of stock", "At risk", "Order"], "OK")
    return table.sort_values("suggested_order", ascending=False)


def main(project):
    out = Path(project) / "outputs"
    grid = [Costs(o, h, m) for o in (2, 5, 10, 20) for h in (0.15, 0.25, 0.35) for m in (0.3, 0.5)]
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        table, at95, *others = pool.map(compare, [(project, Costs(), "cost"), (project, Costs(), "service")] + [(project, c, "cost") for c in grid])
    table.round(4).to_csv(out / "policy_costs.csv", index_label="policy")
    at95.round(4).to_csv(out / "policy_costs_rivals_at_95.csv", index_label="policy")
    print(table.round(3).T.to_string())

    data, costs = Data(project), Costs()
    plan = policies(data, costs)[0]["Cost-based, ML forecast"]
    classes = pd.read_csv(Path(project) / "data/classes_before_test.csv", index_col="StockCode").reindex(data.units.columns)
    per_class = by_class(data, simulate(data.Y[data.test_start:], plan), costs, classes)
    per_class.round(4).to_csv(out / "class_results.csv", index=False)
    orders = order_list(data, costs, pd.read_csv(out / "abc_xyz_all_products.csv", index_col="StockCode", dtype={"StockCode": str}))
    orders.to_csv(out / "order_list.csv", index_label="StockCode")
    print(per_class.round(3).to_string(), orders.status.value_counts().to_dict(), orders.head(6).to_string(), sep="\n")

    new, old = "Cost-based, ML forecast", "Weekly top-up, ML forecast (version 1)"
    rows = []
    for c, t in zip(grid, others):
        total = t.total_cost
        best = total[~total.index.str.startswith("Cost-based")].idxmin()
        saving = lambda ref: 100 * (1 - total[new] / total[ref])
        rows.append({"order_cost": c.order, "holding_rate": c.holding, "margin": c.margin, "cost_based": total[new],
                     "best_other_rule": best, "best_other_cost": total[best], "saving_vs_best_other_pct": saving(best),
                     "saving_vs_version_1_pct": saving(old), "saving_from_ml_pct": saving("Cost-based, simple forecast"),
                     "fill_rate": t.fill_rate[new]})
    sens = pd.DataFrame(rows)
    sens.round(3).to_csv(out / "cost_sensitivity.csv", index=False)
    print(sens.round(2).to_string())
    print(sens.filter(like="saving").describe().loc[["min", "50%", "max"]].round(1))


if __name__ == "__main__":
    main(sys.argv[1])
