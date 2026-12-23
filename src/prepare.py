"""Clean raw transactions, split out bulk orders, classify products and build weekly demand.

Usage: python prepare.py <raw.parquet> <project_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VALIDATION_WEEKS = 12
TEST_WEEKS = 24
N_PRODUCTS = 200
BULK_MIN_UNITS = 50
CANCEL_WINDOW_DAYS = 7  # cancelled this fast = the order never became real demand


def clean(raw):
    log = {"raw_rows": len(raw)}
    # The two yearly sheets both contain 1-9 December 2010: keep one copy.
    first, second = sorted(raw["source_sheet"].unique())
    cut = raw.loc[raw.source_sheet == first, "InvoiceDate"].max()
    overlap = (raw.source_sheet == second) & (raw.InvoiceDate <= cut)
    log["overlap_rows_removed"] = int(overlap.sum())
    df = raw[~overlap].copy()

    df["StockCode"] = df["StockCode"].str.upper()
    is_product = df["StockCode"].str.match(r"^\d{5}[A-Z]*$", na=False)
    log["non_product_rows_removed"] = int((~is_product).sum())  # postage, fees, tests
    df = df[is_product]

    cancelled = df["Invoice"].str.startswith("C")
    sales = df[~cancelled & (df.Quantity > 0) & (df.Price > 0)].copy()
    log["non_sale_rows_removed"] = int((~cancelled).sum() - len(sales))
    log["exact_repeat_lines_kept"] = int(
        sales.duplicated(["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]).sum())

    # Pair each cancellation with the latest identical earlier order (same customer,
    # product and quantity). Each sale can be cancelled once.
    sales["sale_id"] = np.arange(len(sales))
    c = df[cancelled & (df.Quantity < 0) & df.CustomerID.notna()].copy()
    c["Quantity"] = -c["Quantity"]
    keys = ["CustomerID", "StockCode", "Quantity"]
    pairs = pd.merge_asof(
        c.sort_values("InvoiceDate")[keys + ["InvoiceDate"]],
        sales[sales.CustomerID.notna()].sort_values("InvoiceDate")[keys + ["InvoiceDate", "sale_id"]]
        .assign(sale_date=lambda x: x.InvoiceDate),
        on="InvoiceDate", by=keys, tolerance=pd.Timedelta(days=CANCEL_WINDOW_DAYS))
    void = pairs["sale_id"].dropna().unique()
    log["quickly_cancelled_orders_removed"] = int(len(void))
    log["units_in_quickly_cancelled_orders"] = int(sales.loc[sales.sale_id.isin(void), "Quantity"].sum())
    sales = sales[~sales.sale_id.isin(void)].drop(columns="sale_id")
    log["clean_sales_rows"] = len(sales)
    return sales, log


def weekly_demand(sales):
    sales = sales.copy()
    sales["week"] = sales.InvoiceDate.dt.normalize() - pd.to_timedelta(sales.InvoiceDate.dt.weekday, unit="D")
    sales["revenue"] = sales.Quantity * sales.Price
    # Keep complete Monday-Sunday weeks only.
    lo, hi = sales.InvoiceDate.min().normalize(), sales.InvoiceDate.max().normalize()
    weeks = pd.date_range(sales.week.min(), sales.week.max(), freq="7D")
    weeks = weeks[(weeks >= lo) & (weeks + pd.Timedelta(days=6) <= hi)]
    units = sales.pivot_table(index="week", columns="StockCode", values="Quantity", aggfunc="sum").reindex(weeks).fillna(0)
    revenue = sales.pivot_table(index="week", columns="StockCode", values="revenue", aggfunc="sum").reindex(weeks).fillna(0)
    return units, revenue


def bulk_units(sales, units):
    """Weekly units in bulk orders: one order bigger than the product's average week.

    The average covers the 26 weeks BEFORE the order, so the rule could be applied live.
    """
    orders = sales.assign(week=sales.InvoiceDate.dt.normalize() - pd.to_timedelta(sales.InvoiceDate.dt.weekday, unit="D"))
    orders = orders.groupby(["week", "StockCode", "Invoice"], as_index=False).Quantity.sum()
    orders = orders[orders.week.isin(units.index)]
    typical = units.shift(1).rolling(26, min_periods=8).mean().stack().rename("typical_week")
    orders = orders.join(typical, on=["week", "StockCode"])
    is_bulk = (orders.Quantity > orders.typical_week) & (orders.Quantity >= BULK_MIN_UNITS)
    bulk = orders[is_bulk].pivot_table(index="week", columns="StockCode", values="Quantity", aggfunc="sum")
    return bulk.reindex(index=units.index, columns=units.columns).fillna(0), int(is_bulk.sum()), len(orders)


def classify(units, revenue):
    """ABC by share of revenue, XYZ by how much sales vary between four-week periods.

    units, revenue: the 52 weeks to classify on. Weekly data would label nearly
    everything Z, because small products often sell nothing in a given week.
    """
    active = units.columns[units.sum() > 0]
    value = revenue[active].sum().sort_values(ascending=False)
    # Share of revenue earned by the products ranked above this one.
    before = (value.cumsum() - value) / value.sum()
    periods = units[value.index].groupby(np.arange(len(units)) // 4).sum()
    cv = periods.std() / periods.mean()
    return pd.DataFrame({"revenue": value.round(2), "variation": cv.round(3),
                         "abc": np.where(before < 0.80, "A", np.where(before < 0.95, "B", "C")),
                         "xyz": np.where(cv <= 0.5, "X", np.where(cv <= 1.0, "Y", "Z"))})


def main(raw_path, project):
    project = Path(project)
    sales, log = clean(pd.read_parquet(raw_path))
    units, revenue = weekly_demand(sales)

    # Choose products using only what was known before the first forecast is made.
    known = len(units) - VALIDATION_WEEKS - TEST_WEEKS
    past_u, past_r = units.iloc[:known], revenue.iloc[:known]
    established = (past_u.iloc[:-52] > 0).any() & ((past_u.iloc[-26:] > 0).mean() >= 0.75)
    chosen = past_r.iloc[-52:].sum()[established].nlargest(N_PRODUCTS).index
    names = sales.dropna(subset=["Description"]).groupby("StockCode").Description.agg(lambda s: s.mode().iat[0])
    price = past_r[chosen].iloc[-52:].sum() / past_u[chosen].iloc[-52:].sum()

    bulk, n_bulk, n_orders = bulk_units(sales[sales.StockCode.isin(chosen)], units[chosen])
    units[chosen].to_parquet(project / "data/weekly_units.parquet")
    bulk.to_parquet(project / "data/weekly_bulk.parquet")
    classes = classify(units.iloc[-52:], revenue.iloc[-52:])
    classes.insert(0, "description", names.reindex(classes.index).str.title().str.split().str.join(" "))
    classes.to_csv(project / "outputs/abc_xyz_all_products.csv", index_label="StockCode")
    # For judging the test period: classes as they stood before it began.
    before_test = classify(units.iloc[-TEST_WEEKS - 52:-TEST_WEEKS], revenue.iloc[-TEST_WEEKS - 52:-TEST_WEEKS])
    before_test.reindex(chosen)[["abc", "xyz"]].to_csv(project / "data/classes_before_test.csv", index_label="StockCode")
    pd.DataFrame({"description": names.reindex(chosen).str.title(), "avg_price": price.round(2)}).to_csv(
        project / "data/products.csv", index_label="StockCode")
    log.update(
        weeks=len(units), first_week=str(units.index[0].date()), last_week=str(units.index[-1].date()),
        products_total=units.shape[1], products_established=int(established.sum()), products_modelled=len(chosen),
        revenue_share_of_modelled=float(past_r[chosen].iloc[-52:].sum().sum() / past_r.iloc[-52:].sum().sum()),
        bulk_orders=n_bulk, bulk_share_of_orders=n_bulk / n_orders,
        bulk_share_of_units=float(bulk.sum().sum() / units[chosen].sum().sum()),
        modelled_products_with_no_sales_in_last_8_weeks=int((units[chosen].iloc[-8:].sum() == 0).sum()),
    )
    (project / "outputs/data_quality.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(pd.crosstab(classes.abc, classes.xyz))
    print((100 * classes.pivot_table(index="abc", columns="xyz", values="revenue", aggfunc="sum") / classes.revenue.sum()).round(1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
