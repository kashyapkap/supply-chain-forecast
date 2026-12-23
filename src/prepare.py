"""Clean raw transactions and build a weekly demand table (product x week).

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

    units[chosen].to_parquet(project / "data/weekly_units.parquet")
    pd.DataFrame({"description": names.reindex(chosen).str.title(), "avg_price": price.round(2)}).to_csv(
        project / "data/products.csv", index_label="StockCode")
    log.update(
        weeks=len(units), first_week=str(units.index[0].date()), last_week=str(units.index[-1].date()),
        products_total=units.shape[1], products_established=int(established.sum()), products_modelled=len(chosen),
        revenue_share_of_modelled=float(past_r[chosen].iloc[-52:].sum().sum() / past_r.iloc[-52:].sum().sum()),
        modelled_products_with_no_sales_in_last_8_weeks=int((units[chosen].iloc[-8:].sum() == 0).sum()),
    )
    (project / "outputs/data_quality.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    total = units[chosen].sum(axis=1)
    print(total.astype(int).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
