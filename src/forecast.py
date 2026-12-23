"""Rolling weekly forecasts for the next 4 weeks: simple baselines vs one global ML model.

Every forecast made at week `o` uses data from weeks before `o` only.
Bulk orders are taken out first: they are planned separately (see prepare.bulk_units).
The best simple method and best ML model are the ones with the lowest validation error.

Usage: python forecast.py <project_dir>
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))
os.environ.setdefault("OMP_NUM_THREADS", "2")  # each worker process uses two threads

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON = 4
LEAD_PLUS_REVIEW = 3  # weeks covered by each order; used for the headline error
TEST_WEEKS = 24
VALIDATION_START = 53  # first week with a full year of history
MIN_HISTORY = 13
FIRST_ORIGIN = 36  # forecasts before validation only calibrate safety stock


def baselines(Y, o):
    """Dict of method -> array (HORIZON, products), from history Y[:o]."""
    hist, total = Y[:o], Y[:o].sum(axis=1)
    flat = lambda level: np.repeat(level[None, :], HORIZON, axis=0)
    out = {
        "Same as last week": flat(hist[-1]),
        "4-week average": flat(hist[-4:].mean(axis=0)),
        "13-week average": flat(hist[-13:].mean(axis=0)),
        "Same week last year": Y[o - 52:o - 52 + HORIZON].copy() if o >= 52 else np.full((HORIZON, Y.shape[1]), np.nan),
    }
    for alpha in (0.1, 0.2, 0.3):
        level = hist[:4].mean(axis=0)
        for row in hist[4:]:
            level = alpha * row + (1 - alpha) * level
        out[f"Exponential smoothing ({alpha})"] = flat(level)
    # 13-week average scaled by how total sales moved at this point last year.
    out["13-week average + season"] = np.full((HORIZON, Y.shape[1]), np.nan)  # needs 65 weeks
    if o >= 52 + 13:
        past = total[o - 52 - 13:o - 52].mean()
        season = np.array([total[o - 52 + h - 1:o - 52 + h + 2].mean() / past for h in range(HORIZON)])
        out["13-week average + season"] = out["13-week average"] * season[:, None]
    return out


def features(Y, o, weeks, price):
    """Feature rows for all products and horizons for a forecast made at week index o."""
    hist = Y[:o]
    n = Y.shape[1]
    level = hist[-13:].mean(axis=0) * 0.7 + hist[-26:].mean(axis=0) * 0.3 + 0.5
    total = hist.sum(axis=1)
    base = [hist[-k] / level for k in range(1, 7)]
    base += [hist[-w:].mean(axis=0) / level for w in (2, 4, 8, 13, 26)]
    base += [hist[-13:].std(axis=0) / level, np.median(hist[-13:], axis=0) / level,
             (hist[-13:] == 0).mean(axis=0), np.log(level), np.log(price),
             np.full(n, total[-4:].mean() / total[-13:].mean())]
    rows = []
    for h in range(HORIZON):
        target = weeks[0] + pd.Timedelta(weeks=o + h)
        christmas = pd.Timestamp(target.year, 12, 25)
        ly = o + h - 52
        if ly >= 1:
            own = Y[ly - 1:ly + 2].mean(axis=0) / level
            pooled = np.full(n, total[ly - 1:ly + 2].mean() / total[-13:].mean())
        else:
            own = pooled = np.full(n, np.nan)
        rows.append(np.column_stack(base + [
            np.full(n, h), np.full(n, target.dayofyear), np.full(n, (christmas - target).days),
            np.full(n, float(target <= christmas < target + pd.Timedelta(days=14))), own, pooled]))
    return np.stack(rows), level


def dormant(Y, o):
    """Products with no sales in the 13 weeks before week o."""
    return Y[o - 13:o].sum(axis=0) == 0


def ml_forecast(Y, o, cache, loss):
    """Without the two guards marked below, a product that had stopped selling was once
    forecast at 8 million units a week: its near-zero sales level breaks the scaling."""
    X, y, w = [], [], []
    for s in range(MIN_HISTORY, o):
        F, level = cache[s]
        live = ~dormant(Y, s)  # guard 1: dormant products are not used for training
        for h in range(min(HORIZON, o - s)):  # targets strictly before week o
            X.append(F[h][live]); y.append((Y[s + h] / level)[live]); w.append(level[live])
    model = HistGradientBoostingRegressor(loss=loss, learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                          min_samples_leaf=100, l2_regularization=5.0, random_state=0)
    model.fit(np.concatenate(X), np.concatenate(y), sample_weight=np.concatenate(w))
    F, level = cache[o]
    # guard 2: forecast 0 for dormant products, and never above the best week of the past year.
    ceiling = np.where(dormant(Y, o), 0, Y[max(0, o - 52):o].max(axis=0))
    return np.stack([np.clip(model.predict(F[h]) * level, 0, ceiling) for h in range(HORIZON)])


def forecast_at(args):
    """All methods' forecasts made at week o. Receives history before week o only."""
    history, o, weeks, price = args
    cache = {s: features(history, s, weeks, price) for s in range(MIN_HISTORY, o + 1)}
    fc = baselines(history, o)
    fc["ML (absolute error)"] = ml_forecast(history, o, cache, "absolute_error")
    fc["ML (Poisson)"] = ml_forecast(history, o, cache, "poisson")
    fc["ML blend"] = (fc["ML (absolute error)"] + fc["ML (Poisson)"]) / 2
    return fc


def correct_bias(P, A, origins, window=8):
    """Scale each forecast by how far recent forecasts ran high or low in total.

    At week o only forecasts whose four weeks have already passed are used.
    """
    out = P.copy()
    for i, o in enumerate(origins):
        seen = [j for j, q in enumerate(origins) if q + HORIZON <= o][-window:]
        if seen:
            out[i] *= np.clip(A[seen].sum() / P[seen].sum(), 0.7, 1.4)
    return out


def score(F, A):
    """F, A: (origins, horizon, products). Errors as % of units sold."""
    cum_f, cum_a = F[:, :LEAD_PLUS_REVIEW].sum(axis=1), A[:, :LEAD_PLUS_REVIEW].sum(axis=1)
    return {"weekly_error_pct": 100 * np.abs(F - A).sum() / A.sum(),
            "three_week_error_pct": 100 * np.abs(cum_f - cum_a).sum() / cum_a.sum(),
            "bias_pct": 100 * (F.sum() - A.sum()) / A.sum()}


def main(project):
    project = Path(project)
    units = pd.read_parquet(project / "data/weekly_units.parquet") - pd.read_parquet(project / "data/weekly_bulk.parquet")
    price = pd.read_csv(project / "data/products.csv", index_col="StockCode").avg_price.reindex(units.columns).to_numpy()
    Y, weeks = units.to_numpy(float), units.index
    T = len(Y)
    test_start = T - TEST_WEEKS

    origins = list(range(FIRST_ORIGIN, T + 1))  # the last one looks past the end of the data
    with ProcessPoolExecutor(WORKERS) as pool:
        # Later dates have more history and take longest, so start with them.
        results = list(pool.map(forecast_at, [(Y[:o], o, weeks, price) for o in reversed(origins)]))[::-1]
    preds = {k: np.stack([r[k] for r in results]) for k in results[0]}
    padded = np.vstack([Y, np.full((HORIZON, Y.shape[1]), np.nan)])
    actual = np.stack([padded[o:o + HORIZON] for o in origins])
    for k in ("ML (absolute error)", "ML blend"):
        preds[k + ", bias-corrected"] = correct_bias(preds[k], actual, origins)
    # Validation forecasts must end before the test period begins.
    val = np.array([VALIDATION_START <= o and o + HORIZON <= test_start for o in origins])
    test = np.array([test_start <= o <= T - HORIZON for o in origins])

    table = {split: pd.DataFrame({k: score(p[m], actual[m]) for k, p in preds.items()}).T.sort_values("three_week_error_pct")
             for split, m in (("validation", val), ("test", test))}
    is_ml = table["validation"].index.str.startswith("ML")
    best_ml = table["validation"].index[is_ml][0]
    best_simple = table["validation"].index[~is_ml][0]
    for split, t in table.items():
        t.round(2).to_csv(project / f"outputs/scores_{split}.csv", index_label="method")
        print(f"\n{split.upper()} ({int((val if split == 'validation' else test).sum())} forecast dates)\n{t.round(1).to_string()}")

    # Both contenders were picked on validation, so this test comparison is a fair one.
    # Resample products to get a 95% range for the improvement.
    def cum_err(name):
        return np.abs(preds[name][test][:, :3].sum(1) - actual[test][:, :3].sum(1)).sum(0)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, Y.shape[1], (4000, Y.shape[1]))
    gains = {}
    for ref in ("Same as last week", "4-week average", best_simple):
        e_new, e_ref = cum_err(best_ml), cum_err(ref)
        boot = 100 * (1 - e_new[idx].sum(1) / e_ref[idx].sum(1))
        gains[ref] = {"error_reduction_pct": 100 * (1 - e_new.sum() / e_ref.sum()),
                      "range_95": np.percentile(boot, [2.5, 97.5]).tolist()}
    by_date = lambda name: np.abs(preds[name][test][:, :3].sum(1) - actual[test][:, :3].sum(1)).sum(1)
    summary = {"top_on_validation": table["validation"].index[0], "best_ml": best_ml, "best_simple": best_simple,
               "test_first_week": str(weeks[test_start].date()), "test_last_week": str(weeks[-1].date()), "test_gain_vs": gains,
               "test_dates_ml_beats_simple": int((by_date(best_ml) < by_date(best_simple)).sum()), "test_dates": int(test.sum())}
    (project / "outputs/forecast_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    np.savez_compressed(project / "data/forecasts.npz", origins=np.array(origins), test_start=test_start,
                        actual=actual, names=np.array(list(preds)), preds=np.stack(list(preds.values())))


if __name__ == "__main__":
    main(sys.argv[1])
