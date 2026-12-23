# Demand forecasting and reorder planning

Forecasts weekly sales for 200 products of a UK online gift retailer and turns the forecasts into a weekly order list.

**Open `dashboard.html`** in any browser for the results, or **`analysis.ipynb`** for the full story.

## Results

Tested on 24 weeks (June to December 2011) that were hidden while methods were chosen.

| Forecast method | Error on three-week totals |
|---|---|
| **ML forecast** (gradient-boosted trees) | **39.2%** |
| 13-week average | 43.4% |
| Same as last week | 61.5% |

| Ordering rule, at 95% of demand met (simulated) | Average stock |
|---|---|
| Fixed weeks of cover | £321K |
| 13-week average + safety stock | £263K |
| **ML forecast + safety stock** | **£249K (22% less than fixed cover)** |

Most of the stock saving comes from sizing safety stock per product. The ML forecast adds about 6% on top.

## Limits

- The data has no stock, lead-time or cost records. Stock results are **simulated**, assuming weekly orders, two-week delivery and lost sales when stock runs out. Stock is valued at selling price. The saving also holds for one- and three-week delivery.
- On the validation weeks, the 13-week average was marginally ahead of ML (45.1% vs 45.4%). ML won on the later test weeks, so treat the gain as promising, not guaranteed.
- Safety settings were matched to 95% after the fact, to compare rules at equal service.
- After the first test run, two safeguards were added to fix a forecasting bug. They moved the test error by about 0.1 points.
- One retailer, with only one earlier Christmas to learn from.

## How it works

| Step | File |
|---|---|
| Read the workbook | `src/load_raw.py` |
| Clean and build weekly demand | `src/prepare.py` |
| Forecast and compare methods | `src/forecast.py` |
| Safety stock, orders and simulation | `src/inventory.py` |
| Build the dashboard | `src/dashboard.py` |
| Automated checks | `tests/test_project.py` |

## Run it yourself

Download the zip from the [UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii) into `data/`, then:

```
pip install -r requirements.txt
python src/load_raw.py data/online_retail_ii.zip data/raw.parquet
python src/prepare.py data/raw.parquet .
python src/forecast.py .
python src/inventory.py .
python src/dashboard.py .
python -m unittest discover -s tests
```

It takes about a minute.

## Data credit

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under CC BY 4.0. Cleaned and aggregated for this project.
