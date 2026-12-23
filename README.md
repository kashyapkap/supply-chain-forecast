# Demand forecasting and reorder planning

Works out the cheapest orders to place each week for 200 products of a UK online gift retailer, and tests the plan when deliveries run late.

**Open `dashboard.html`** in any browser and move the sliders: the order list, stock and yearly cost recalculate. **`analysis.ipynb`** tells the full story.

## Results

Simulated on 24 weeks (June to December 2011) that were not used to tune anything. Costs are assumed: £5 per order line, 25% a year to hold stock, 50% margin.

| Ordering rule | Yearly cost | Demand met | Order lines a year |
|---|---|---|---|
| Weekly top-up, fixed weeks of cover | £126K | 97.0% | 8,273 |
| Monthly-size orders, fixed weeks of cover | £108K | 96.5% | 2,456 |
| Weekly top-up, ML forecast (version 1) | £83K | 98.7% | 7,916 |
| Cost-based, simple forecast | £58K | 99.1% | 2,139 |
| **Cost-based, ML forecast** | **£56K** | **99.3%** | **2,154** |

- **32% lower cost than the best simpler rule.** Across 24 cost combinations the saving ranges from 5% to 56%. Each rule was tuned for its own lowest cost.
- **Most of it comes from ordering less often.** ML instead of a simple forecast typically adds about 2%.
- **Late deliveries:** when 30% of orders arrive one or two weeks late, planning for it cuts yearly cost by 16% compared with assuming two weeks every time.
- **Forecast error** on three-week totals is 31.1%, against 32.9% for the best simple method and 46.8% for repeating last week.
- **Range review:** 43% of all products sold are small, erratic sellers (class CZ) that bring in 3.5% of revenue.

## Limits

- The data has no stock, lead-time, supplier or cost records. Everything about cost and stock is **simulated from assumptions**.
- The cheapest plan holds more stock than version 1 (about £153K at cost, against £112K). If cash is tight, set a service level in the dashboard instead.
- **Bulk orders are excluded** and should be planned separately. A bulk order is bigger than the product's average week and at least 50 units: 0.8% of orders, 18% of units.
- The forecast still runs about 7% low on the test weeks, when sales were climbing towards Christmas.
- The test weeks were also used to judge version 1, so they are no longer completely fresh.
- One retailer, with only one earlier Christmas to learn from. Recorded sales can understate true demand.

## How it works

| Step | File |
|---|---|
| Read the workbook | `src/load_raw.py` |
| Clean, split out bulk orders, ABC-XYZ classes | `src/prepare.py` |
| Forecast and compare methods | `src/forecast.py` |
| Cost-based orders, compared with simpler rules | `src/inventory.py` |
| Late deliveries and uncertain demand (Monte Carlo) | `src/uncertainty.py` |
| Build the interactive dashboard | `src/dashboard.py` |
| Automated checks | `tests/test_project.py` |

**The ordering rule.** Order when stock falls to the reorder point: expected sales until the next delivery, plus safety stock. Order size is the economic order quantity, `sqrt(2 × yearly demand × order cost / yearly holding cost per unit)`. Safety stock is set where one more unit costs as much to hold as the lost sales it prevents.

## Run it yourself

Download the zip from the [UCI page](https://archive.ics.uci.edu/dataset/502/online+retail+ii) into `data/`, then:

```
pip install -r requirements.txt
python src/load_raw.py data/online_retail_ii.zip data/raw.parquet
python src/prepare.py data/raw.parquet .
python src/forecast.py .
python src/inventory.py .
python src/uncertainty.py .
python src/dashboard.py .
python -m unittest discover -s tests
```

It takes about two minutes.

## Data credit

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Licensed under CC BY 4.0. Cleaned and aggregated for this project.
