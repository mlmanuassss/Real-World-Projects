# Project 3: Store Sales Forecasting

Forecasts daily sales for 1,115 Rossmann drugstores six weeks ahead, with a range for every day. Part of the book *15 Real World Projects* by ML Manuals.

Data: Rossmann Store Sales (Kaggle competition files, 2013 to July 2015), downloaded by the first cell. It is not stored in this repository.

## The rule that shapes everything

Forecast horizon: 42 days. Every sales based feature is at least 42 days old when it is used, so the model never sees a day closer than the forecast could. Calendar, promotions and school holidays are known in advance and are used freely.

## Result (final test: 20 June to 31 July 2015, scored once)

| Method | RMSPE | WAPE |
|---|---|---|
| LightGBM | 0.131 | 8.9% |
| Same weekday last year | 0.169 | 11.7% |
| Same weekday, average of 8 weeks | 0.243 | 17.3% |
| Store average, 4 weeks | 0.354 | 21.6% |

Added up, errors shrink: 4.7% for the whole chain per day, 5.2% for one store per week, 8.9% for one store per day. Bias +0.4%.

Raw 10th to 90th percentile range held 70% of store days. After a margin chosen on the three development backtests it held 88.6% (aim 80%).

## Traps shown in the chapter

- Same day customer counts: RMSPE 0.076, not available at forecast time.
- Random split: RMSPE 0.116, tests on days that sit between training days.
- 180 stores missing from July to December 2014: last year's sales do not exist for them (error 0.170 vs 0.125).

## Run it

```bash
pip install -r requirements.txt
python script.py        # downloads the data, runs every step (about 4 minutes), writes sales_model.joblib
```
