# Project 1: Delivery Time Predictor

Estimates how many days an online order will take to arrive, gives a likely range, and turns it into a delivery promise with a safety margin. Built on the public Olist marketplace data (96,470 delivered orders, 2016 to 2018). Part of the book *15 Real World Projects* by ML Manuals.

## Result (April to June 2018, never seen in training)

| Method | Error (days) | Late | Average promise (days) |
|---|---|---|---|
| Olist promise today | 14.7 | 4.2% | 24.7 |
| Median of all orders | 5.8 | | |
| Median for the customer state | 4.7 | | |
| Straight line on distance | 5.7 | | |
| Gradient boosting (LightGBM) | 4.6 | | |
| Boosting, 90th percentile plus safety margin | | 4.3% | 23.0 |

At the same late rate the model's promise is 1.7 days (about 7%) shorter than the marketplace's own.

## What was done

- Time based split: train January 2017 to March 2018, test April to June 2018. July and August 2018 left out because the business changed (promise length falls from 23 to 13 days).
- Seller history built from training orders only. Using all orders (leakage) makes the error look like 3.96 instead of 4.57.
- Known weak spots: remote states, distances over 2,000 km, sellers never seen before (14% of test orders), and the 2018 lorry drivers' strike.

## Run it

```bash
pip install -r requirements.txt
python script.py          # downloads the data from Kaggle, runs every step, saves delivery_model.joblib
```

The notebook has the same cells with their saved outputs. `delivery_api.py` is a FastAPI service (`uvicorn delivery_api:app`) that returns the typical days, a likely range and a safe promise date.

## Data

Brazilian E-Commerce Public Dataset by Olist (Kaggle, `olistbr/brazilian-ecommerce`), CC BY NC SA 4.0. Downloaded by the first cell, not stored in this repository.
