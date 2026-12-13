# Project 2: Customer Churn with Boosting and SHAP

Predicts which telecom customers are about to leave, chooses who to call by expected profit instead of the default 0.5 cut off, and explains every name on the list with SHAP. Part of the book *15 Real World Projects* by ML Manuals.

Data: IBM's public Telco sample (7,043 customers, 26.5% left), downloaded by the first cell. It is sample data published for teaching, not a real company's records.

## Result (1,409 held out customers)

| Rule | Contacted | Leavers reached | Profit |
|---|---|---|---|
| Contact nobody | 0 | 0 | 0 |
| Contact everybody | 1,409 | 374 | -265 |
| Risk at least 0.5 (default) | 307 | 214 | 32,311 |
| Risk at least 0.25 (chosen by cost) | 581 | 307 | 36,080 |
| Expected gain above the offer cost | 506 | 281 | 39,465 |

Model scores: AUC 0.863 (LightGBM), 0.865 (XGBoost), 0.857 (logistic regression). The 95% bootstrap ranges overlap, so boosting is not clearly better here. The expected gain rule beats the default cut off by 7,162 (95% range 3,591 to 11,108).

## Assumptions (guesses, not data)

An offer costs $60, keeps 25% of would be leavers, and a kept customer is worth 12 months of charges. If the true success rate is 10% instead of the assumed 25%, a list built on the wrong rate loses a third of the profit, so the first step after launch is a control group.

## Limits

Random split (the file has no dates), sample data, SHAP shows what the model used and not what caused a customer to leave.

## Run it

```bash
pip install -r requirements.txt
python script.py        # downloads the data, runs every step, writes retention_list.csv
```
