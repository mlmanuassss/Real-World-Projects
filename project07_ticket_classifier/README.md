# Project 7: Support Ticket Classifier with BERT

Route 65,537 real US consumer finance complaints (CFPB, public data, Kaggle `kaggle/us-consumer-finance-complaints`) to 10 teams. Time split: learn from March to December 2015, test on 2,500 tickets from February to April 2016. DistilBERT weights come from the Kaggle copy `abhishek/distilbertbaseuncased` (original Apache 2.0). Nothing is stored in this repo; the first cell downloads both.

| Model (2,500 test tickets) | accuracy | macro F1 |
|---|---|---|
| Always the biggest team | 26.2% | 0.041 |
| TF-IDF + logistic, 6,000 tickets | 80.8% | 0.589 |
| TF-IDF + logistic, all 51,450 of 2015 | 84.7% | 0.753 |
| Frozen DistilBERT + logistic, 6,000 | 74.4% | 0.585 |
| Fine tuned DistilBERT, 6,000 | 83.6% | 0.736 |

Fine tuned minus TF-IDF on the same 6,000: +2.8 points (95% range +1.3 to +4.3). Against TF-IDF on 8.5 times more data: a tie (-1.1, range -2.4 to +0.2). Cost: 47 ms vs 0.7 ms per ticket, 266 MB vs 24 MB. Traps shown: random split overstates accuracy by 1.8 points; only the first 128 tokens are read; a confidence limit does not stop a no-topic message being routed (89.8% to Debt collection).
