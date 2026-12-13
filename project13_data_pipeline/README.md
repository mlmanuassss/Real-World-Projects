# Project 13: Data pipeline feeding a model and a search index

Monthly CFPB complaint files go through raw checks, cleaning with a reject log, an idempotent DuckDB upsert, a gated model retrain (TF-IDF + linear SVM) and a growing TF-IDF search index. No language model and no key needed. Data: the CFPB consumer complaints file used in Project 7 (not committed).

| Test | Result |
|---|---|
| broken February files stopped by the gates | 6 of 6 (renamed column, 30% and 100% shuffled labels, text cut to 40 characters, empty narrative, 30% of rows) |
| accuracy if one fully shuffled month got in | 84.8% vs 85.6% clean |
| accuracy if three months of shuffled labels got in | 81.5% |
| monthly retraining vs one model trained on 2015, on March and April 2016 | +0.1 points (95% range -0.4 to +0.5), no measurable gain |
| search: same product in top 5 | 67.1% (random 18.5%); a stale index scores the same |
| rerun the same file | 0 new rows; 4 pytest tests pass |
