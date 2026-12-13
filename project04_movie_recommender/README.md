# Project 4: Movie Recommender

Recommends ten unseen movies per user on MovieLens 100K (943 users, 1,682 movies, 100,000 ratings). Part of the book *15 Real World Projects* by ML Manuals.

Data: MovieLens 100K from the GroupLens research group, downloaded by the first cell (not stored here; the GroupLens terms ask users to download it themselves).

## Evaluation

Each user's history is cut by time: first 60% to learn, next 20% to tune, last 20% to test. A movie is "liked" when rated 4 or 5 in the held out period. Lists are scored on the top 10.

## Result (test period, 904 users)

| Method | P@10 | NDCG@10 | Hit rate | Coverage |
|---|---|---|---|---|
| Random | 0.007 | 0.009 | 0.07 | 99.5% |
| Most popular | 0.071 | 0.090 | 0.41 | 4.3% |
| Item neighbours | 0.115 | 0.153 | 0.57 | 13.1% |
| Matrix factorisation (implicit ALS, numpy) | 0.118 | 0.159 | 0.57 | 30.5% |
| Blend (75% neighbours) | 0.122 | 0.163 | 0.58 | 18.6% |

Blend minus most popular, NDCG@10: +0.073 (95% bootstrap range 0.062 to 0.085). Blend minus neighbours alone: +0.0105 (0.005 to 0.016), small but real.

## What the chapter shows

- A rating prediction model (RMSE 1.131 down to 1.000) ranks worse (P@10 0.047) than the popularity list.
- On this small dataset simple neighbours beat matrix factorisation alone; the blend wins narrowly.
- The blend over recommends Action and Sci-Fi compared with what users liked.
- Cold start: 168 movies with no ratings, ranked using genres and decade only. Hit rate 58% against 29% random.

## Run it

```bash
pip install -r requirements.txt
python script.py        # downloads the data, runs every step
```
