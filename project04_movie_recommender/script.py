"""Project 4 as one script. Run: python script.py (about 1 minute)."""

# ---- c01: Project 4: Movie Recommender. Download MovieLens 100K.
import os, urllib.request                            # download tools
import numpy as np, pandas as pd

# MovieLens 100K, the classic small dataset from the GroupLens research group
BASE = "https://huggingface.co/datasets/includeno/movielens-100k/resolve/main/"
os.makedirs("ml100k", exist_ok=True)
for name in ["u.data", "u.item", "u.user", "u.genre"]:
    if not os.path.exists("ml100k/" + name):         # download only once
        urllib.request.urlretrieve(BASE + name, "ml100k/" + name)
    print(f"{name:8s} {os.path.getsize('ml100k/' + name) / 1e3:8.1f} KB")


# ---- c02: Look at the ratings.
ratings = pd.read_csv("ml100k/u.data", sep="\t", names=["user", "item", "rating", "ts"])
genres = pd.read_csv("ml100k/u.genre", sep="|", names=["genre", "id"]).genre.tolist()
movies = pd.read_csv("ml100k/u.item", sep="|", encoding="latin-1", header=None,
                     names=["item", "title", "date", "video", "url"] + genres)
n_users, n_items = ratings.user.nunique(), ratings.item.nunique()
print(f"{len(ratings):,} ratings by {n_users} users on {n_items:,} movies")
filled = len(ratings) / (n_users * n_items)
print(f"share of the user by movie table that is filled: {filled:.1%}")
print("rating counts:", ratings.rating.value_counts().sort_index().to_dict())
when = pd.to_datetime(ratings.ts, unit="s")
print(f"from {when.min():%d %b %Y} to {when.max():%d %b %Y}")
print()
per_user = ratings.groupby("user").size()
per_item = ratings.groupby("item").size().sort_values(ascending=False)
keep = ["min", "50%", "mean", "max"]
print("ratings per user:", per_user.describe()[keep].round(0).to_dict())
print("ratings per movie:", per_item.describe()[keep].round(0).to_dict())


# ---- c03: The long tail.
# the long tail: a few movies get most of the ratings
top10 = per_item.head(int(n_items * 0.1)).sum() / len(ratings)
print(f"the 10% most rated movies hold {top10:.0%} of all ratings")
print(f"movies with 5 ratings or fewer: {(per_item <= 5).mean():.0%} of the catalogue")
print()
titles = movies.set_index("item").title
print("most rated:")
for i, n in per_item.head(5).items():
    print(f"  {n:4d} ratings  {titles[i]}")
print("\nthe best average rating among movies with 5 ratings or fewer:")
mean_r = ratings.groupby("item").rating.agg(["mean", "size"])
few = mean_r[mean_r["size"] <= 5].sort_values("mean", ascending=False).head(3)
for i, row in few.iterrows():
    print(f"  {row['mean']:.1f} from {int(row['size'])} ratings  {titles[i]}")


# ---- c04: Split each user's history by time.
# split each user's history by time:
# first 60% to learn, next 20% to tune, last 20% to test
ratings = ratings.sort_values(["user", "ts", "item"]).reset_index(drop=True)
by_user = ratings.groupby("user")
ratings["position"] = by_user.cumcount() / by_user.item.transform("size")
train = ratings[ratings.position < 0.6]
valid = ratings[(ratings.position >= 0.6) & (ratings.position < 0.8)]
test = ratings[ratings.position >= 0.8]
learn = ratings[ratings.position < 0.8]        # train + valid, for the final model
print(f"train {len(train):,}  valid {len(valid):,}  test {len(test):,} ratings")

def matrix(frame, values=None):
    # users x movies table; 1 where the user rated the movie (or the rating itself)
    m = np.zeros((n_users, n_items))
    m[frame.user.to_numpy() - 1, frame.item.to_numpy() - 1] = (
        1 if values is None else frame[values].to_numpy())
    return m
print("a movie counts as liked when the user rates it 4 or 5 in the held out period")
liked_valid, liked_test = (valid.rating >= 4).sum(), (test.rating >= 4).sum()
print(f"liked movies in valid: {liked_valid:,}, in test: {liked_test:,}")


# ---- c05: The scoring function.
def evaluate(scores, seen, held, k=10):
    # scores: users x movies. seen: movies we may not recommend. held: ratings to hit.
    s = np.where(seen > 0, -np.inf, scores)
    top = np.argsort(-s, axis=1)[:, :k]               # the k best movies for each user
    liked = held[held.rating >= 4].groupby("user").item.apply(lambda x: set(x - 1))
    gain = 1 / np.log2(np.arange(2, k + 2))           # a hit near the top counts more
    P, R, N, H = [], [], [], []
    for user, wanted in liked.items():
        hits = np.array([m in wanted for m in top[user - 1]])
        ideal = gain[: min(len(wanted), k)].sum()
        P.append(hits.mean()); R.append(hits.sum() / len(wanted))
        N.append((hits * gain).sum() / ideal); H.append(hits.any())
    popularity = seen.sum(0)                           # how many users rated each movie
    return {"P": np.mean(P), "R": np.mean(R), "NDCG": np.mean(N), "HR": np.mean(H),
            "coverage": len(np.unique(top)) / n_items,
            "avg_pop": popularity[top].mean(), "ndcg_users": np.array(N),
            "users": len(P)}

def show(name, r):
    print(f"{name:26s} P@10 {r['P']:.3f}  R@10 {r['R']:.3f}  NDCG@10 {r['NDCG']:.3f}  "
          f"hit {r['HR']:.2f}  coverage {r['coverage']:.1%}")


# ---- c06: Baselines: random, popular, best average rating.
seen_tr = matrix(train)
rng = np.random.RandomState(0)
count = seen_tr.sum(0)                               # how many users rated each movie
sum_r = matrix(train, "rating").sum(0)
global_mean = train.rating.mean()
# average rating, pulled towards the overall mean for movies with few ratings
bayes = (sum_r + 20 * global_mean) / (count + 20)

val_scores = {
    "random": rng.rand(n_users, n_items),
    "most popular": np.tile(count, (n_users, 1)),
    "best average rating": np.tile(bayes, (n_users, 1)),
}
for name, s in val_scores.items():
    show(name, evaluate(s, seen_tr, valid))


# ---- c07: A rating model is not a ranking model.
# predicting the rating is a different job from picking the movies to show
def rmse(pred, frame):
    return float(np.sqrt(((pred - frame.rating.to_numpy()) ** 2).mean()))

u_bias = train.groupby("user").rating.mean() - global_mean       # a generous user?
i_mean = train.groupby("item").rating.agg(["sum", "size"])
i_bias = ((i_mean["sum"] - i_mean["size"] * global_mean) / (i_mean["size"] + 10))
print(f"RMSE guessing the average rating:   {rmse(global_mean, valid):.3f}")
base = (global_mean + valid.user.map(u_bias).fillna(0).to_numpy()
        + valid.item.map(i_bias).fillna(0).to_numpy())
print(f"RMSE with user and movie bias:      {rmse(base, valid):.3f}")

# rank every movie by its predicted rating, as a rating model would suggest
ub = u_bias.reindex(range(1, n_users + 1)).fillna(0).to_numpy()
ib = i_bias.reindex(range(1, n_items + 1)).fillna(0).to_numpy()
bias_matrix = global_mean + ub[:, None] + ib[None, :]
show("rank by predicted rating", evaluate(bias_matrix, seen_tr, valid))


# ---- c08: Item to item neighbours.
# item to item: movies are similar when the same users watched both
def cosine_similarity(seen):
    unit = seen / np.maximum(np.linalg.norm(seen, axis=0, keepdims=True), 1e-9)
    sim = unit.T @ unit
    np.fill_diagonal(sim, 0)                          # a movie is not its own neighbour
    return sim

sim_tr = cosine_similarity(seen_tr)
# score = total similarity to what the user has watched
knn_scores = seen_tr @ sim_tr
show("item to item neighbours", evaluate(knn_scores, seen_tr, valid))

# what does "similar" look like? the neighbours of one famous movie
target = int(movies.index[movies.title.str.startswith("Star Wars")][0])
near = np.argsort(-sim_tr[target])[:5]
print("\nmovies most similar to", movies.title[target])
print("  " + "\n  ".join(movies.title[near]))


# ---- c09: Implicit matrix factorisation (ALS).
def als(seen, factors=32, reg=10.0, alpha=5.0, rounds=10, seed=0):
    # implicit feedback matrix factorisation by alternating least squares
    # (the method of Hu, Koren and Volinsky, 2008)
    rng = np.random.RandomState(seed)
    U = rng.normal(0, 0.1, (seen.shape[0], factors))
    V = rng.normal(0, 0.1, (seen.shape[1], factors))
    for _ in range(rounds):
        for A, B, table in ((U, V, seen), (V, U, seen.T)):
            gram = B.T @ B + reg * np.eye(factors)    # the part shared by every row
            for row in range(A.shape[0]):
                idx = np.nonzero(table[row])[0]       # what this row touched
                Bi = B[idx]
                lhs = gram + alpha * Bi.T @ Bi        # a watch counts 1 + alpha times
                A[row] = np.linalg.solve(lhs, (1 + alpha) * Bi.sum(0))
    return U, V

print("factors  reg  alpha   P@10   NDCG@10  coverage")
grid = []
for factors, reg, alpha in [(16, 10, 5), (32, 10, 5), (64, 10, 5), (64, 30, 5),
                            (64, 30, 2), (64, 100, 5), (128, 30, 5)]:
    U, V = als(seen_tr, factors, reg, alpha)
    r = evaluate(U @ V.T, seen_tr, valid)
    grid.append((r["NDCG"], factors, reg, alpha))
    print(f"{factors:5d} {reg:5d} {alpha:5.0f}   {r['P']:.3f}   {r['NDCG']:.3f}   "
          f"{r['coverage']:.1%}")
best_ndcg, F, REG, ALPHA = max(grid)
print(f"best on the validation period: {F} factors, reg {REG}, alpha {ALPHA}")


# ---- c10: Blend neighbours and factors.
# blend the two: put each score on the same scale, then mix
def z(scores):
    # standardise each user's scores so the two methods can be added
    return (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True)

U, V = als(seen_tr, F, REG, ALPHA)
mf_scores = U @ V.T
print("weight on neighbours   P@10   NDCG@10")
blend_grid = []
for w in [0, 0.25, 0.5, 0.75, 1]:
    r = evaluate(w * z(knn_scores) + (1 - w) * z(mf_scores), seen_tr, valid)
    blend_grid.append((r["NDCG"], w))
    print(f"        {w:4.2f}            {r['P']:.3f}   {r['NDCG']:.3f}")
W = max(blend_grid)[1]
print(f"chosen weight on neighbours: {W}")


# ---- c11: Final exam on the test period.
# the final exam: learn from the first 80% of every history, score on the last 20%
seen_80 = matrix(learn)
count_80 = seen_80.sum(0)
sim_80 = cosine_similarity(seen_80)
knn_80 = seen_80 @ sim_80
U80, V80 = als(seen_80, F, REG, ALPHA)
mf_80 = U80 @ V80.T
final = {
    "random": rng.rand(n_users, n_items),
    "most popular": np.tile(count_80, (n_users, 1)),
    "item to item neighbours": knn_80,
    "matrix factorisation": mf_80,
    "blend": W * z(knn_80) + (1 - W) * z(mf_80),
}
results = {name: evaluate(s, seen_80, test) for name, s in final.items()}
for name, r in results.items():
    show(name, r)
print(f"\nusers scored: {results['random']['users']}")
print("average number of ratings of a recommended movie:")
for name, r in results.items():
    print(f"  {name:26s} {r['avg_pop']:6.0f}")


# ---- c12: Bootstrap the gains.
# is the gain over "most popular" more than luck? resample the users
rng = np.random.RandomState(1)
a, b = results["blend"]["ndcg_users"], results["most popular"]["ndcg_users"]
c = results["item to item neighbours"]["ndcg_users"]
diffs = []
for _ in range(1000):
    idx = rng.randint(0, len(a), len(a))
    diffs.append(a[idx].mean() - b[idx].mean())
print(f"blend minus most popular, NDCG@10: mean {np.mean(diffs):.3f}, "
      f"95% range {np.percentile(diffs, 2.5):.3f} to {np.percentile(diffs, 97.5):.3f}")
diffs2 = []
for _ in range(1000):
    idx = rng.randint(0, len(a), len(a))
    diffs2.append(a[idx].mean() - c[idx].mean())
print(f"blend minus neighbours alone:      mean {np.mean(diffs2):.4f}, "
      f"95% range {np.percentile(diffs2, 2.5):.4f} "
      f"to {np.percentile(diffs2, 97.5):.4f}")


# ---- c13: Who is served well, and the genre mix.
# who is served well? split the users by how much history they have
n_hist = seen_80.sum(1)[np.unique(test[test.rating >= 4].user) - 1]
labels = ["under 30", "30-60", "60-120", "over 120"]
groups = pd.cut(n_hist, [0, 30, 60, 120, 1000], labels=labels)
print("ratings in the history   users   most popular   blend   (NDCG@10)")
for g in groups.categories:
    mask = (groups == g)
    print(f"  {g:20s} {mask.sum():6d}   {b[mask].mean():10.3f}   {a[mask].mean():8.3f}")

# what kind of movies come back? genre mix of the blend against what users liked
top = np.argsort(-np.where(seen_80 > 0, -np.inf, final["blend"]), axis=1)[:, :10]
rec_genres = movies[genres].to_numpy()[top.ravel()].sum(0) / top.size
liked_items = test[test.rating >= 4].item.to_numpy() - 1
liked_genres = movies[genres].to_numpy()[liked_items].sum(0) / len(liked_items)
print("\ngenre       share of recommendations   share of liked movies")
for g in np.argsort(-rec_genres)[:5]:
    print(f"{genres[g]:10s}  {rec_genres[g]:12.1%}           {liked_genres[g]:12.1%}")


# ---- c14: Cold start with content features.
# cold start: 10% of the movies are "new". No user has rated them yet.
rng = np.random.RandomState(5)
new_items = rng.choice(n_items, int(n_items * 0.1), replace=False)
is_new = np.zeros(n_items, bool); is_new[new_items] = True
warm = learn[~is_new[learn.item.to_numpy() - 1]]
seen_warm = matrix(warm)
held_new = ratings[is_new[ratings.item.to_numpy() - 1]]   # all ratings of new movies
print(f"{is_new.sum()} new movies, {len(held_new):,} ratings hidden from the model")

# content features: the 19 genre flags and the decade of release
year = pd.to_datetime(movies.date, errors="coerce").dt.year.fillna(1995)
decade = ((year - 1920) // 10).clip(0, 7).astype(int)
content = np.hstack([movies[genres].to_numpy(), np.eye(8)[decade.to_numpy()]])

# learn a map from content to the factors of the warm movies, then use it for new ones
from sklearn.linear_model import Ridge
Uw, Vw = als(seen_warm, F, REG, ALPHA)
has_ratings = seen_warm.sum(0) > 0
mapper = Ridge(alpha=3.0).fit(content[has_ratings], Vw[has_ratings])
V_new = Vw.copy(); V_new[is_new] = mapper.predict(content[is_new])
cold_scores = Uw @ V_new.T
# a simpler idea: match each user's liked genres against the genres of a new movie
liked_warm = (matrix(warm[warm.rating >= 4]) @ content[:, :19]) / 1.0
length = np.linalg.norm(liked_warm, axis=1, keepdims=True)
profile = liked_warm / np.maximum(length, 1e-9)
genre_scores = profile @ content[:, :19].T
random_scores = rng.rand(n_users, n_items)

# only new movies are candidates; every movie that is not new is blocked
blocked = np.where(is_new[None, :], 0, 1.0)
print("method                      P@10   NDCG@10   hit")
for name, s in [("random new movies", random_scores), ("genre match", genre_scores),
                ("content to factors", cold_scores)]:
    r = evaluate(s, blocked, held_new)
    print(f"{name:24s} {r['P']:.3f}   {r['NDCG']:.3f}    {r['HR']:.2f}")


# ---- c15: Recommendations with reasons.
def recommend(user, k=10, scores=final["blend"], seen=seen_80):
    # top k unseen movies, each with the watched movie that is closest to it
    s = np.where(seen[user - 1] > 0, -np.inf, scores[user - 1])
    liked = np.nonzero(seen[user - 1])[0]
    lines = []
    for m in np.argsort(-s)[:k]:
        because = liked[np.argmax(sim_80[m, liked])]      # most like this one
        lines.append(f"{movies.title[m]:42s} because you watched "
                     f"{movies.title[because]}")
    return lines

def new_visitor(favourites, k=5):
    # someone with no history: score movies by similarity to a few titles they name
    picks = [int(movies.index[movies.title.str.startswith(t)][0]) for t in favourites]
    s = sim_80[:, picks].sum(1)
    s[picks] = -np.inf
    return [movies.title[m] for m in np.argsort(-s)[:k]]

print("user 1 has watched", int(seen_80[0].sum()), "movies. Top 5:")
print("\n".join(recommend(1, 5)))
print("\na new visitor who names Toy Story and Aladdin:")
print("\n".join(new_visitor(["Toy Story", "Aladdin"])))


# ---- c16: Numbers for the figures.
# numbers for the figures
rank_share = np.cumsum(per_item.to_numpy()) / len(ratings)
fig_curve = [(round((i + 1) / n_items * 100, 1), round(rank_share[i] * 100, 1))
             for i in range(0, n_items, 40)]
fig_methods = {k: (r["P"], r["NDCG"], r["coverage"], r["avg_pop"])
               for k, r in results.items()}
print(f"{len(fig_curve)} points for the long tail curve")

