"""Project 3 as one script. Run: python script.py (about 4 minutes)."""

# ---- c01: Project 3: Store Sales Forecasting. Download the Rossmann data.
import os, zipfile, urllib.request                   # download and unzip tools
import pandas as pd, numpy as np

# Rossmann's daily sales for 1,115 drugstores in Germany, shared on Kaggle
URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "pratyushakar/rossmann-store-sales")
if not os.path.exists("rossmann.zip"):               # download only once
    urllib.request.urlretrieve(URL, "rossmann.zip")
with zipfile.ZipFile("rossmann.zip") as z:
    z.extractall("rossmann")
for name in sorted(os.listdir("rossmann")):
    print(f"{name:12s} {os.path.getsize('rossmann/' + name) / 1e6:5.1f} MB")


# ---- c02: Look at the sales file and find the gaps.
sales = pd.read_csv("rossmann/train.csv", parse_dates=["Date"],
                    dtype={"StateHoliday": str})      # holiday codes mix 0 and letters
stores = pd.read_csv("rossmann/store.csv")
print(sales.shape, stores.shape)
print(sales.head(3).to_string(index=False))
print()
first, last = sales.Date.min(), sales.Date.max()
n_days = (last - first).days + 1
n_stores = sales.Store.nunique()
print(f"{first:%d %b %Y} to {last:%d %b %Y}: {n_days} days, {n_stores} stores")
print(f"rows we should have: {n_days * n_stores:,}, rows we have: {len(sales):,}")
is_open = sales.Open == 1
print(f"open days: {is_open.sum():,}, closed days: {(~is_open).sum():,}")
print(f"open days with zero sales: {(is_open & (sales.Sales == 0)).sum()}")
print("state holiday codes:", sales.StateHoliday.value_counts().to_dict())


# ---- c03: Weekday, promotion and Christmas patterns.
# the shape of the sales: open days only
op = sales[(sales.Open == 1) & (sales.Sales > 0)]
print("average sales on an open day, by weekday (1 = Monday):")
print(op.groupby("DayOfWeek").Sales.mean().round(0).to_string())
print()
print("with and without a promotion:")
print(op.groupby("Promo").Sales.agg(["mean", "size"]).round(0).to_string())
print()
print("daily sales of one store around Christmas 2013 (store 1):")
print(sales[(sales.Store == 1) & sales.Date.between("2013-12-20", "2013-12-28")]
      [["Date", "DayOfWeek", "Open", "Sales", "StateHoliday"]].to_string(index=False))


# ---- c04: Stores that vanish for six months.
# trap: stores that vanish. Count missing days per store on a full calendar
days = pd.date_range(first, last)
store_ids = np.sort(sales.Store.unique())
full = pd.MultiIndex.from_product([days, store_ids], names=["Date", "Store"])
cal = sales.set_index(["Date", "Store"]).reindex(full)       # one row per store per day
absent = cal.Sales.isna().groupby("Store").sum()             # days with no row at all
print(f"missing store days: {absent.sum():,}")
gone = absent[absent > 100]
print(f"stores missing more than 100 days: {len(gone)}")
rows = cal.Sales.isna().groupby("Date").sum()
print("missing stores per day:")
print(rows.groupby(rows.index.to_period("M")).mean().round(0).loc["2014-05":"2015-02"]
      .to_string())


# ---- c05: Full calendar and features shifted by 42 days or more.
# fill the gaps: an absent store day is a closed store day
cal["Open"] = cal.Open.fillna(0)
cal["Sales"] = cal.Sales.fillna(0)
for c in ["Promo", "SchoolHoliday"]:
    cal[c] = cal[c].fillna(0)
cal["StateHoliday"] = cal.StateHoliday.fillna("0")

S = cal.Sales.unstack()                              # rows = days, columns = stores
open_sales = S.where((cal.Open.unstack() == 1) & (S > 0))   # NaN when closed

H = 42                                               # we forecast up to 42 days ahead
def avg(frames):
    # average of several shifted tables, ignoring missing values
    stack = np.stack([f.to_numpy() for f in frames])
    return pd.DataFrame(np.nanmean(stack, axis=0), index=frames[0].index,
                        columns=frames[0].columns)

feat = {
    "lag364": open_sales.shift(364),                 # same weekday one year ago
    # same weekday, averaged over 8 weeks
    "dow8": avg([open_sales.shift(H + 7 * k) for k in range(8)]),
    "lvl28": open_sales.shift(H).rolling(28, min_periods=7).mean(), # level, 4 weeks
    "lvl28py": open_sales.shift(H + 364).rolling(28, min_periods=7).mean(),
    "py15": open_sales.rolling(15, center=True, min_periods=5).mean().shift(364),
}
long = pd.concat([f.stack(future_stack=True).rename(n)
                  for n, f in feat.items()], axis=1)
d = cal.join(long).reset_index().merge(stores, on="Store", how="left")
print(d.shape)
one_row = d[(d.Store == 1) & (d.Date == "2015-06-20")]
print(one_row[list(feat)].round(0).to_string(index=False))


# ---- c06: Calendar and store features.
t = d.Date
d["ratio"] = d.lvl28 / d.lvl28py                     # is the store growing?
d["dow"], d["dom"], d["month"] = t.dt.dayofweek, t.dt.day, t.dt.month
d["woy"], d["doy"] = t.dt.isocalendar().week.astype(int), t.dt.dayofyear
d["promo_py"] = d.groupby("Store").Promo.shift(364)  # was there a promotion a year ago?
# months since the nearest competitor opened
d["comp_open_m"] = ((t.dt.year - d.CompetitionOpenSinceYear) * 12
                    + (t.dt.month - d.CompetitionOpenSinceMonth))
for c in ["StoreType", "Assortment", "StateHoliday"]:
    d[c] = d[c].astype("category")

FEAT = ["Store", "dow", "dom", "month", "woy", "doy", "Promo", "promo_py",
        "SchoolHoliday", "StateHoliday", "StoreType", "Assortment",
        "CompetitionDistance", "comp_open_m", "Promo2",
        "lag364", "dow8", "lvl28", "lvl28py", "py15", "ratio"]
print(len(FEAT), "features:", ", ".join(FEAT))


# ---- c07: Time backtests on three development origins.
import lightgbm as lgb

def rmspe(y, p):
    # root mean square percentage error, the Kaggle competition's score
    return float(np.sqrt((((y - p) / y) ** 2).mean()))
def wape(y, p):
    # total absolute error as a share of total sales
    return float(np.abs(y - p).sum() / y.sum())

PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=127,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=1, verbose=-1)
def usable(frame):
    # a store day we can learn from or be scored on: open, with sales
    return frame[(frame.Open == 1) & (frame.Sales > 0)]

def split(origin, days_ahead=H):
    # train on days before the origin, test on the 42 days after it
    o = pd.Timestamp(origin)
    train = usable(d[(d.Date < o) & (d.Date >= "2014-01-01")])
    test = usable(d[(d.Date >= o) & (d.Date < o + pd.Timedelta(days=days_ahead))])
    return train, test

def run_fold(origin):
    train, test = split(origin)
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[FEAT], np.log1p(train.Sales))            # learn log sales
    pred = np.expm1(model.predict(test[FEAT]))
    y = test.Sales.to_numpy()
    row = {"boosting": (rmspe(y, pred), wape(y, pred))}
    fill = test.dow8.fillna(test.Sales.mean())
    row["same weekday, 8 weeks"] = (rmspe(y, fill.to_numpy()), wape(y, fill.to_numpy()))
    ly = test.lag364.fillna(test.dow8).fillna(test.Sales.mean())
    row["same weekday last year"] = (rmspe(y, ly.to_numpy()), wape(y, ly.to_numpy()))
    lv = test.lvl28.fillna(test.dow8).fillna(test.Sales.mean())
    row["store average, 4 weeks"] = (rmspe(y, lv.to_numpy()), wape(y, lv.to_numpy()))
    return row, test.assign(pred=pred), model

FOLDS = ["2015-02-07", "2015-03-21", "2015-05-02"]    # development backtests
dev = {}
print("origin       method                       RMSPE   WAPE")
for o in FOLDS:
    row, _, _ = run_fold(o)
    dev[o] = row
    for name, (a, b) in row.items():
        print(f"{o}   {name:26s} {a:7.3f} {b:6.3f}")


# ---- c08: The final exam: one origin, scored once.
# the final exam: one origin, scored once, after every choice was made
final_row, test_d, final_model = run_fold("2015-06-20")
print("method                       RMSPE   WAPE   (6 weeks from 20 Jun 2015, "
      f"{len(test_d):,} store days)")
for name, (a, b) in sorted(final_row.items(), key=lambda kv: kv[1][0]):
    print(f"{name:26s} {a:7.3f} {b:6.3f}")

# the same forecast, added up: a manager may care about a week or the whole chain
y, p = test_d.Sales, test_d.pred
daily = test_d.groupby("Date")[["Sales", "pred"]].sum()
day_err = (daily.Sales - daily.pred).abs() / daily.Sales
print(f"\nchain total per day: average error {day_err.mean():.1%}")
weeks = test_d.assign(w=test_d.Date.dt.to_period("W"))
week = weeks.groupby(["Store", "w"])[["Sales", "pred"]].sum()
week_err = (week.Sales - week.pred).abs().sum() / week.Sales.sum()
print(f"one store, one week:  total error {week_err:.1%}")
print(f"one store, one day:   total error {wape(y.to_numpy(), p.to_numpy()):.1%}")
print(f"overall bias: forecast is {p.sum() / y.sum() - 1:+.1%} of actual sales")


# ---- c09: Traps: same day customers and a random split.
# trap 1: a column we will not have. Customers counted on the same day
train, test = split("2015-06-20")
FEAT_LEAK = FEAT + ["Customers"]
leaky = lgb.LGBMRegressor(**PARAMS).fit(train[FEAT_LEAK], np.log1p(train.Sales))
p_leak = np.expm1(leaky.predict(test[FEAT_LEAK]))
print(f"with same day Customers: RMSPE {rmspe(test.Sales.to_numpy(), p_leak):.3f}  "
      f"(honest {final_row['boosting'][0]:.3f})")

# trap 2: a random split, so each test day has neighbours in the training data
period = usable(d[d.Date >= "2014-01-01"]).sample(frac=1, random_state=0)
cut = int(len(period) * 0.85)
a, b = period[:cut], period[cut:]
rand = lgb.LGBMRegressor(**PARAMS).fit(a[FEAT], np.log1p(a.Sales))
p_rand = np.expm1(rand.predict(b[FEAT]))
print(f"random split:            RMSPE {rmspe(b.Sales.to_numpy(), p_rand):.3f}  "
      f"(honest {final_row['boosting'][0]:.3f})")


# ---- c10: Error analysis.
# where does the forecast go wrong?
test_d["gap"] = (test_d.Date - pd.Timestamp("2015-06-20")).dt.days
def by(frame, key):
    return frame.groupby(key, observed=True).apply(
        lambda g: pd.Series({"RMSPE": rmspe(g.Sales.to_numpy(), g.pred.to_numpy()),
                             "store days": len(g)}), include_groups=False).round(3)
weeks = pd.cut(test_d.gap, [-1, 6, 13, 20, 27, 34, 41],
               labels=["day 1-7", "8-14", "15-21", "22-28", "29-35", "36-42"])
print(by(test_d, weeks).to_string())
print()
print(by(test_d, "StoreType").to_string())
print()
has_ly = test_d.lag364.isna().map({True: "no sales a year ago", False: "has last year"})
print(by(test_d, has_ly).to_string())
print()
days_err = test_d.groupby("Date").apply(
    lambda g: pd.Series({"RMSPE": rmspe(g.Sales.to_numpy(), g.pred.to_numpy()),
                         "forecast vs actual": g.pred.sum() / g.Sales.sum() - 1}),
    include_groups=False)
print("the five worst days:")
print(days_err.sort_values("RMSPE", ascending=False).head(5).round(3).to_string())


# ---- c11: Forecast ranges with quantile models.
# a range, not a single number: models for the 10th and 90th percentile
def quantile_models(train):
    return {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **PARAMS)
                  .fit(train[FEAT], np.log1p(train.Sales)) for q in (0.1, 0.9)}

def covered(test, lo, hi):
    return float(((test.Sales >= lo) & (test.Sales <= hi)).mean())

qm = quantile_models(train)
lo, hi = (np.expm1(qm[q].predict(test[FEAT])) for q in (0.1, 0.9))
below, above = (test.Sales < lo).mean(), (test.Sales > hi).mean()
print(f"raw range: {covered(test, lo, hi):.1%} of store days inside (aim 80%), "
      f"{below:.1%} below, {above:.1%} above")

# widen the range by the amount that would have fixed the three development folds
scores = []
for o in FOLDS:
    tr_o, te_o = split(o)
    q_o = quantile_models(tr_o)
    lo_o, hi_o = (q_o[q].predict(te_o[FEAT]) for q in (0.1, 0.9))
    y_o = np.log1p(te_o.Sales.to_numpy())
    # how far outside the range, in log units
    scores.append(np.maximum(lo_o - y_o, y_o - hi_o))
margin = float(np.quantile(np.concatenate(scores), 0.8))
lo2 = np.expm1(np.log1p(lo) - margin)
hi2 = np.expm1(np.log1p(hi) + margin)
print(f"margin from the development folds: {margin:.3f} in log sales "
      f"(about {np.expm1(margin):.0%})")
print(f"adjusted range: {covered(test, lo2, hi2):.1%} inside, average width "
      f"{(hi2 - lo2).mean():,.0f} on average sales of {test.Sales.mean():,.0f}")


# ---- c12: Feature importance.
gain = pd.Series(final_model.booster_.feature_importance("gain"), index=FEAT)
print((gain / gain.sum()).sort_values(ascending=False).head(8).round(3).to_string())


# ---- c13: Final model and forecast function.
import joblib

# the model for real use: trained on everything up to the last day we have
all_train = usable(d[d.Date >= "2014-01-01"])
target = np.log1p(all_train.Sales)
production = {"mid": lgb.LGBMRegressor(**PARAMS).fit(all_train[FEAT], target),
              "q": quantile_models(all_train), "margin": margin}
joblib.dump(production, "sales_model.joblib")

def forecast_store(store, rows):
    # rows: the store's calendar for the coming days, with features filled in
    X = rows[FEAT]
    mid = np.expm1(production["mid"].predict(X))
    # the 10th and 90th percentile models, widened by the margin (in log units)
    low = np.expm1(production["q"][0.1].predict(X) - production["margin"])
    high = np.expm1(production["q"][0.9].predict(X) + production["margin"])
    return pd.DataFrame({"date": rows.Date.dt.date.to_numpy(), "forecast": mid.round(0),
                         "low": low.round(0), "high": high.round(0),
                         "actual": rows.Sales.to_numpy()})

# a demonstration on the last 7 days of the data, treated as if they were the future
week = usable(d[(d.Store == 1) & (d.Date >= "2015-07-25")])
print(forecast_store(1, week).to_string(index=False))


# ---- c14: Data for the figures.
# data for the figures: the chain and one store over the test weeks
daily_fig = daily.copy()
one = 262                                    # a busy store, picked before looking
st_fig = test_d[test_d.Store == one].sort_values("Date")
lo_s, hi_s = (np.expm1(qm[q].predict(st_fig[FEAT]) + s * margin)   # log units
              for q, s in ((0.1, -1), (0.9, 1)))
st_fig = st_fig.assign(lo=lo_s, hi=hi_s)
inside = (st_fig.Sales >= st_fig.lo) & (st_fig.Sales <= st_fig.hi)
print(f"store {one}: {len(st_fig)} open days, {inside.mean():.0%} inside its range")
print(st_fig[["Date", "Sales", "pred", "lo", "hi"]].head(5).round(0)
      .to_string(index=False))

