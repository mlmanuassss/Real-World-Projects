"""Project 1 as one script. Run: python script.py (needs delivery_api.py beside it)."""

# ---- c01: Project 1: Delivery Time Predictor. Download the Olist data.
import os, zipfile, urllib.request                  # download and unzip tools

# Olist's public dataset on Kaggle: about 100,000 real orders from 2016 to 2018
URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
if not os.path.exists("olist.zip"):                  # download only once
    urllib.request.urlretrieve(URL, "olist.zip")
with zipfile.ZipFile("olist.zip") as z:
    z.extractall("olist")                            # nine CSV files

for name in sorted(os.listdir("olist")):             # what did we get?
    size = os.path.getsize("olist/" + name) / 1e6
    print(f"{name:44s} {size:5.1f} MB")


# ---- c02: Look at the orders table.
import pandas as pd, numpy as np

DATES = ["order_purchase_timestamp", "order_approved_at",   # the five timestamps
         "order_delivered_carrier_date", "order_delivered_customer_date",
         "order_estimated_delivery_date"]
orders = pd.read_csv("olist/olist_orders_dataset.csv", parse_dates=DATES)

print(orders.shape)                                   # rows and columns
print(orders.order_status.value_counts().to_string()) # where each order ended up
print()
print(orders.loc[0, DATES].to_string())               # the life of one order


# ---- c03: Measure real and promised delivery time in days.
# keep orders that reached the customer, and measure each one in days
done = orders[orders.order_status == "delivered"].dropna(
    subset=["order_delivered_customer_date"]).copy()
bought = done.order_purchase_timestamp
done["days"] = (done.order_delivered_customer_date - bought).dt.total_seconds() / 86400
done["promise"] = (done.order_estimated_delivery_date - bought).dt.total_seconds() / 86400
# late = arrived on a later calendar day than the date shown to the customer
done["late"] = (done.order_delivered_customer_date.dt.normalize()
                > done.order_estimated_delivery_date)

print(f"delivered orders: {len(done):,}")
print(f"actual days   mean {done.days.mean():5.1f}  median {done.days.median():5.1f}"
      f"  90th percentile {done.days.quantile(0.9):5.1f}")
print(f"promised days mean {done.promise.mean():5.1f}  median {done.promise.median():5.1f}")
print(f"orders that arrived late: {done.late.mean():.1%}")

# share of orders in each 2 day band, for the figure
bins = np.arange(0, 52, 2)
hist_days = np.histogram(done.days.clip(upper=49.9), bins)[0] / len(done)
hist_prom = np.histogram(done.promise.clip(upper=49.9), bins)[0] / len(done)


# ---- c04: Trap 1: the newest months are different.
# trap 1: the newest orders look fast, because the slow ones have not arrived yet
orders["month"] = orders.order_purchase_timestamp.dt.to_period("M")
recent = orders[orders.month >= "2018-01"]
table = recent.groupby("month").agg(
    placed=("order_id", "size"),                                   # orders placed
    not_arrived=("order_delivered_customer_date", lambda s: s.isna().mean()))
table["median_days"] = done.groupby(done.order_purchase_timestamp.dt.to_period("M")
                                    ).days.median()               # delivered ones only
table["median_promise"] = done.groupby(done.order_purchase_timestamp.dt.to_period("M")
                                       ).promise.median()          # what Olist told them
print(table.round(3).to_string())
print("last delivery in the data:", orders.order_delivered_customer_date.max())


# ---- c05: Trap 2: map points outside Brazil.
# trap 2: a few map points lie far outside Brazil
geo = pd.read_csv("olist/olist_geolocation_dataset.csv")
inside = (geo.geolocation_lat.between(-34, 5.3)                   # Brazil's box
          & geo.geolocation_lng.between(-74, -34))
print(f"map points: {len(geo):,}, outside Brazil: {(~inside).sum()}")
print(geo[~inside].head(3).to_string())

# one point per postcode prefix: the median of its clean points
geo = (geo[inside].groupby("geolocation_zip_code_prefix")
       [["geolocation_lat", "geolocation_lng"]].median())
geo.columns = ["lat", "lng"]
print(f"postcode prefixes with a location: {len(geo):,}")


# ---- c06: Join the tables and measure distance.
customers = pd.read_csv("olist/olist_customers_dataset.csv")
sellers = pd.read_csv("olist/olist_sellers_dataset.csv")
items = pd.read_csv("olist/olist_order_items_dataset.csv")
products = pd.read_csv("olist/olist_products_dataset.csv")

items = items.merge(products, on="product_id", how="left").merge(sellers, on="seller_id")
items["volume"] = (items.product_length_cm * items.product_height_cm
                   * items.product_width_cm)                     # box size in cm3
per_order = items.groupby("order_id").agg(                       # one row per order
    n_items=("order_item_id", "size"), price=("price", "sum"),
    freight=("freight_value", "sum"), weight=("product_weight_g", "sum"),
    volume=("volume", "sum"))
first = (items.sort_values("order_item_id").groupby("order_id")  # the main item
         [["seller_id", "seller_zip_code_prefix", "seller_state", "product_category_name"]]
         .first())

df = (done.merge(customers, on="customer_id").join(per_order, on="order_id")
      .join(first, on="order_id"))
df = df.join(geo.add_prefix("c_"), on="customer_zip_code_prefix")   # customer place
df = df.join(geo.add_prefix("s_"), on="seller_zip_code_prefix")     # seller place

def km_between(lat1, lng1, lat2, lng2):
    # great circle distance on a round Earth (haversine)
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))

df["km"] = km_between(df.c_lat, df.c_lng, df.s_lat, df.s_lng)
t = df.order_purchase_timestamp
df["weekday"], df["month_n"], df["hour"] = t.dt.weekday, t.dt.month, t.dt.hour
df["same_state"] = (df.customer_state == df.seller_state).astype(int)
print(df.shape)
print(f"orders with no distance (postcode not on the map): {df.km.isna().sum()}")
print(df[["km", "freight", "weight", "same_state", "days"]].describe().round(1).to_string())


# ---- c07: Split by time.
# split by time: learn from the past, test on the months that came after
t = df.order_purchase_timestamp
train = df[(t >= "2017-01-01") & (t < "2018-04-01")]
test = df[(t >= "2018-04-01") & (t < "2018-07-01")]   # July and August left out (trap 1)
print(f"train: {len(train):,} orders, {train.order_purchase_timestamp.min():%d %b %Y}"
      f" to {train.order_purchase_timestamp.max():%d %b %Y}")
print(f"test:  {len(test):,} orders, {test.order_purchase_timestamp.min():%d %b %Y}"
      f" to {test.order_purchase_timestamp.max():%d %b %Y}")
print(f"late share   train {train.late.mean():.1%}   test {test.late.mean():.1%}")


# ---- c08: Baselines.
from sklearn.linear_model import LinearRegression

def score(name, pred, truth=None):
    truth = test.days if truth is None else truth
    err = np.abs(truth - pred)                         # error in days for each order
    print(f"{name:28s} MAE {err.mean():5.2f} days   within 3 days {(err <= 3).mean():6.1%}")
    return err.mean()

results = {}
results["Olist's promised date"] = score("Olist's promised date", test.promise)
results["median of all orders"] = score("median of all orders",
                                        np.full(len(test), train.days.median()))
by_state = train.groupby("customer_state").days.median()          # one number per state
results["median for the state"] = score("median for the customer state",
                                        test.customer_state.map(by_state))
ok = train.km.notna()                                             # straight line on km
line = LinearRegression().fit(train.loc[ok, ["km"]], train.days[ok])
km_test = test[["km"]].fillna(train.km.median())
results["straight line on distance"] = score("straight line on distance", line.predict(km_test))
print(f"line: {line.intercept_:.2f} days + {line.coef_[0] * 1000:.2f} days per 1,000 km")


# ---- c09: Gradient boosting.
import lightgbm as lgb

NUM = ["km", "freight", "price", "weight", "volume", "n_items",
       "weekday", "month_n", "hour", "same_state"]
CAT = ["customer_state", "seller_state", "product_category_name"]
LEVELS = {c: sorted(df[c].dropna().unique()) for c in CAT}    # fixed category lists

def seller_history(past):
    # how fast each seller's earlier orders arrived, from the given rows only
    return past.groupby("seller_id").days.agg(seller_median="median", seller_orders="size")

def to_X(rows, history):
    X = rows[NUM].copy()
    for c in CAT:                                     # text columns as categories
        X[c] = pd.Categorical(rows[c], categories=LEVELS[c])
    X["seller_median"] = rows.seller_id.map(history.seller_median)   # new seller: missing
    X["seller_orders"] = rows.seller_id.map(history.seller_orders).fillna(0)
    return X

PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63,
              random_state=1, verbose=-1)
history = seller_history(train)                       # learnt from the past only
model = lgb.LGBMRegressor(objective="l1", **PARAMS)   # l1 = aim at the median
model.fit(to_X(train, history), train.days)
pred = model.predict(to_X(test, history))
results["gradient boosting"] = score("gradient boosting", pred)
print(f"sellers in test never seen in training: "
      f"{(~test.seller_id.isin(history.index)).mean():.1%} of orders")


# ---- c10: Trap 3 and 4: leakage and a random split.
# trap 3: seller history computed from ALL orders, the test months included
leaky_history = seller_history(df)
leaky = lgb.LGBMRegressor(objective="l1", **PARAMS)
leaky.fit(to_X(train, leaky_history), train.days)
score("leaky seller history", leaky.predict(to_X(test, leaky_history)))

# trap 4: a random split instead of a time split
period = df[(df.order_purchase_timestamp >= "2017-01-01")
            & (df.order_purchase_timestamp < "2018-07-01")]
shuffled = period.sample(frac=1, random_state=1)
cut = int(len(shuffled) * 0.77)
a, b = shuffled[:cut], shuffled[cut:]
rand = lgb.LGBMRegressor(objective="l1", **PARAMS)
rand.fit(to_X(a, seller_history(a)), a.days)
score("random split", rand.predict(to_X(b, seller_history(a))), b.days)


# ---- c11: Feature importance.
# which inputs did the trees lean on most? (share of total gain)
gain = pd.Series(model.booster_.feature_importance("gain"),
                 index=model.booster_.feature_name())
print((gain / gain.sum()).sort_values(ascending=False).round(3).head(8).to_string())


# ---- c12: Where the model is wrong.
# where does it go wrong? error by distance, by state and by week
test = test.assign(pred=pred, err=np.abs(test.days - pred))
bands = pd.cut(test.km, [0, 100, 500, 1000, 2000, 4000])
print(test.groupby(bands, observed=True).err.agg(["mean", "size"]).round(2).to_string())
print()
worst = test.groupby("customer_state").err.agg(["mean", "size"])
print(worst[worst["size"] >= 50].sort_values("mean").tail(4).round(2).to_string())
print()
week = test.groupby(test.order_purchase_timestamp.dt.to_period("W")).agg(
    orders=("err", "size"), actual=("days", "median"), predicted=("pred", "median"),
    error=("err", "mean"))
print(week.round(1).to_string())


# ---- c13: Ranges with quantile models.
# a range, not one number: models for the 10th and 90th percentile
low = lgb.LGBMRegressor(objective="quantile", alpha=0.1, **PARAMS)
high = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **PARAMS)
X_train, X_test = to_X(train, history), to_X(test, history)
low.fit(X_train, train.days)
high.fit(X_train, train.days)
lo, hi = low.predict(X_test), high.predict(X_test)
inside = ((test.days >= lo) & (test.days <= hi)).mean()
print(f"share of test orders inside their 10 to 90 range: {inside:.1%} (aim: 80%)")
print(f"share that arrived after the 90th percentile:   {(test.days > hi).mean():.1%}"
      f" (aim: 10%)")
print(f"average width of the range: {(hi - lo).mean():.1f} days")


# ---- c14: A safety margin and the promise.
def promise_check(extra_days, rows):
    # promised date = purchase day + whole days; late if delivered on a later day
    day = rows.order_purchase_timestamp.dt.normalize()
    promised = day + pd.to_timedelta(np.ceil(extra_days), unit="D")
    late = (rows.order_delivered_customer_date.dt.normalize() > promised).mean()
    length = ((promised - rows.order_purchase_timestamp).dt.total_seconds() / 86400).mean()
    return late, length

# a safety margin, learnt on 15% of the training months held back
rng = np.random.RandomState(1)
held = rng.rand(len(train)) < 0.15
fit_rows, cal_rows = train[~held], train[held]
cal_history = seller_history(fit_rows)
high_cal = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **PARAMS)
high_cal.fit(to_X(fit_rows, cal_history), fit_rows.days)
gap = cal_rows.days - high_cal.predict(to_X(cal_rows, cal_history))
margin = np.quantile(gap, 0.95)                        # aim: 95% on time
print(f"safety margin: {margin:.2f} days")

ours = high_cal.predict(to_X(test, cal_history)) + margin
for name, extra in [("Olist's promise", test.promise), ("90th percentile only", hi),
                    ("90th percentile + margin", ours)]:
    late, length = promise_check(extra, test)
    print(f"{name:26s} late {late:5.1%}   average promise {length:5.1f} days")

# the whole trade off: add 0 to 12 days to the 90th percentile
curve = [promise_check(hi + k, test) for k in range(13)]


# ---- c15: A margin learnt on a bad month.
# what if the margin had been learnt on the most recent month instead?
t = train.order_purchase_timestamp
early, march = train[t < "2018-03-01"], train[t >= "2018-03-01"]
mar_history = seller_history(early)
high_mar = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **PARAMS)
high_mar.fit(to_X(early, mar_history), early.days)
gap_mar = march.days - high_mar.predict(to_X(march, mar_history))
margin_mar = np.quantile(gap_mar, 0.95)
late, length = promise_check(high_mar.predict(to_X(test, mar_history)) + margin_mar, test)
print(f"March: {march.late.mean():.1%} of orders late, margin {margin_mar:.2f} days")
print(f"test with the March margin: late {late:.1%}, average promise {length:.1f} days")


# ---- c16: Save the models.
import joblib

# one file holds everything the API needs, trained on all orders up to June 2018
final_rows = df[(df.order_purchase_timestamp >= "2017-01-01")
                & (df.order_purchase_timestamp < "2018-07-01")]
final_history = seller_history(final_rows)
X_final = to_X(final_rows, final_history)
bundle = {"levels": LEVELS, "num": NUM, "margin": margin, "geo": geo,
          "history": final_history,
          "sellers": sellers.set_index("seller_id")[["seller_zip_code_prefix", "seller_state"]]}
for name, objective, alpha in [("mid", "l1", None), ("low", "quantile", 0.1),
                               ("high", "quantile", 0.9)]:
    extra = {} if alpha is None else {"alpha": alpha}
    bundle[name] = lgb.LGBMRegressor(objective=objective, **extra, **PARAMS).fit(
        X_final, final_rows.days)
joblib.dump(bundle, "delivery_model.joblib")
print(f"saved, {os.path.getsize('delivery_model.joblib') / 1e6:.1f} MB")


# ---- c17: Call the API.
from fastapi.testclient import TestClient
import delivery_api                                    # the file we just wrote

client = TestClient(delivery_api.app)                  # a test browser for the API
order = {"customer_zip": "01310", "customer_state": "SP",   # Sao Paulo, near the seller
         "seller_id": final_history.seller_orders.idxmax(),   # our busiest seller
         "price": 89.9, "freight": 15.1, "weight_g": 1200, "volume_cm3": 9000,
         "category": "cama_mesa_banho", "purchase_time": "2018-06-11T10:30:00"}
print("near the seller:", client.post("/estimate", json=order).json())

far = dict(order, customer_zip="69900", customer_state="AC")   # Rio Branco, far north
print("far north:      ", client.post("/estimate", json=far).json())

