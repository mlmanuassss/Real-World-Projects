# delivery_api.py: a small web service that answers "when will this order arrive?"
import numpy as np, pandas as pd, joblib
from fastapi import FastAPI
from pydantic import BaseModel

bundle = joblib.load("delivery_model.joblib")          # models, places, seller history
app = FastAPI(title="Delivery time estimate")

class Order(BaseModel):
    customer_zip: str                                  # first five digits of the postcode
    customer_state: str
    seller_id: str
    price: float
    freight: float
    weight_g: float
    volume_cm3: float
    category: str
    purchase_time: str                                 # ISO time, e.g. 2018-06-11T10:30:00
    n_items: int = 1

def distance_km(a, b):
    # great circle distance between two (lat, lng) points
    la1, lo1, la2, lo2 = map(np.radians, [a[0], a[1], b[0], b[1]])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(2 * 6371 * np.arcsin(np.sqrt(h)))

def features(o):
    geo, seller = bundle["geo"], bundle["sellers"]
    when = pd.Timestamp(o.purchase_time)
    s = seller.loc[o.seller_id]                        # an unknown seller raises KeyError
    c_pt = geo.loc[int(o.customer_zip)].to_numpy() if int(o.customer_zip) in geo.index else None
    s_pt = geo.loc[s.seller_zip_code_prefix].to_numpy() if s.seller_zip_code_prefix in geo.index else None
    km = distance_km(c_pt, s_pt) if c_pt is not None and s_pt is not None else np.nan
    row = {"km": km, "freight": o.freight, "price": o.price, "weight": o.weight_g,
           "volume": o.volume_cm3, "n_items": o.n_items, "weekday": when.weekday(),
           "month_n": when.month, "hour": when.hour,
           "same_state": int(o.customer_state == s.seller_state)}
    X = pd.DataFrame([row])
    for col, value in [("customer_state", o.customer_state), ("seller_state", s.seller_state),
                       ("product_category_name", o.category)]:
        X[col] = pd.Categorical([value], categories=bundle["levels"][col])
    hist = bundle["history"]
    X["seller_median"] = hist.seller_median.get(o.seller_id, np.nan)
    X["seller_orders"] = hist.seller_orders.get(o.seller_id, 0)
    return X, when

@app.post("/estimate")
def estimate(o: Order):
    X, when = features(o)
    mid, low, high = (float(bundle[k].predict(X)[0]) for k in ("mid", "low", "high"))
    promise = int(np.ceil(high + bundle["margin"]))    # whole days, with the safety margin
    return {"typical_days": round(mid, 1),
            "likely_range_days": [round(max(low, 0.5), 1), round(high, 1)],
            "safe_promise_days": promise,
            "promise_date": str((when.normalize() + pd.Timedelta(days=promise)).date())}
