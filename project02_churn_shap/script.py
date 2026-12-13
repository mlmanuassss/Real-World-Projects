"""Project 2 as one script. Run: python script.py"""

# ---- c01: Project 2: Customer Churn with Boosting and SHAP. Download the IBM Telco data.
import os, urllib.request                            # download tools
import pandas as pd, numpy as np

# IBM's public sample data: one row per customer of a telephone and internet company
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
if not os.path.exists("telco.csv"):                  # download only once
    urllib.request.urlretrieve(URL, "telco.csv")
df = pd.read_csv("telco.csv")
print(df.shape)
print(df.iloc[0].to_string())                        # one customer, all 21 columns


# ---- c02: Check the target and fix TotalCharges.
print(df.Churn.value_counts().to_string())
print(f"churn rate: {(df.Churn == 'Yes').mean():.1%}")
print()
print("TotalCharges is text, not numbers:", df.TotalCharges.dtype)
blank = df[df.TotalCharges.str.strip() == ""]        # which rows hold only spaces?
print(f"rows where it is blank: {len(blank)}, all with tenure = {blank.tenure.unique()}")

df["TotalCharges"] = pd.to_numeric(df.TotalCharges.str.strip(), errors="coerce")
df["churned"] = (df.Churn == "Yes").astype(int)      # the target: 1 = left
print()
print("how well can money alone explain total charges?")
ok = df.TotalCharges.notna()
corr = np.corrcoef(df.TotalCharges[ok], (df.tenure * df.MonthlyCharges)[ok])[0, 1]
print(f"correlation of TotalCharges with tenure x MonthlyCharges: {corr:.3f}")


# ---- c03: Churn rate by contract, tenure, internet service and payment.
def churn_by(col):
    # share of customers that left, for each value of a column
    g = df.groupby(col, observed=True).churned.agg(["mean", "size"])
    g["mean"] = (g["mean"] * 100).round(1)
    return g.rename(columns={"mean": "left %", "size": "customers"})

print(churn_by("Contract").to_string(), "\n")
print(churn_by(pd.cut(df.tenure, [-1, 6, 12, 24, 48, 72])).to_string(), "\n")
print(churn_by("InternetService").to_string(), "\n")
print(churn_by("PaymentMethod").to_string())


# ---- c04: Split and baselines.
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

X = df.drop(columns=["customerID", "Churn", "churned"])   # the id says nothing useful
y = df.churned
CATS = X.select_dtypes(exclude="number").columns.tolist() # the text columns
for c in CATS:                                       # trees read these as categories
    X[c] = X[c].astype("category")

X_train, X_test, y_train, y_test = train_test_split(     # 80% to learn, 20% locked away
    X, y, test_size=0.2, stratify=y, random_state=7)
print(f"train {len(X_train):,} customers ({y_train.mean():.1%} left), "
      f"test {len(X_test):,} ({y_test.mean():.1%} left)")

def report(name, p, extra=""):
    # three scores for a vector of predicted probabilities p
    print(f"{name:26s} AUC {roc_auc_score(y_test, p):.3f}   "
          f"PR-AUC {average_precision_score(y_test, p):.3f}   "
          f"accuracy {accuracy_score(y_test, p >= 0.5):.3f} {extra}")

# baseline 1: say that nobody ever leaves
print(f"nobody leaves: accuracy {1 - y_test.mean():.3f}, and it finds 0 of "
      f"{y_test.sum()} leavers")
# baseline 2: logistic regression on one hot columns
dummies = pd.get_dummies(X, drop_first=True).astype(float).fillna(0)
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
logit.fit(dummies.loc[X_train.index], y_train)
p_logit = logit.predict_proba(dummies.loc[X_test.index])[:, 1]
report("logistic regression", p_logit)


# ---- c05: LightGBM and XGBoost, with cross validation.
import lightgbm as lgb, xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_score

def new_lgb():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                              min_child_samples=30, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=1, verbose=-1)

def new_xgb():
    return xgb.XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3,
                             subsample=0.8, colsample_bytree=0.8, random_state=1,
                             enable_categorical=True, tree_method="hist")

lgb_model = new_lgb().fit(X_train, y_train)
xgb_model = new_xgb().fit(X_train, y_train)
p_lgb = lgb_model.predict_proba(X_test)[:, 1]
p_xgb = xgb_model.predict_proba(X_test)[:, 1]
report("LightGBM", p_lgb)
report("XGBoost", p_xgb)

# the same models on 5 different slices of the training data
cv = StratifiedKFold(5, shuffle=True, random_state=3)
print()
for name, model, data in [("logistic regression", logit, dummies.loc[X_train.index]),
                          ("LightGBM", new_lgb(), X_train),
                          ("XGBoost", new_xgb(), X_train)]:
    s = cross_val_score(model, data, y_train, cv=cv, scoring="roc_auc")
    print(f"{name:20s} 5 fold AUC {s.mean():.3f} +/- {s.std():.3f}   {s.round(3)}")


# ---- c06: Bootstrap the test scores.
# how much could the test score change by luck alone? resample the test customers
rng = np.random.RandomState(0)
yt = y_test.to_numpy()
scores = {"logistic regression": p_logit, "LightGBM": p_lgb, "XGBoost": p_xgb}
boot = {k: [] for k in scores}
for _ in range(1000):
    idx = rng.randint(0, len(yt), len(yt))           # draw with replacement
    for k, p in scores.items():
        boot[k].append(roc_auc_score(yt[idx], p[idx]))
for k, v in boot.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    print(f"{k:20s} test AUC {np.mean(v):.3f}, 95% range {lo:.3f} to {hi:.3f}")
diff = np.array(boot["LightGBM"]) - np.array(boot["logistic regression"])
print(f"LightGBM minus logistic regression: mean {diff.mean():.4f}, "
      f"95% range {np.percentile(diff, 2.5):.4f} to {np.percentile(diff, 97.5):.4f}")


# ---- c07: Lift at the top of the ranking.
from sklearn.metrics import confusion_matrix
tn, fp, fn, tp = confusion_matrix(y_test, p_lgb >= 0.5).ravel()
print(f"at the usual cut off of 0.5: found {tp} of {tp + fn} leavers "
      f"(recall {tp / (tp + fn):.1%}), {fp} wrongly flagged, precision {tp / (tp + fp):.1%}")

# what if we only call the riskiest 10% of customers?
order = np.argsort(-p_lgb)
for share in [0.1, 0.2, 0.3]:
    top = order[: int(len(order) * share)]
    print(f"top {share:.0%} by risk: {yt[top].mean():.1%} of them leave "
          f"(lift {yt[top].mean() / yt.mean():.1f}x), they hold "
          f"{yt[top].sum() / yt.sum():.1%} of all leavers")


# ---- c08: Choose the cut off by profit, on out of fold training predictions.
from sklearn.model_selection import cross_val_predict

OFFER = 60       # dollars: cost of the retention offer given to one customer
WORKS = 0.25     # share of would be leavers the offer keeps
MONTHS = 12      # a kept customer is worth 12 more months of charges

monthly = df.loc[X_test.index, "MonthlyCharges"].to_numpy()
def profit(contact, leavers, monthly_charge):
    # gain for the leavers we keep, minus the offer paid to everyone contacted
    return (contact * (leavers * WORKS * MONTHS * monthly_charge - OFFER)).sum()

# choose the cut off on the TRAINING data, using predictions made on rows the model
# did not train on (out of fold), so the test set stays untouched
oof = cross_val_predict(new_lgb(), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
m_train = df.loc[X_train.index, "MonthlyCharges"].to_numpy()
cuts = np.arange(0.05, 0.80, 0.05)
curve = [profit(oof >= c, y_train.to_numpy(), m_train) for c in cuts]
best = cuts[int(np.argmax(curve))]
print("cut off   contacted   profit on training data (out of fold)")
for c, v in zip(cuts, curve):
    print(f"  {c:.2f}      {(oof >= c).sum():5d}     {v:10,.0f}"
          + ("   <- best" if c == best else ""))


# ---- c09: Profit on the test set for each rule.
leave = y_test.to_numpy()
rows = [("contact nobody", np.zeros(len(leave), bool)),
        ("contact everybody", np.ones(len(leave), bool)),
        ("cut off 0.5 (the default)", p_lgb >= 0.5),
        (f"cut off {best:.2f} (chosen by cost)", p_lgb >= best)]
# a sharper rule: contact a customer when the expected gain is above the offer cost
expected_gain = p_lgb * WORKS * MONTHS * monthly
rows.append(("expected gain above offer", expected_gain > OFFER))
for name, contact in rows:
    caught = leave[contact].sum()
    print(f"{name:34s} contacted {contact.sum():5d}  leavers reached {caught:4d}  "
          f"profit {profit(contact, leave, monthly):9,.0f}")


# ---- c09b: Bootstrap the gain, and test the success rate assumption.
# is the gain over the default cut off real, or luck? resample the test customers
rng = np.random.RandomState(1)
def profit_of(contact, idx):
    return profit(contact[idx], leave[idx], monthly[idx])
diffs = []
for _ in range(1000):
    idx = rng.randint(0, len(leave), len(leave))
    diffs.append(profit_of(expected_gain > OFFER, idx) - profit_of(p_lgb >= 0.5, idx))
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"expected gain rule minus default cut off: mean {np.mean(diffs):,.0f}, "
      f"95% range {lo:,.0f} to {hi:,.0f}")

# the offer's success rate is a guess: what if it is wrong?
print("\nassumed success rate   customers listed   profit if the true rate is 25%")
for assumed in [0.10, 0.25, 0.40]:
    listed = p_lgb * assumed * MONTHS * monthly > OFFER
    print(f"        {assumed:.0%}               {listed.sum():5d}"
          f"              {profit(listed, leave, monthly):9,.0f}")


# ---- c10: Calibration.
# can the predicted number be read as a probability?
bins = pd.cut(p_lgb, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
cal = pd.DataFrame({"p": p_lgb, "left": leave}).groupby(bins, observed=True).agg(
    customers=("left", "size"), said=("p", "mean"), actual=("left", "mean"))
print(cal.round(3).to_string())


# ---- c11: SHAP: global importance.
import shap

explainer = shap.TreeExplainer(lgb_model)
sv = explainer.shap_values(X_test)                   # one row per customer, in log odds
sv = sv[1] if isinstance(sv, list) else sv           # some versions return two arrays
base = float(np.ravel(explainer.expected_value)[-1])
shap_df = pd.DataFrame(sv, columns=X_test.columns, index=X_test.index)
mean_abs = shap_df.abs().mean().sort_values(ascending=False)
print(f"base value (the average customer): {base:.3f} log odds = "
      f"{1 / (1 + np.exp(-base)):.1%} chance")
print()
print("average size of each column's push (log odds):")
print(mean_abs.head(10).round(3).to_string())


# ---- c12: SHAP: one customer.
# one customer: the most at risk customer who is on a month to month contract
who = X_test.index[np.argmax(p_lgb)]
row = X_test.loc[[who]]
push = shap_df.loc[who].sort_values(key=abs, ascending=False)
print(f"customer {df.customerID[who]}: predicted chance of leaving {p_lgb[X_test.index.get_loc(who)]:.1%}"
      f", really left: {bool(y_test.loc[who])}")
print(f"starting point {base:+.2f}")
for col in push.index[:6]:
    print(f"  {col:18s} = {str(row[col].iloc[0]):16s} pushes {push[col]:+.2f}")
print(f"  all other columns together          {push.iloc[6:].sum():+.2f}")
total = base + push.sum()
print(f"sum {total:+.2f} log odds -> {1 / (1 + np.exp(-total)):.1%}")


# ---- c13: SHAP: tenure and contract.
# how does tenure push, and does it depend on the contract?
t = X_test.tenure.to_numpy()
bands = pd.cut(X_test.tenure, [-1, 6, 12, 24, 48, 72])
table = (shap_df.tenure.groupby([bands, X_test.Contract], observed=True)
         .mean().unstack().round(2))
print("average push of tenure (log odds), by tenure band and contract:")
print(table.to_string())
print()
print("average push of the contract itself:")
print(shap_df.Contract.groupby(X_test.Contract, observed=True).mean().round(2).to_string())


# ---- c14: The retention list.
# the retention list: who to contact, in order of expected gain, and why
test = df.loc[X_test.index, ["customerID", "Contract", "tenure", "MonthlyCharges"]].copy()
test["risk"] = p_lgb
test["expected_gain"] = expected_gain - OFFER
reasons = []
for i in X_test.index:                               # the three biggest reasons each
    top = shap_df.loc[i].sort_values(ascending=False).head(3).index
    reasons.append(", ".join(f"{c}={X_test.loc[i, c]}" for c in top))
test["why"] = reasons
call = test[expected_gain > OFFER].sort_values("expected_gain", ascending=False)
call.to_csv("retention_list.csv", index=False)
print(f"{len(call)} customers on the list out of {len(test)}")
print(call.head(5).round(2).to_string(index=False))
print()
print(f"average risk on the list {call.risk.mean():.0%}, "
      f"average monthly charge {call.MonthlyCharges.mean():.2f}")


# ---- c15: Fairness check.
# are some groups treated differently? who gets contacted, who is really leaving
test["gender"] = df.loc[X_test.index, "gender"]
test["senior"] = df.loc[X_test.index, "SeniorCitizen"].map({0: "no", 1: "yes"})
test["listed"] = expected_gain > OFFER
test["left"] = leave
for col in ["gender", "senior"]:
    g = test.groupby(col).agg(customers=("left", "size"), on_list=("listed", "mean"),
                              really_left=("left", "mean"))
    print(g.round(3).to_string(), "\n")

# does the model need the sensitive columns?
keep = [c for c in X_train.columns if c not in ("gender", "SeniorCitizen")]
slim = new_lgb().fit(X_train[keep], y_train)
print(f"AUC with all columns {roc_auc_score(y_test, p_lgb):.3f}, "
      f"without gender and senior citizen "
      f"{roc_auc_score(y_test, slim.predict_proba(X_test[keep])[:, 1]):.3f}")


# ---- c16: Final model and an explain function.
import joblib

# a final model on all customers, plus a function that explains one customer
final = new_lgb().fit(X, y)
joblib.dump(final, "churn_model.joblib")
final_explainer = shap.TreeExplainer(final)

def explain_customer(customer):
    # customer: a dict with the 19 columns. Returns the risk and the main reasons.
    row = pd.DataFrame([customer])[X.columns]
    for c in CATS:
        row[c] = pd.Categorical(row[c], categories=X[c].cat.categories)
    p = float(final.predict_proba(row)[0, 1])
    values = final_explainer.shap_values(row)
    values = values[1] if isinstance(values, list) else values
    s = pd.Series(values[0], index=X.columns)          # push of each column, log odds
    top = s.sort_values(key=abs, ascending=False).head(3)
    return p, [(c, customer[c], round(float(v), 2)) for c, v in top.items()]

sample = df.drop(columns=["customerID", "Churn", "churned"]).iloc[3].to_dict()
print("customer:", {k: sample[k] for k in ["Contract", "tenure", "MonthlyCharges",
                                           "InternetService", "PaymentMethod"]})
risk, why = explain_customer(sample)
print(f"risk {risk:.1%}")
for col, value, shift in why:
    print(f"  {col} = {value}: {shift:+.2f}")

