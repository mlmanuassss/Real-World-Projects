# ---- c01 ----
import os, re, json, time, random, pickle, subprocess, shutil, sys
from collections import Counter
import numpy as np, pandas as pd, duckdb

# raw data: the CFPB consumer complaints, as in Project 7 (download shown there)
RAW = "cfpb/consumer_complaints.csv"
raw = pd.read_csv(RAW, low_memory=False)
raw["month"] = pd.to_datetime(raw.date_received, errors="coerce").dt.strftime("%Y-%m")
KEEP = ["complaint_id", "date_received", "product", "issue", "company", "state",
        "consumer_complaint_narrative"]
told = raw[raw.consumer_complaint_narrative.notna()][KEEP + ["month"]]
print(f"{len(raw):,} complaints in the file, {len(told):,} with a narrative")

# the source system hands us one file per month, like a nightly export
os.makedirs("drops", exist_ok=True)
for m, part in told.groupby("month"):
    part[KEEP].to_csv(f"drops/complaints_{m}.csv", index=False)
files = sorted(os.listdir("drops"))
print(f"{len(files)} monthly files:", files[0], "...", files[-1])
print(pd.read_csv("drops/" + files[3]).head(2).to_string(max_colwidth=40))

# ---- c02 ----
# the pipeline: checks, cleaning, and an idempotent load, in one module
open("pipeline.py", "w").write('''
import re, time, json
import numpy as np, pandas as pd

COLS = ["complaint_id", "date_received", "product", "issue", "company", "state",
        "consumer_complaint_narrative"]
PRODUCTS = {"Debt collection", "Mortgage", "Credit reporting", "Credit card",
            "Bank account or service", "Consumer Loan", "Student loan",
            "Prepaid card", "Payday loan", "Money transfers",
            "Other financial service"}

def check(name, ok, detail, level="error"):
    return {"check": name, "ok": bool(ok), "detail": detail, "level": level}

def check_raw(df, history):
    """history: dict with median rows, usual product shares, usual text length."""
    out = [check("columns present", set(COLS) <= set(df.columns),
                 "missing: " + str(sorted(set(COLS) - set(df.columns))))]
    if not out[0]["ok"]:
        return out                       # nothing else can be checked
    out.append(check("not empty", len(df) > 0, f"{len(df)} rows"))
    out.append(check("ids unique", df.complaint_id.is_unique,
                     f"{int(df.complaint_id.duplicated().sum())} repeated ids"))
    text = df.consumer_complaint_narrative
    out.append(check("narratives present", text.isna().mean() < 0.05,
                     f"{text.isna().mean():.1%} empty"))
    out.append(check("products known", df["product"].isin(PRODUCTS).mean() > 0.99,
                     f"{(~df['product'].isin(PRODUCTS)).mean():.1%} unknown"))
    if history:
        lo, hi = 0.4 * history["rows"], 2.5 * history["rows"]
        out.append(check("row count near usual", lo <= len(df) <= hi,
                         f"{len(df)} rows, usual {history['rows']:.0f}"))
        med = text.dropna().astype(str).str.len().median()
        out.append(check("text length near usual",
                         0.6 * history["length"] <= (med if med == med else 0)
                         <= 1.6 * history["length"],
                         f"median {med:.0f} characters, usual {history['length']:.0f}"))
        share = df["product"].value_counts(normalize=True)
        usual = pd.Series(history["shares"])
        tv = 0.5 * share.reindex(usual.index.union(share.index)).fillna(0).sub(
            usual.reindex(usual.index.union(share.index)).fillna(0)).abs().sum()
        out.append(check("product mix near usual", tv < 0.15,
                         f"distance {tv:.3f} from the usual mix"))
    return out

def transform(df):
    """returns (clean, rejected). Every rejected row gets a reason."""
    df = df.copy()
    df["text"] = (df.consumer_complaint_narrative.fillna("").str.replace(
        r"\\s+", " ", regex=True).str.strip())
    df["date"] = pd.to_datetime(df.date_received, errors="coerce")
    reason = pd.Series("", index=df.index)
    reason[df.text.str.len() < 20] = "no real narrative"
    reason[df.date.isna()] = "bad date"
    reason[~df["product"].isin(PRODUCTS)] = "unknown product"
    reason[df["product"] == "Other financial service"] = "class too small"
    reason[(reason == "") & df.text.duplicated()] = "same text twice"
    reason[(reason == "") & df.complaint_id.duplicated()] = "same id twice"
    rejected = df[reason != ""].assign(reason=reason[reason != ""])
    clean = df[reason == ""][["complaint_id", "date", "product", "issue", "company",
                              "state", "text"]]
    return clean.reset_index(drop=True), rejected

def load(con, clean):
    """upsert by complaint id inside one transaction: safe to run twice."""
    con.register("incoming", clean)
    con.execute("BEGIN")
    try:
        before = con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0]
        con.execute("DELETE FROM complaints WHERE complaint_id IN "
                    "(SELECT complaint_id FROM incoming)")
        con.execute("INSERT INTO complaints SELECT * FROM incoming")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    after = con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0]
    con.unregister("incoming")
    return after - before
''')
import importlib, pipeline
importlib.reload(pipeline)
from pipeline import check_raw, transform, load
d = pd.read_csv("drops/complaints_2015-06.csv")
for c in check_raw(d, None):
    print(f"{'pass' if c['ok'] else 'FAIL':5s} {c['check']:22s} {c['detail']}")
clean, rej = transform(d)
print(f"\n{len(d)} rows in, {len(clean)} clean, {len(rej)} rejected")
print(rej.reason.value_counts().to_string())

# ---- c03 ----
# the database, the run log, and the orchestration of one monthly run
DB = "warehouse.duckdb"
if os.path.exists(DB):
    os.remove(DB)
con = duckdb.connect(DB)
con.execute("""CREATE TABLE complaints (complaint_id BIGINT PRIMARY KEY, date TIMESTAMP,
               product VARCHAR, issue VARCHAR, company VARCHAR, state VARCHAR,
               text VARCHAR)""")
con.execute("""CREATE TABLE runs (month VARCHAR, status VARCHAR, rows_in INT, clean INT,
               rejected INT, net_new INT, failed VARCHAR, secs DOUBLE, text_len DOUBLE,
               shares VARCHAR, agree DOUBLE)""")

def history():
    r = con.execute("SELECT rows_in, text_len, shares, agree FROM runs "
                    "WHERE status = 'loaded' ORDER BY month DESC LIMIT 6").fetchall()
    if len(r) < 3:
        return None
    shares = pd.DataFrame([json.loads(x[2]) for x in r]).mean().to_dict()
    agree = [x[3] for x in r if x[3] is not None]
    return {"rows": float(np.median([x[0] for x in r])),
            "length": float(np.median([x[1] for x in r])), "shares": shares,
            "agree": float(np.median(agree)) if agree else None}

def gate_checks(df, champion=None):
    checks = check_raw(df, history())
    agree = None
    if champion is not None and not any(not c["ok"] for c in checks):
        guess = champion.predict(df.consumer_complaint_narrative.fillna(""))
        agree = float((guess == df["product"]).mean())
        usual = history()["agree"] if history() else None
        if usual is not None:
            checks.append({"check": "labels agree with the model", "level": "error",
                           "ok": agree > usual - 0.15,
                           "detail": f"{agree:.1%} agree, usual {usual:.1%}"})
    return checks, agree

def run_month(path, month, champion=None, df=None):
    t0 = time.time()
    df = pd.read_csv(path) if df is None else df
    checks, agree = gate_checks(df, champion)
    failed = [c for c in checks if not c["ok"]]
    if failed:
        con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [month, "blocked", len(df), 0, 0, 0,
                     "; ".join(c["check"] for c in failed), time.time() - t0,
                     None, "{}", agree])
        return {"status": "blocked", "failed": failed, "checks": checks}
    clean, rej = transform(df)
    net = load(con, clean)
    shares = df["product"].value_counts(normalize=True).round(4).to_dict()
    con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [month, "loaded", len(df), len(clean), len(rej), net, "",
                 time.time() - t0, float(df.consumer_complaint_narrative.astype(str)
                 .str.len().median()), json.dumps(shares), agree])
    return {"status": "loaded", "net_new": net, "rejected": len(rej), "checks": checks}

for f in files[:10]:                       # backfill: March to December 2015
    month = f[len("complaints_"):-4]
    run_month("drops/" + f, month)
log = con.execute("SELECT month, status, rows_in, clean, rejected, net_new, "
                  "round(secs, 1) FROM runs ORDER BY month").df()
print(log.to_string(index=False))
n = con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0]
print(f"\nwarehouse holds {n:,} complaints")

# ---- c04 ----
# the model stage: train a candidate, compare with the champion, promote if sound
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

def fit(texts, labels):
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=80000,
                                      sublinear_tf=True), LinearSVC(C=0.5))
    return m.fit(texts, labels)

def split_newest():
    """train rows = everything except 30% of the newest month, which is kept back"""
    df = con.execute("SELECT * FROM complaints").df()
    newest = df.date.dt.to_period("M").max()
    in_new = df.date.dt.to_period("M") == newest
    rng = np.random.RandomState(0)
    hold = in_new & (rng.rand(len(df)) < 0.3)
    return df[~hold], df[hold]

train_df, hold_df = split_newest()
t0 = time.time()
v1 = fit(train_df.text, train_df["product"])
acc = (v1.predict(hold_df.text) == hold_df["product"]).mean()
print(f"trained on {len(train_df):,} complaints in {time.time() - t0:.0f} s")
print(f"champion v1 on the held back {len(hold_df)}: accuracy {acc:.1%}")
MODELS = [{"version": 1, "through": "2015-12", "holdout_acc": float(acc)}]
champion = v1

def retrain_and_gate(champion, version, through, tolerance=0.01):
    tr, ho = split_newest()
    cand = fit(tr.text, tr["product"])
    a_new = float((cand.predict(ho.text) == ho["product"]).mean())
    a_old = float((champion.predict(ho.text) == ho["product"]).mean())
    ok = a_new >= a_old - tolerance
    MODELS.append({"version": version, "through": through, "holdout_acc": a_new,
                   "promoted": ok})
    print(f"candidate v{version}: {a_new:.1%} vs champion {a_old:.1%} on {len(ho)} "
          f"held back -> {'promote' if ok else 'keep the old one'}")
    return cand if ok else champion

# ---- c05 ----
# the retrieval stage: "find similar past complaints", an index that grows with the data
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

class Index:
    def __init__(self, docs):
        self.vec = TfidfVectorizer(min_df=3, max_features=60000, sublinear_tf=True,
                                   stop_words="english")
        self.X = self.vec.fit_transform(docs.text)
        self.meta = docs[["complaint_id", "product", "issue", "date"]].reset_index(
            drop=True)

    def add(self, docs):                       # only documents it has not seen
        new = docs[~docs.complaint_id.isin(self.meta.complaint_id)]
        self.X = sp.vstack([self.X, self.vec.transform(new.text)]).tocsr()
        self.meta = pd.concat([self.meta, new[self.meta.columns]], ignore_index=True)
        return len(new)

    def search(self, text, k=5):
        sims = (self.vec.transform([text]) @ self.X.T).toarray()[0]
        top = np.argsort(-sims)[:k]
        return self.meta.iloc[top].assign(score=sims[top])

# the "future": March and April 2016 are never loaded into the warehouse
fut = pd.concat([transform(pd.read_csv(f"drops/complaints_{m}.csv"))[0]
                 for m in ["2016-03", "2016-04"]], ignore_index=True)
queries = fut.sample(400, random_state=1)

def evaluate(index):
    same_p, same_i = [], []
    for _, q in queries.iterrows():
        hit = index.search(q.text, 5)
        same_p.append((hit["product"] == q["product"]).mean())
        same_i.append((hit["issue"] == q.issue).mean())
    return np.mean(same_p), np.mean(same_i)

t0 = time.time()
docs = con.execute("SELECT * FROM complaints").df()
index = Index(docs)
print(f"index of {index.X.shape[0]:,} complaints built in {time.time() - t0:.0f} s")
p, i = evaluate(index)
rand_p = np.mean([(docs["product"].sample(5, random_state=k) == q["product"]).mean()
                  for k, (_, q) in enumerate(queries.iterrows())])
rand_i = np.mean([(docs["issue"].sample(5, random_state=k) == q.issue).mean()
                  for k, (_, q) in enumerate(queries.iterrows())])
print(f"{len(queries)} complaints from the future used as queries")
print(f"top 5 with the same product: index {p:.1%}   random {rand_p:.1%}")
print(f"top 5 with the same issue  : index {i:.1%}   random {rand_i:.1%}")

# ---- c06 ----
# January 2016 arrives: load, retrain, gate, grow the index
res = run_month("drops/complaints_2016-01.csv", "2016-01", champion)
for c in res["checks"]:
    print(f"{'pass' if c['ok'] else 'FAIL':5s} {c['check']:26s} {c['detail']}")
print(f"-> {res['status']}, {res['net_new']} new complaints, "
      f"{res['rejected']} rejected\n")
stale_index = Index(docs)                     # a copy that we will leave to go stale
champion = retrain_and_gate(champion, 2, "2016-01")
added = index.add(con.execute("SELECT * FROM complaints").df())
print(f"index grew by {added:,} complaints, now {index.X.shape[0]:,}")

# ---- c07 ----
# February arrives broken in seven different ways. Which gate stops each one?
feb = pd.read_csv("drops/complaints_2016-02.csv")
jan = pd.read_csv("drops/complaints_2016-01.csv")
def shuffled(share):
    d = feb.copy()
    pick = d.sample(frac=share, random_state=0).index
    mixed = d.loc[pick, "product"].sample(frac=1, random_state=1).values
    d.loc[pick, "product"] = mixed
    return d
variants = {
    "clean file": feb,
    "column renamed": feb.rename(columns={"product": "Product"}),
    "30% of labels shuffled": shuffled(0.3),
    "all labels shuffled": shuffled(1.0),
    "text cut to 40 characters": feb.assign(
        consumer_complaint_narrative=feb.consumer_complaint_narrative.str[:40]),
    "narrative column empty": feb.assign(consumer_complaint_narrative=np.nan),
    "only 30% of the rows": feb.sample(frac=0.3, random_state=0),
}
caught = {}
for name, df in variants.items():
    checks, agree = gate_checks(df, champion)
    bad = [c for c in checks if not c["ok"]]
    caught[name] = bad
    verdict = "BLOCKED by " + "; ".join(c["check"] for c in bad) if bad else "passes"
    print(f"{name:27s} {verdict}")

# ---- c08 ----
# what would each bad file have cost if the gate had let it in? (trained, not loaded)
tr, ho = split_newest()
def accuracy_if_loaded(df):
    extra = transform(df)[0] if "product" in df.columns else df.iloc[0:0]
    train = pd.concat([tr, extra], ignore_index=True)
    m = fit(train.text, train["product"])
    return float((m.predict(fut.text) == fut["product"]).mean()), len(extra)

print(f"accuracy on {len(fut):,} complaints from March and April, "
      f"trained on the warehouse plus the file:")
effects = {}
for name in ["clean file", "30% of labels shuffled", "all labels shuffled",
             "text cut to 40 characters", "narrative column empty"]:
    acc, n = accuracy_if_loaded(variants[name])
    effects[name] = acc
    print(f"  {name:27s} {acc:.1%}   ({n:,} rows added by the pipeline)")

# one bad month is small next to 57,000 good rows. What if it goes on for months?
noisy = tr.copy()
recent = noisy.date >= "2015-11-01"
noisy.loc[recent, "product"] = noisy.loc[recent, "product"].sample(
    frac=1, random_state=2).values
m = fit(noisy.text, noisy["product"])
acc = float((m.predict(fut.text) == fut["product"]).mean())
print(f"  {'3 months with shuffled labels':27s} {acc:.1%}   "
      f"({int(recent.sum()):,} of {len(noisy):,} training rows have wrong labels)")

# ---- c09 ----
# February is fixed and loaded. Then the final test: models against the future.
res = run_month("drops/complaints_2016-02.csv", "2016-02", champion)
print(f"February: {res['status']}, {res['net_new']} new, {res['rejected']} rejected, "
      f"{sum(c['ok'] for c in res['checks'])} of {len(res['checks'])} checks passed")
champion = retrain_and_gate(champion, 3, "2016-02")
index.add(con.execute("SELECT * FROM complaints").df())

def acc_on_future(m):
    return (m.predict(fut.text) == fut["product"]).values.astype(float)
a1, a3 = acc_on_future(v1), acc_on_future(champion)
rng = np.random.RandomState(0)
d = [a3[i].mean() - a1[i].mean() for i in (rng.randint(0, len(fut), len(fut))
                                           for _ in range(1000))]
print(f"\nmarch and april ({len(fut):,} complaints):")
print(f"  v1, trained once on 2015 data     : {a1.mean():.1%}")
print(f"  champion, retrained each month    : {a3.mean():.1%}")
print(f"  difference {a3.mean() - a1.mean():+.1%} "
      f"(95% range {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%})")

p_stale, i_stale = evaluate(stale_index)
p_fresh, i_fresh = evaluate(index)
rebuilt = Index(con.execute("SELECT * FROM complaints").df())
p_new, i_new = evaluate(rebuilt)
print("\nsimilar complaints in the top 5 (same product / same issue):")
print(f"  index left at December       : {p_stale:.1%} / {i_stale:.1%}")
print(f"  index grown with the data    : {p_fresh:.1%} / {i_fresh:.1%}")
print(f"  index rebuilt from scratch   : {p_new:.1%} / {i_new:.1%}")

# ---- c10 ----
# safe to run twice: send January again, and send a corrected record
before = con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0]
again = run_month("drops/complaints_2016-01.csv", "2016-01 again", champion)
after = con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0]
print(f"January sent again: {again['status']}, new complaints {again['net_new']}, "
      f"warehouse {before:,} -> {after:,}")
fix = jan.head(3).copy()
fix["product"] = "Mortgage"
def products(ids):
    q = ("SELECT complaint_id, product FROM complaints "
         "WHERE complaint_id IN (SELECT UNNEST(?))")
    return sorted(x[1] for x in con.execute(q, [ids]).fetchall())
print("three records to correct, now :", products(fix.complaint_id.tolist()))
r = run_month(None, "2016-01 fix", champion, df=fix)
print("sent as a normal file         :", r["status"], "-",
      "; ".join(c["check"] for c in r["failed"]))
# a correction file is tiny on purpose, so it takes a short path
# (same cleaning, same load)
load(con, transform(fix)[0])
print("sent through the correction path:", products(fix.complaint_id.tolist()))
load(con, transform(jan.head(3))[0])          # put the real labels back
print("after putting them back       :", products(fix.complaint_id.tolist()))
total = con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0]
print("warehouse still", total, "rows")

# ---- c11 ----
# tests for the pipeline, written to a file and run with pytest
os.makedirs("tests", exist_ok=True)
open("tests/test_pipeline.py", "w").write('''
import duckdb, pandas as pd
from pipeline import check_raw, transform, load, COLS

def frame(n=30, **over):
    d = pd.DataFrame({"complaint_id": range(n), "date_received": "03/01/2016",
                      "product": "Mortgage", "issue": "x", "company": "c",
                      "state": "NY",
                      "consumer_complaint_narrative": [f"a real complaint {i} " * 3
                                                       for i in range(n)]})
    return d.assign(**over)

def test_renamed_column_is_caught():
    bad = check_raw(frame().rename(columns={"product": "Product"}), None)
    assert not bad[0]["ok"]

def test_repeated_text_and_ids_are_removed():
    d = pd.concat([frame(5), frame(5)], ignore_index=True)
    clean, rej = transform(d)
    assert len(clean) == 5 and len(rej) == 5

def test_empty_narrative_is_rejected():
    d = frame(5, consumer_complaint_narrative="")
    clean, rej = transform(d)
    assert len(clean) == 0 and (rej.reason == "no real narrative").all()

def test_load_twice_gives_the_same_table():
    con = duckdb.connect()
    con.execute("CREATE TABLE complaints (complaint_id BIGINT PRIMARY KEY, "
                "date TIMESTAMP, product VARCHAR, issue VARCHAR, company VARCHAR, "
                "state VARCHAR, text VARCHAR)")
    clean, _ = transform(frame(10))
    load(con, clean)
    added = load(con, clean)
    assert added == 0
    assert con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0] == 10
''')
env = {**os.environ, "PYTHONPATH": "."}
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests",
                    "-p", "no:cacheprovider"], capture_output=True, text=True, env=env)
print("\n".join(r.stdout.strip().splitlines()[-6:]))

# ---- c12 ----
# the pipeline as a service: classify a complaint and find similar ones, with provenance
def serve(text):
    latest = con.execute("SELECT MAX(date) FROM complaints").fetchall()[0][0]
    return {"product": str(champion.predict([text])[0]),
            "model_version": max(m["version"] for m in MODELS
                                 if m.get("promoted", True)),
            "data_through": str(latest)[:10], "index_size": int(index.X.shape[0]),
            "similar": index.search(text, 3)[["complaint_id", "product", "issue",
                                              "score"]].round(2).to_dict("records")}
for _, q in fut.sample(2, random_state=5).iterrows():
    out = serve(q.text)
    print("complaint:", q.text[:150].replace("\n", " "))
    print("  truth:", q["product"], "| issue:", q.issue)
    print("  answer:", json.dumps({k: v for k, v in out.items() if k != "similar"}))
    for s in out["similar"]:
        print("   similar:", s)

# ---- c13 ----
# the run log and the model log: what a person on call would look at
print(con.execute("SELECT month, status, rows_in, clean, rejected, net_new, "
                  "round(secs, 1) AS secs FROM runs ORDER BY rowid").df().to_string(
                      index=False))
print()
print(pd.DataFrame(MODELS).round(3).to_string(index=False))
