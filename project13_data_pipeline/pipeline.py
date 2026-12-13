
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
        r"\s+", " ", regex=True).str.strip())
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
