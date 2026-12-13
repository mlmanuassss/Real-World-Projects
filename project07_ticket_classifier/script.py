# ---- c01 ----
import os, time, zipfile, urllib.request, re, collections
import numpy as np, pandas as pd

# Real consumer complaints sent to the US Consumer Financial Protection Bureau,
# with the text the customer wrote and the product it was filed under
DATA = ("https://www.kaggle.com/api/v1/datasets/download/"
        "kaggle/us-consumer-finance-complaints")
# DistilBERT (Apache 2.0), a copy of the original weights that this machine can reach
MODEL = "https://www.kaggle.com/api/v1/datasets/download/abhishek/distilbertbaseuncased"
for name, url, folder in [("complaints.zip", DATA, "cfpb"),
                          ("distil.zip", MODEL, "distil")]:
    if not os.path.exists(name):
        urllib.request.urlretrieve(url, name)
        zipfile.ZipFile(name).extractall(folder)
    size = os.path.getsize(name) / 1e6
    print(f"{name:14s} {size:6.1f} MB  ->", sorted(os.listdir(folder)))


# ---- c02 ----
raw = pd.read_csv("cfpb/consumer_complaints.csv", low_memory=False)
with_words = raw.consumer_complaint_narrative.notna()
print(f"{len(raw):,} complaints in the file, but only {with_words.sum():,} "
      "have the customer's own words")

tickets = raw[raw.consumer_complaint_narrative.notna()].copy()
tickets["text"] = tickets.consumer_complaint_narrative.str.strip()
tickets["date"] = pd.to_datetime(tickets.date_received)
tickets = tickets[tickets["product"] != "Other financial service"]   # only 110, too few
tickets = tickets.drop_duplicates("text")                           # copies of one text
tickets["team"] = tickets["product"]
teams = sorted(tickets.team.unique())
tickets["label"] = tickets.team.map({t: i for i, t in enumerate(teams)})
tickets = tickets[["date", "text", "team", "label"]].reset_index(drop=True)

print(f"{len(tickets):,} tickets, {len(teams)} teams, "
      f"{tickets.date.min():%d %b %Y} to {tickets.date.max():%d %b %Y}")
print(tickets.team.value_counts().to_string())
words = tickets.text.str.split().str.len()
print(f"words per ticket: median {words.median():.0f}, 90th percentile "
      f"{words.quantile(0.9):.0f}, longest {words.max()}")


# ---- c03 ----
# three tickets, in the customer's own words, before any cleaning
for team in ["Debt collection", "Student loan", "Prepaid card"]:
    row = tickets[(tickets.team == team) & (tickets.text.str.len() < 300)].iloc[3]
    print(f"Team: {team}\n{row.text}\n")
print("XXXX marks a name or detail the bureau removed; "
      f"{(tickets.text.str.contains('XXXX')).mean():.0%} of tickets contain it")

# the tokeniser (Section 7.5) chops XXXX into pieces, so we replace each run of them
from transformers import DistilBertTokenizerFast
tok = DistilBertTokenizerFast("distil/vocab.txt", do_lower_case=True)
sample = "I owe XXXX XXXX XXXX on XX/XX/2015"
print(tok.tokenize(sample))
def tidy(text):
    text = re.sub(r"(?:XXXX\s*)+", "redacted ", text)
    return re.sub(r"XX/XX/(\d{4})", r"date \1", text).strip()
print(tok.tokenize(tidy(sample)))
tickets["text"] = tickets.text.map(tidy)


# ---- c04 ----
# split by time: learn from 2015, choose settings in January 2016, test on the rest
pool = tickets[tickets.date < "2016-01-01"]
valid = tickets[(tickets.date >= "2016-01-01") & (tickets.date < "2016-02-01")]
later = tickets[tickets.date >= "2016-02-01"]
test = later.sample(2500, random_state=7)          # a test set sized for a CPU
print(f"train pool {len(pool):,} (to 31 Dec 2015), "
      f"valid {len(valid):,} (January 2016), "
      f"test {len(test):,} drawn from {len(later):,} (February to April 2016)")
share = tickets.team.value_counts(normalize=True)
print(f"always answering '{share.index[0]}' would be right "
      f"{share.iloc[0]:.1%} of the time")

# the training set for the language models: 6,000 tickets, the same mix as the pool
train = pool.groupby("team", group_keys=False).apply(
    lambda g: g.sample(round(6000 * len(g) / len(pool)), random_state=7))
valid_small = valid.sample(1000, random_state=7)
print(f"small training set {len(train):,}, small valid set {len(valid_small):,}")


# ---- c05 ----
# the first baseline: count words, then fit a linear model (Book 4)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def fit_tfidf(frame):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                          max_features=200000)
    X = vec.fit_transform(frame.text)
    clf = LogisticRegression(C=10, max_iter=300).fit(X, frame.label)
    return vec, clf

def score(pred, frame):
    return (accuracy_score(frame.label, pred),
            f1_score(frame.label, pred, average="macro"))

t0 = time.time()
vec_small, clf_small = fit_tfidf(train)
print(f"6,000 tickets: fitted in {time.time() - t0:.0f} s")
t0 = time.time()
vec_full, clf_full = fit_tfidf(pool)
print(f"{len(pool):,} tickets: fitted in {time.time() - t0:.0f} s")
print("                      valid (Jan 2016, 1000)       accuracy   macro F1")
for name, v, c in [("TF-IDF, 6,000 tickets", vec_small, clf_small),
                   ("TF-IDF, all of 2015  ", vec_full, clf_full)]:
    acc, f1 = score(c.predict(v.transform(valid_small.text)), valid_small)
    print(f"  {name}                    {acc:8.1%}   {f1:8.3f}")


# ---- c06 ----
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import DistilBertModel
torch.set_num_threads(4)

text = "I never got the loan paperwork, and the servicer keeps charging late fees."
pieces = tok.tokenize(text)
print("pieces:", pieces)
print(f"{len(text.split())} words became {len(pieces)} pieces; "
      "a piece starting with ## continues the word before it")
ids = tok(list(train.text.iloc[:1000]), truncation=False)["input_ids"]
lengths = np.array([len(x) for x in ids])
print(f"tokens per ticket: median {np.median(lengths):.0f}, 90th percentile "
      f"{np.percentile(lengths, 90):.0f}, share over 128: "
      f"{(lengths > 128).mean():.0%}, "
      f"over 256: {(lengths > 256).mean():.0%}")

base = DistilBertModel.from_pretrained("distil")
weights = sum(p.numel() for p in base.parameters()) / 1e6
print(f"DistilBERT: {weights:.0f} million weights, "
      f"6 layers, vocabulary of {tok.vocab_size:,} pieces")


# ---- c07 ----
# use DistilBERT as a fixed reader: one vector per ticket, then the same linear model
MAXLEN = 128                                   # tokens kept per ticket (the first 128)
base.eval()

def embed(texts, batch=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(list(texts[i:i + batch]), truncation=True, max_length=MAXLEN,
                      padding=True, return_tensors="pt")
            h = base(**enc).last_hidden_state                  # (batch, tokens, 768)
            m = enc["attention_mask"].unsqueeze(-1).float()
            avg = (h * m).sum(1) / m.sum(1)            # average over real tokens
            out.append(avg.numpy())
    return np.concatenate(out)

t0 = time.time()
E_train, E_valid, E_test = (embed(f.text.tolist()) for f in (train, valid_small, test))
print(f"embedded {len(train) + len(valid_small) + len(test):,} tickets in "
      f"{time.time() - t0:.0f} s, one vector of {E_train.shape[1]} numbers")
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(E_train)
frozen = LogisticRegression(C=0.1, max_iter=500)
frozen.fit(scaler.transform(E_train), train.label)
acc, f1 = score(frozen.predict(scaler.transform(E_valid)), valid_small)
print(f"frozen DistilBERT + logistic regression, valid: "
      f"accuracy {acc:.1%}, macro F1 {f1:.3f}")


# ---- c08 ----
# fine tuning: train all of DistilBERT, with a small classifier on top
class TicketModel(nn.Module):
    def __init__(self, body, n_teams):
        super().__init__()
        self.body = body
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(768, n_teams)

    def forward(self, **enc):
        first = self.body(**enc).last_hidden_state[:, 0]       # the first token, [CLS]
        return self.out(self.drop(first))

def predict_probs(model, texts, batch=64):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(list(texts[i:i + batch]), truncation=True, max_length=MAXLEN,
                      padding=True, return_tensors="pt")
            out.append(F.softmax(model(**enc), 1).numpy())
    return np.concatenate(out)

torch.manual_seed(0)
model = TicketModel(DistilBertModel.from_pretrained("distil"), len(teams))
EPOCHS, BATCH = 2, 16
steps = EPOCHS * int(np.ceil(len(train) / BATCH))
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
# warm up for 10% of the steps, then let the rate fall to zero
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / (0.1 * steps), (steps - s) / (0.9 * steps)))
texts, labels = train.text.tolist(), torch.tensor(train.label.to_numpy())
t0 = time.time()
for epoch in range(EPOCHS):
    model.train()
    order = np.random.RandomState(epoch).permutation(len(train))
    for b in range(0, len(order), BATCH):
        j = order[b:b + BATCH]
        enc = tok([texts[i] for i in j], truncation=True, max_length=MAXLEN,
                  padding=True, return_tensors="pt")
        loss = F.cross_entropy(model(**enc), labels[j])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    pv = predict_probs(model, valid_small.text.tolist())
    acc, f1 = score(pv.argmax(1), valid_small)
    print(f"epoch {epoch + 1}: {time.time() - t0:4.0f} s, loss {loss.item():.2f}, "
          f"valid accuracy {acc:.1%}, macro F1 {f1:.3f}")
torch.save(model.state_dict(), "tickets_distilbert.pt")


# ---- c09 ----
# the final exam: 2,500 tickets from February to April 2016, never seen before
t0 = time.time()
p_bert = predict_probs(model, test.text.tolist())
print(f"scored {len(test):,} test tickets in {time.time() - t0:.0f} s")
preds = {
    "always the biggest team": np.full(len(test),
                                       tickets.label.value_counts().index[0]),
    "TF-IDF, 6,000 tickets": clf_small.predict(vec_small.transform(test.text)),
    "TF-IDF, all of 2015": clf_full.predict(vec_full.transform(test.text)),
    "frozen DistilBERT, 6,000": frozen.predict(scaler.transform(E_test)),
    "fine tuned DistilBERT, 6,000": p_bert.argmax(1),
}
y_test = test.label.to_numpy()
print("model                           accuracy   macro F1")
board = {}
for name, p in preds.items():
    acc, f1 = score(p, test)
    board[name] = (acc, f1)
    print(f"{name:30s}  {acc:7.1%}    {f1:7.3f}")

rng = np.random.RandomState(0)
def gap(a, b, n=2000):
    # 95% range of (accuracy of a minus accuracy of b), resampling the tickets
    ok_a, ok_b = preds[a] == y_test, preds[b] == y_test
    d = []
    for _ in range(n):
        i = rng.randint(0, len(y_test), len(y_test))
        d.append(ok_a[i].mean() - ok_b[i].mean())
    return ok_a.mean() - ok_b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)
print()
for a, b in [("fine tuned DistilBERT, 6,000", "TF-IDF, 6,000 tickets"),
             ("fine tuned DistilBERT, 6,000", "TF-IDF, all of 2015")]:
    g, lo, hi = gap(a, b)
    print(f"accuracy gap, {a}\n   minus {b}: "
          f"{g:+.1%} (95% range {lo:+.1%} to {hi:+.1%})")


# ---- c10 ----
# where do the tickets go wrong? compare the two best models team by team
from sklearn.metrics import recall_score
best_tf, best_bert = preds["TF-IDF, all of 2015"], preds["fine tuned DistilBERT, 6,000"]
every = range(len(teams))
rec_tf = recall_score(y_test, best_tf, average=None, labels=every)
rec_bert = recall_score(y_test, best_bert, average=None, labels=every)
counts = np.bincount(y_test, minlength=len(teams))
print("team                         tickets   TF-IDF (all 2015)   DistilBERT (6,000)")
for i in np.argsort(-counts):
    print(f"  {teams[i]:26s} {counts[i]:7d}   {rec_tf[i]:12.0%}   {rec_bert[i]:17.0%}")
print()
print("most common mistakes of DistilBERT (true team -> sent to):")
bad = best_bert != y_test
wrong = pd.Series(list(zip(y_test[bad], best_bert[bad])))
for (a, b), n in wrong.value_counts().head(6).items():
    print(f"  {n:3d}  {teams[a]} -> {teams[b]}")


# ---- c11 ----
# trap 1: a random split flatters the model
rand_all = tickets.sample(frac=1, random_state=3)
r_train, r_test = rand_all.iloc[:6000], rand_all.iloc[6000:8500]
v_r, c_r = fit_tfidf(r_train)
acc_r, f1_r = score(c_r.predict(v_r.transform(r_test.text)), r_test)
acc_t, f1_t = board["TF-IDF, 6,000 tickets"]
print("same model, same 6,000 training tickets, tested on 2,500 other tickets")
print(f"  random split over all dates : accuracy {acc_r:.1%}, macro F1 {f1_r:.3f}")
print(f"  split by time (February on) : accuracy {acc_t:.1%}, macro F1 {f1_t:.3f}")

# trap 2: the model only reads the first 128 tokens
ids = tok(test.text.tolist(), truncation=False)["input_ids"]
tok_len = np.array([len(x) for x in ids])
bands = [("up to 128 tokens (read in full)", tok_len <= 128),
         ("129 to 256 tokens", (tok_len > 128) & (tok_len <= 256)),
         ("over 256 tokens", tok_len > 256)]
print()
print("accuracy by ticket length          tickets   TF-IDF (all 2015)   DistilBERT")
for name, m in bands:
    a_tf = (best_tf[m] == y_test[m]).mean()
    a_bert = (best_bert[m] == y_test[m]).mean()
    print(f"  {name:32s} {m.sum():5d}   {a_tf:12.1%}   {a_bert:12.1%}")


# ---- c12 ----
# the cost side: size and the time to route one ticket, on this CPU
import pickle
one = test.text.iloc[0]
t0 = time.time()
for _ in range(200):
    clf_full.predict(vec_full.transform([one]))
ms_tf = (time.time() - t0) / 200 * 1000
t0 = time.time()
for _ in range(20):
    predict_probs(model, [one])
ms_bert = (time.time() - t0) / 20 * 1000
size_tf = len(pickle.dumps((vec_full, clf_full))) / 1e6
size_bert = os.path.getsize("tickets_distilbert.pt") / 1e6
print("                    size on disk    time for one ticket")
print(f"TF-IDF (all 2015)   {size_tf:8.0f} MB   {ms_tf:12.1f} ms")
print(f"DistilBERT          {size_bert:8.0f} MB   {ms_bert:12.1f} ms")


# ---- c13 ----
# when to let a person decide: send the ticket to a human below a confidence limit
conf = p_bert.max(1)
ok = p_bert.argmax(1) == y_test
print("limit   routed by model   accuracy of those   left for a person")
for t in [0.0, 0.5, 0.7, 0.9, 0.95]:
    keep = conf >= t
    print(f"{t:5.2f}   {keep.mean():11.1%}   {ok[keep].mean():18.1%}"
          f"   {(~keep).sum():14d}")
bins = pd.cut(conf, [0, 0.5, 0.7, 0.9, 1.0])
cal = pd.DataFrame({"conf": conf, "ok": ok}).groupby(bins, observed=True).agg(
    tickets=("ok", "size"), said=("conf", "mean"), right=("ok", "mean"))
print()
print(cal.round(3).to_string())


# ---- c14 ----
# the demo: a ticket in, a team and a confidence out
def route(text, limit=0.7):
    p = predict_probs(model, [tidy(text)])[0]
    top = np.argsort(-p)[:3]
    answer = teams[top[0]] if p[top[0]] >= limit else "ask a person"
    return answer, [(teams[i], round(float(p[i]), 3)) for i in top]

examples = [
    "A debt collector keeps calling my work phone about a bill that is not mine.",
    "My student loan servicer will not apply my payments to the principal.",
    "I loaded 200 dollars on my prepaid card and the balance shows zero.",
    "Hello, I would like to talk about something. Please call me back.",
]
for text in examples:
    answer, top3 = route(text)
    print(f"{text}\n  -> {answer}   {top3}\n")
