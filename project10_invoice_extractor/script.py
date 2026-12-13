# ---- c01 ----
import os, re, json, time, random, hashlib, io, zipfile, subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow.parquet as pq

# 453 MB of scanned receipts from the ICDAR 2019 SROIE challenge (CC BY 2.0)
URL = "https://www.kaggle.com/api/v1/datasets/download/shregar/doc-sroie-2019"
if not os.path.exists("sroie.zip"):
    subprocess.run(["curl", "-sL", "-o", "sroie.zip", URL], check=True)
    zipfile.ZipFile("sroie.zip").extractall("sroie")

def load(split):
    path = f"sroie/data/{split}-00000-of-00001.parquet"
    rows = pq.read_table(path, columns=["objects"]).to_pylist()
    return [{"i": n, "lines": r["objects"]["text"], "gold": r["objects"]["entities"],
             "text": "\n".join(r["objects"]["text"])}
            for n, r in enumerate(rows)]

def fix_gold(data):
    for r in data:      # an empty string in the answer key means "not on the receipt"
        r["gold"] = {k: (v if v and v.strip() else None) for k, v in r["gold"].items()}
    return data

train, test = fix_gold(load("train")), fix_gold(load("test"))
print(f"{len(train)} training receipts, {len(test)} test receipts")
lens = [len(r["lines"]) for r in train]
print(f"lines per receipt: median {int(np.median(lens))}, longest {max(lens)}")
r = train[1]
print("\nOCR text of one receipt (first 14 lines):")
print("\n".join(r["lines"][:14]))
print("\nwhat we want back:")
print("fields:", json.dumps(r["gold"]))

# ---- c02 ----
# the answer key is not perfect: how often is the gold value even in the OCR text?
def squash(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())

print("receipts with a missing value in the answer key:")
for f in ["company", "date", "address", "total"]:
    print(f"  {f:8s} {sum(r['gold'][f] is None for r in train)} of {len(train)}")


def in_text(r, field):
    g, t = r["gold"][field] or "", r["text"]
    if field == "total":
        return g in t
    return squash(g) in squash(t)

for f in ["company", "date", "address", "total"]:
    have = [r for r in train if r["gold"][f]]
    share = np.mean([in_text(r, f) for r in have])
    print(f"{f:8s} gold value found in the OCR text: {share:.1%}")
print("\nsome date spellings in the answer key:")
print(Counter(re.sub(r"\d", "9", r["gold"]["date"]) for r in train).most_common(6))
print("\nreceipts with the same company:", Counter(
    r["gold"]["company"] for r in train).most_common(3))

# ---- c03 ----
# a split we will not touch until the end: 100 train receipts for choices, 200 test
random.seed(10)
valid = random.sample(range(len(train)), 100)
valid_set = [train[i] for i in valid]
pool = [r for i, r in enumerate(train) if i not in set(valid)]
exam = random.sample(test, 200)

# scoring: each field is compared after cleaning, and the total as a number
MONTHS = {m: i for i, m in enumerate(
    "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}

def norm_date(s):
    n = re.search(r"(\d{1,2})[\s\-/]*([A-Za-z]{3})[A-Za-z]*[\s,\-/]*(\d{2,4})", s or "")
    if n and n.group(2).upper() in MONTHS:
        d, mo, y = n.groups()
        y = y if len(y) == 4 else "20" + y
        return f"{int(d):02d}/{MONTHS[mo.upper()]:02d}/{y}"
    m = re.search(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", s or "")
    if m:
        d, mo, y = m.groups()
        y = y if len(y) == 4 else "20" + y
        return f"{int(d):02d}/{int(mo):02d}/{y}"
    return squash(s or "")

def to_num(s):
    try:
        return round(float(re.sub(r"[^0-9.]", "", s or "")), 2)
    except ValueError:
        return None

def same(field, pred, gold):
    if gold is None:
        return pred is None
    if pred is None:
        return False
    if field == "date":
        return norm_date(pred) == norm_date(gold)
    if field == "total":
        return to_num(pred) is not None and to_num(pred) == to_num(gold)
    return squash(pred) == squash(gold)

import difflib
def close(a, b, level=0.9):
    return difflib.SequenceMatcher(None, squash(a), squash(b)).ratio() >= level

FIELDS = ["company", "date", "address", "total"]
def score(preds, data):
    return {f: np.array([same(f, p.get(f), r["gold"][f]) for p, r in zip(preds, data)])
            for f in FIELDS}

def show(name, hits):
    cells = "  ".join(f"{f} {hits[f].mean():5.1%}" for f in FIELDS)
    allf = np.mean(np.all([hits[f] for f in FIELDS], axis=0))
    print(f"{name:26s} {cells}   all four {allf:5.1%}")
print("scorer ready: valid", len(valid_set), "receipts, exam", len(exam), "receipts")

# ---- c04 ----
# baseline without any model: rules written by hand
AMOUNT = r"\d{1,3}(?:,\d{3})*\.\d{2}"
DATE = r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"

def rules(r):
    lines = r["lines"]
    company = next((l for l in lines if re.search(r"SDN|BHD|ENTERPRISE|TRADING|"
                                                r"RESTAURANT|STORE|MART", l.upper())),
                   lines[0])
    d = re.search(DATE, r["text"])
    totals = []
    for i, l in enumerate(lines):
        if "TOTAL" in l.upper() and "SUB" not in l.upper():
            nums = re.findall(AMOUNT, l) or re.findall(AMOUNT, " ".join(lines[i+1:i+3]))
            totals += [float(n.replace(",", "")) for n in nums]
    ci = lines.index(company)
    addr = []
    for l in lines[ci + 1: ci + 6]:           # stop at phone numbers and tax ids
        if re.search(r"TEL|FAX|GST|TAX|DATE|INVOICE|\(", l.upper()):
            break
        addr.append(l)
        if re.search(r"\b\d{5}\b", l):         # a postcode ends the address
            break
    addr = " ".join(addr)
    return {"company": company, "date": d.group(0) if d else None, "address": addr,
            "total": f"{max(totals):.2f}" if totals else None}

rule_valid = [rules(r) for r in valid_set]
show("hand written rules (valid)", score(rule_valid, valid_set))

# ---- c05 ----
import anthropic
# reads ANTHROPIC_API_KEY from the environment
client = anthropic.Anthropic()
USAGE = Counter()
GEN, BIG = "claude-haiku-5-5", "claude-sonnet-5-5"

TOOL = {"name": "save_receipt",
        "description": "Save the fields read from one receipt.",
        "input_schema": {"type": "object", "properties": {
            "company": {"type": ["string", "null"], "description": "shop name"},
            "date": {"type": ["string", "null"],
                     "description": "purchase date, DD/MM/YYYY"},
            "address": {"type": ["string", "null"],
                        "description": "street address of the shop"},
            "total": {"type": ["string", "null"], "description": "final amount paid"}},
            "required": ["company", "date", "address", "total"]}}

SYSTEM = ("You read the OCR text of one receipt and save four fields with the tool: "
          "company, date, address and total (the final amount paid, with tax, as a "
          "plain number like 12.50). Copy values as they are written on the receipt. "
          "If a field is not on the receipt, use null. Never guess.")

def ask(model, user, system=SYSTEM, content=None, tries=2):
    msg = content or user
    payload = json.dumps([model, system, user if content is None else "img"]).encode()
    key = hashlib.sha256(payload + (b"" if content is None else
                         json.dumps(content[-1]).encode()[:2000])).hexdigest()[:24]
    path = f"cache/{key}.json"
    if os.path.exists(path):
        return json.load(open(path))
    kw = {"thinking": {"type": "disabled" if "haiku" in model else "between_tools"}}
    kw["tool_choice"] = ({"type": "tool", "name": "save_receipt"} if "haiku" in model
                         else {"type": "auto"})
    for _ in range(tries):
        r = client.messages.create(model=model, max_tokens=500, system=system,
                                   tools=[TOOL], **kw,
                                   messages=[{"role": "user", "content": msg}])
        USAGE[model + " in"] += r.usage.input_tokens
        USAGE[model + " out"] += r.usage.output_tokens
        calls = [b.input for b in r.content if b.type == "tool_use"]
        if calls:
            os.makedirs("cache", exist_ok=True)
            json.dump(calls[0], open(path, "w"))
            return calls[0]
    return {}

def extract_all(model, data, system=SYSTEM):
    def one(r):
        return ask(model, "Receipt text:\n" + r["text"], system)
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, data))

t0 = time.time()
zero_valid = extract_all(GEN, valid_set)
print(f"100 receipts read in {time.time() - t0:.0f} s")
show("haiku, no examples (valid)", score(zero_valid, valid_set))
print("first receipt:", json.dumps(zero_valid[0]))
print("gold         :", json.dumps(valid_set[0]["gold"]))

# ---- c06 ----
# add three worked examples to the instructions
shots = random.Random(3).sample(pool, 3)
def shot_text(r):
    return f"Receipt text:\n{r['text']}\nCorrect fields: {json.dumps(r['gold'])}"
SYSTEM3 = SYSTEM + "\n\nExamples:\n\n" + "\n\n".join(shot_text(r) for r in shots)
three_valid = extract_all(GEN, valid_set, SYSTEM3)
show("haiku, no examples (valid)", score(zero_valid, valid_set))
show("haiku, 3 examples (valid)", score(three_valid, valid_set))
show("rules (valid)", score(rule_valid, valid_set))
print("\nprompt length without / with examples:",
      len(SYSTEM), "/", len(SYSTEM3), "characters")

# ---- c07 ----
# where does the model disagree with the answer key?
hz = score(zero_valid, valid_set)
for f in FIELDS:
    bad = [i for i in range(100) if not hz[f][i]][:3]
    print(f"--- {f}: {int((~hz[f]).sum())} of 100 differ")
    for i in bad:
        print(f"  model: {str(zero_valid[i].get(f))[:70]}")
        print(f"  gold : {str(valid_set[i]['gold'][f])[:70]}")

# ---- c08 ----
# the real test: 200 receipts that no choice was made on
t0 = time.time()
rule_exam = [rules(r) for r in exam]
haiku_exam = extract_all(GEN, exam, SYSTEM3)
sonnet_exam = extract_all(BIG, exam, SYSTEM3)
print(f"400 model calls in {time.time() - t0:.0f} s\n")
S = {"hand written rules": score(rule_exam, exam),
     "haiku, 3 examples": score(haiku_exam, exam),
     "sonnet, 3 examples": score(sonnet_exam, exam)}
for name, hits in S.items():
    show(name, hits)

def all4(h):
    return np.all([h[f] for f in FIELDS], axis=0)

def gap(a, b, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    d = [(a[i].mean() - b[i].mean()) for i in
         (rng.randint(0, len(a), len(a)) for _ in range(n))]
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

for a, b in [("haiku, 3 examples", "hand written rules"),
             ("sonnet, 3 examples", "haiku, 3 examples")]:
    m, lo, hi = gap(all4(S[a]), all4(S[b]))
    print(f"all four, {a} minus {b}: {m:+.1%} (95% range {lo:+.1%} to {hi:+.1%})")

# ---- c09 ----
# the answer key has its own errors: split the misses into cosmetic and real
def kind(f, pred, r):
    g = r["gold"][f]
    if g is None or pred is None:
        return "missing on one side"
    if f in ("company", "address") and close(pred, g):
        return "cosmetic (differs by a few characters)"
    if not in_text(r, f):
        return "answer key not in the OCR text"
    return "real"

hh = S["haiku, 3 examples"]
for f in FIELDS:
    miss = [i for i in range(len(exam)) if not hh[f][i]]
    c = Counter(kind(f, haiku_exam[i].get(f), exam[i]) for i in miss)
    print(f"{f:8s} {len(miss):3d} misses:", dict(c))
lenient = {f: np.array([hh[f][i] or kind(f, haiku_exam[i].get(f), exam[i]).startswith(
    ("cosmetic", "answer key")) for i in range(len(exam))]) for f in FIELDS}
show("strict scorer", hh)
show("forgiving scorer", lenient)

# ---- c10 ----
# checks that run on every answer: is the value really on the receipt?
def problems(rec, text):
    bad = []
    d = norm_date(rec.get("date"))
    if not re.fullmatch(r"\d\d/\d\d/20\d\d", d) or not (1 <= int(d[3:5]) <= 12):
        bad.append("date is not a real date")
    t = to_num(rec.get("total"))
    if t is None:
        bad.append("total is not a number")
    elif not re.search(rf"(?<![\d.]){re.escape(f'{t:.2f}')}(?!\d)",
                       text.replace(",", "")):
        bad.append("total does not appear on the receipt")
    for f in ("company", "address"):
        v = rec.get(f)
        if not v:
            bad.append(f + " is empty")
        elif squash(v) not in squash(text):
            bad.append(f + " is not copied from the receipt")
    return bad

flags = [problems(p, r["text"]) for p, r in zip(haiku_exam, exam)]
ok = np.array([not f for f in flags])
good = all4(S["haiku, 3 examples"])
print(f"accepted by the checks: {ok.sum()} of {len(exam)}")
print(f"  all four right among accepted: {good[ok].mean():.1%}")
print(f"  all four right among the {int((~ok).sum())} sent to a person: "
      f"{good[~ok].mean():.1%}")
print("reasons:", Counter(x for f in flags for x in f).most_common())
print(f"wrong answers caught: {int((~good & ~ok).sum())} of {int((~good).sum())}")

# a second reader as a check: send the receipt to a person when two models disagree
agree = np.array([all(same(f, haiku_exam[i].get(f), sonnet_exam[i].get(f) or "")
                      if sonnet_exam[i].get(f) else haiku_exam[i].get(f) is None
                      for f in FIELDS) for i in range(len(exam))])
print(f"\nhaiku and sonnet give the same four fields for {agree.sum()} of {len(exam)}")
print(f"  all four right when they agree   : {good[agree].mean():.1%}")
print(f"  all four right when they disagree: {good[~agree].mean():.1%}"
      f" ({int((~agree).sum())} receipts)")
print(f"  wrong haiku answers caught by disagreement: "
      f"{int((~good & ~agree).sum())} of {int((~good).sum())}")

# ---- c11 ----
# trap: what does the model do when the total is missing from the page?
def drop_total(r):
    total = r["gold"]["total"] or "no such total"
    lines = [l for l in r["lines"] if total not in l.replace(",", "")]
    return {"text": "\n".join(lines), "lines": lines, "gold": r["gold"]}

cut = [drop_total(r) for r in exam[:100]]
cut_out = extract_all(GEN, cut, SYSTEM3)
gave = [i for i, p in enumerate(cut_out) if p.get("total")]
exact = [i for i in gave if same("total", cut_out[i]["total"], cut[i]["gold"]["total"])]
grounded = [i for i in gave if "total does not appear on the receipt"
            not in problems(cut_out[i], cut[i]["text"])]
print("100 receipts with every line holding the true total removed")
print(f"  model still returned a total for {len(gave)}")
print(f"  of those, equal to the true total: {len(exact)} (it is on another line too)")
print(f"  an invented number that passes the 'is it on the page' check: "
      f"{len([i for i in grounded if i not in exact])}")
print(f"  total set to null (honest): {100 - len(gave)}")

# ---- c12 ----
# the whole thing: extract, check, retry once with feedback, else send to a person
def read_receipt(text):
    out = ask(GEN, "Receipt text:\n" + text, SYSTEM3)   # tool use gives a dict
    bad = problems(out, text)
    if bad:      # one retry that tells the model what was wrong
        note = (f"Receipt text:\n{text}\n\nYour last answer had problems: {bad}. "
                "Try again.")
        out = ask(GEN, note, SYSTEM3)
        bad = problems(out, text)
    return {"status": "needs a person" if bad else "ok", "fields": out, "problems": bad}

for r in [exam[0], exam[1], cut[2]]:
    res = read_receipt(r["text"])
    print(res["status"], "|", json.dumps(res["fields"])[:150], "|", res["problems"])
avg_text = np.mean([len(r["text"]) for r in exam])
print(f"\none read sends about {len(SYSTEM3) + avg_text:,.0f} characters of prompt "
      f"({len(SYSTEM3):,} instructions and examples, {avg_text:,.0f} receipt)")
