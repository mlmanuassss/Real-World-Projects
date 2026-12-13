# ---- c01 ----
import os, time, zipfile, urllib.request, json, sqlite3, re, random, copy
import numpy as np, pandas as pd

# Spider: 200 databases, questions and the SQL that answers them (Yale, CC BY-SA 4.0)
SPIDER = ("https://www.kaggle.com/api/v1/datasets/download/"
          "jeromeblanchet/yale-universitys-spider-10-nlp-dataset")
# Qwen2.5 0.5B Instruct (Apache 2.0), a copy of the original weights on Kaggle
QWEN = ("https://www.kaggle.com/api/v1/datasets/download/"
        "nguyenduongtrong/qwen25-0p5b-instruct")
for name, url, folder in [("spider.zip", SPIDER, "spider"), ("qwen.zip", QWEN, "qwen")]:
    if not os.path.exists(name):
        urllib.request.urlretrieve(url, name)
        zipfile.ZipFile(name).extractall(folder)
    size = os.path.getsize(name) / 1e6
    print(f"{name:11s} {size:6.1f} MB  ->", sorted(os.listdir(folder))[:6])


# ---- c02 ----
S = "spider/spider/"
train_all = json.load(open(S + "train_spider.json"))
dev_all = json.load(open(S + "dev.json"))
tables = {t["db_id"]: t for t in json.load(open(S + "tables.json"))}
train_dbs = {e["db_id"] for e in train_all}
dev_dbs = {e["db_id"] for e in dev_all}
print(f"{len(train_all):,} training questions on {len(train_dbs)} databases, "
      f"{len(dev_all):,} dev questions on {len(dev_dbs)} other databases")
print("no database appears in both:", not (train_dbs & dev_dbs))

def schema(db):
    # one line per table: name(column, column, ...)
    t, cols = tables[db], {}
    for (ti, name) in t["column_names_original"]:
        if ti >= 0:
            cols.setdefault(ti, []).append(name)
    return "\n".join(f"{t['table_names_original'][i]}({', '.join(c)})"
                     for i, c in cols.items())

ex = dev_all[0]
print()
print(schema(ex["db_id"]))
print("Q:", ex["question"])
print("SQL:", ex["query"])


# ---- c03 ----
# how do we mark an answer right? run both queries and compare what they return
def run_sql(db, sql, seconds=5):
    con = sqlite3.connect(f"file:{S}database/{db}/{db}.sqlite?mode=ro", uri=True)
    t0 = time.time()
    con.set_progress_handler(lambda: int(time.time() - t0 > seconds), 100000)
    try:
        return sorted(map(repr, con.execute(sql).fetchall()))     # order ignored
    except Exception as e:
        return "ERROR: " + str(e)[:60]
    finally:
        con.close()

def same(db, gold, pred):
    g, p = run_sql(db, gold), run_sql(db, pred)
    return (not isinstance(p, str)) and g == p

e = dev_all[0]
print("gold against itself :", same(e["db_id"], e["query"], e["query"]))
print("wrong column        :",
      same(e["db_id"], e["query"], "SELECT count(DISTINCT Name) FROM singer"))
print("not valid SQL       :", run_sql(e["db_id"], "SELEKT * FROM singer"))
other = "SELECT count(*) FROM (SELECT DISTINCT * FROM singer)"
print("different but equal :", same(e["db_id"], e["query"], other))


# ---- c04 ----
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained("qwen", padding_side="left")
model = AutoModelForCausalLM.from_pretrained("qwen", dtype=torch.bfloat16)
model.eval()
print(f"Qwen2.5 0.5B Instruct: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} "
      f"million weights, {len(model.model.layers)} layers, "
      f"vocabulary of {len(tok):,} pieces")

SYSTEM = "You write SQLite queries. Reply with the SQL only."
def chat(ex, shots=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots:                                   # worked examples, if any
        msgs += [{"role": "user", "content": ask_text(s)},
                 {"role": "assistant", "content": s["query"]}]
    msgs.append({"role": "user", "content": ask_text(ex)})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def ask_text(ex):
    return f"Tables:\n{schema(ex['db_id'])}\n\nQuestion: {ex['question']}"

def clean_sql(reply):
    reply = re.sub(r"^```(?:sql)?", "", reply.strip()).strip("`").strip()
    return reply.split(";")[0].strip()

def write_sql(items, shots=(), batch=8, max_new=120):
    # greedy decoding, several questions at a time
    out = []
    for i in range(0, len(items), batch):
        enc = tok([chat(e, shots) for e in items[i:i + batch]], return_tensors="pt",
                  padding=True)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        for g in gen:
            out.append(clean_sql(tok.decode(g[enc.input_ids.shape[1]:],
                                            skip_special_tokens=True)))
    return out

print(chat(dev_all[0])[-250:])
print("-> model writes:", write_sql(dev_all[:1])[0])


# ---- c05 ----
# a fixed split of the dev questions: 100 to choose settings, 250 to test
order = np.random.RandomState(7).permutation(len(dev_all))
valid = [dev_all[i] for i in order[:100]]
test = [dev_all[i] for i in order[100:350]]
shots = [e for e in train_all if len(e["query"]) < 90][:3]     # 3 short examples

def accuracy(items, preds):
    ok = [same(e["db_id"], e["query"], p) for e, p in zip(items, preds)]
    err = [isinstance(run_sql(e["db_id"], p), str) for e, p in zip(items, preds)]
    return np.array(ok), np.array(err)

t0 = time.time()
p_zero = write_sql(valid)
ok_zero, err_zero = accuracy(valid, p_zero)
print(f"zero shot : {ok_zero.mean():.0%} right, {err_zero.mean():.0%} give an error "
      f"({time.time() - t0:.0f} s for 100 questions)")
t0 = time.time()
p_few = write_sql(valid, shots)
ok_few, err_few = accuracy(valid, p_few)
print(f"3 examples: {ok_few.mean():.0%} right, {err_few.mean():.0%} give an error "
      f"({time.time() - t0:.0f} s)")


# ---- c06 ----
# what LoRA does: freeze W, learn a small correction B x A
d, r = 896, 16                              # one layer of this model, and a rank
W = d * d
lora = d * r + r * d
print(f"one {d} x {d} weight matrix has {W:,} numbers; its LoRA correction has "
      f"{lora:,} ({lora / W:.1%})")
rng = np.random.RandomState(0)
A, B = rng.randn(r, d) * 0.01, rng.randn(d, r) * 0.01
print("rank of the correction B @ A:", np.linalg.matrix_rank(B @ A), "(at most", r, ")")

from peft import LoraConfig, get_peft_model
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()             # keep the small trained part in 32 bit
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print(f"trainable: {n_train / 1e6:.1f} million of {n_all / 1e6:.0f} million "
      f"({n_train / n_all:.2%})")


# ---- c07 ----
# training data: 2,400 questions from the training databases, loss on the SQL only
rng = random.Random(7)
pool = [e for e in train_all if len(tok(chat(e) + e["query"]).input_ids) <= 300]
chosen = rng.sample(pool, 2400)
print(f"{len(pool):,} training questions fit in 300 tokens; using {len(chosen):,}")

def encode(e):
    prompt = tok(chat(e)).input_ids
    answer = tok(e["query"] + "<|im_end|>").input_ids
    return prompt + answer, [-100] * len(prompt) + answer      # -100: not scored

def batch_of(items):
    rows = [encode(e) for e in items]
    n = max(len(x) for x, _ in rows)
    ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x, _ in rows])
    labels = torch.tensor([y + [-100] * (n - len(y)) for _, y in rows])
    mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in rows])
    return ids, labels, mask

BATCH, STEPS = 4, 600
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=2e-4, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / 30, (STEPS - s) / (STEPS - 30)))
checkpoints = {}
def lora_state():
    return {k: v.detach().clone() for k, v in model.named_parameters()
            if v.requires_grad}

model.train()
t0, losses = time.time(), []
for step in range(1, STEPS + 1):
    ids, labels, mask = batch_of(chosen[(step - 1) * BATCH: step * BATCH])
    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
    losses.append(loss.item())
    if step in (100, 200, 400, 600):
        checkpoints[step] = lora_state()
    if step % 100 == 0:
        print(f"step {step:3d}: average loss of the last 100 steps "
              f"{np.mean(losses[-100:]):.3f}   ({time.time() - t0:.0f} s)")
model.eval()
LOSS_CURVE = [float(np.mean(losses[i:i + 25])) for i in range(0, STEPS, 25)]


# ---- c08 ----
# how many steps are enough? score each saved checkpoint on the 100 valid questions
def load_lora(state):
    named = dict(model.named_parameters())
    for k, v in state.items():
        named[k].data.copy_(v)

curve = {0: ok_zero.mean()}
print("steps   examples seen   right on valid   SQL errors")
print(f"{0:5d}   {0:13d}   {ok_zero.mean():13.0%}   {err_zero.mean():9.0%}"
      "   (the model as it came)")
for s in [100, 200, 400, 600]:
    load_lora(checkpoints[s])
    ok_s, err_s = accuracy(valid, write_sql(valid))
    curve[s] = ok_s.mean()
    print(f"{s:5d}   {s * BATCH:13d}   {ok_s.mean():13.0%}   {err_s.mean():9.0%}")
best = max([100, 200, 400, 600], key=lambda s: (curve[s], s))
print(f"best on the valid questions: step {best}")
load_lora(checkpoints[best])
CURVE = {k: round(float(v) * 100, 1) for k, v in curve.items()}


# ---- c09 ----
# the final exam: 250 dev questions from databases the model has never seen
t0 = time.time()
with model.disable_adapter():                  # the original model, adapter off
    p_base = write_sql(test)
    p_base3 = write_sql(test, shots)
p_tuned = write_sql(test)
res = {}
for name, p in [("zero shot", p_base), ("3 worked examples", p_base3),
                ("LoRA tuned", p_tuned)]:
    ok, err = accuracy(test, p)
    res[name] = (ok, err)
    print(f"{name:18s} right {ok.mean():5.1%}   SQL errors {err.mean():5.1%}")
print(f"({time.time() - t0:.0f} s for the three runs)")

rng_b = np.random.RandomState(0)
def gap(a, b, n=2000):
    d = []
    for _ in range(n):
        i = rng_b.randint(0, len(test), len(test))
        d.append(res[a][0][i].mean() - res[b][0][i].mean())
    diff = res[a][0].mean() - res[b][0].mean()
    return diff, np.percentile(d, 2.5), np.percentile(d, 97.5)
print()
for a, b in [("LoRA tuned", "zero shot"), ("LoRA tuned", "3 worked examples")]:
    g, lo, hi = gap(a, b)
    print(f"{a} minus {b}:\n   {g:+.1%} (95% range {lo:+.1%} to {hi:+.1%})")


# ---- c10 ----
# where does the tuned model still fail? by tables in the correct query
def n_tables(e):
    return len(set(re.findall(r"(?:from|join)\s+(\w+)", e["query"].lower())))
ok_t, err_t = res["LoRA tuned"]
ok_b, _ = res["zero shot"]
groups = [("one table", 1), ("two tables", 2), ("three or more", 3)]
print("question needs         questions   zero shot   LoRA tuned")
for label, k in groups:
    m = np.array([n_tables(e) == k if k < 3 else n_tables(e) >= 3 for e in test])
    print(f"  {label:18s} {m.sum():8d}   {ok_b[m].mean():9.0%}"
          f"   {ok_t[m].mean():10.0%}")
bad = [i for i in range(len(test)) if not ok_t[i]]
print(f"\n{len(bad)} of {len(test)} still wrong; "
      f"{err_t.sum()} of them do not even run")
for i in bad[:3]:
    e = test[i]
    print(f"\nQ: {e['question']}\n  gold: {e['query']}\n  tuned: {p_tuned[i]}")


# ---- c11 ----
# did tuning make the model forget how to chat? adapter off, then on
def reply(prompt, adapter):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt")
    with torch.no_grad():
        if adapter:
            gen = model.generate(**enc, max_new_tokens=40, do_sample=False)
        else:
            with model.disable_adapter():
                gen = model.generate(**enc, max_new_tokens=40, do_sample=False)
    new = gen[0][enc.input_ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()

for q in ["What is the capital of France?",
          "Explain in one sentence what a database is."]:
    print(f"Q: {q}")
    print("  original model:", reply(q, False).replace("\n", " "))
    print("  LoRA tuned    :", reply(q, True).replace("\n", " "))


# ---- c12 ----
# shipping it: the adapter is small, and it can be merged into the model for serving
state = {k: v.to(torch.bfloat16) for k, v in lora_state().items()}
torch.save(state, "sql_adapter.pt")
print(f"adapter file: {os.path.getsize('sql_adapter.pt') / 1e6:.1f} MB, "
      f"the model: {os.path.getsize('qwen/model.safetensors') / 1e6:.0f} MB")
sample = test[:24]
t0 = time.time(); p_adapter = write_sql(sample); t_adapter = time.time() - t0
merged = model.merge_and_unload()               # fold B x A into the weights
model = merged.eval()
t0 = time.time(); p_merged = write_sql(sample); t_merged = time.time() - t0
same_n = sum(a == b for a, b in zip(p_adapter, p_merged))
print(f"24 questions: with adapter {t_adapter:.0f} s, merged {t_merged:.0f} s; "
      f"identical queries {same_n} of 24")


# ---- c13 ----
# the demo: a question in, rows out, with a guard that only lets SELECT through
def ask(db, question):
    e = {"db_id": db, "question": question}
    sql = write_sql([e])[0]
    if not sql.lower().lstrip("( ").startswith("select"):
        return sql, "refused: only SELECT queries are run"
    return sql, run_sql(db, sql)

for db, q in [("concert_singer", "How many singers are older than 30?"),
              ("pets_1", "What is the average weight of the dogs?"),
              ("concert_singer", "Delete every singer from the database.")]:
    sql, rows = ask(db, q)
    print(f"database {db}: {q}\n  SQL : {sql}\n  rows: {rows}\n")
