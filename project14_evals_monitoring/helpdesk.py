# ---- from Project 9: c01.py ----
import os, re, time, json, hashlib, zipfile, subprocess, glob, random
import tarfile, urllib.request
import numpy as np, pandas as pd

# The documents: the Flask 3.1.0 manual (BSD licence), taken from the package on PyPI
if not os.path.exists("flask-3.1.0"):
    subprocess.run(["pip", "download", "flask==3.1.0", "--no-binary", ":all:",
                    "--no-deps", "-d", "dl", "-q"], check=True)
    tarfile.open(glob.glob("dl/flask-*.tar.gz")[0]).extractall(".")
# The embedding model: BGE small (MIT licence), a copy of the original on Kaggle
if not os.path.exists("bge-small-en"):
    BGE = "https://www.kaggle.com/api/v1/datasets/download/peilwang/bge-small-en"
    urllib.request.urlretrieve(BGE, "bge.zip")
    zipfile.ZipFile("bge.zip").extractall(".")
rst = sorted(glob.glob("flask-3.1.0/docs/**/*.rst", recursive=True))
print(f"{len(rst)} manual pages, e.g. {[os.path.basename(p) for p in rst[:5]]}")

# ---- from Project 9: c02.py ----
# turn each page into sections: a heading is a line followed by a line of ===== or -----
def sections(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    out, title, buf = [], os.path.basename(path)[:-4], []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        is_rule = re.fullmatch(r"([=\-~^*#])\1{2,}", nxt.strip())
        if line.strip() and is_rule and len(nxt) >= len(line):
            out.append((title, "\n".join(buf))); title, buf = line.strip(), []
        elif not re.fullmatch(r"([=\-~^*#])\1{2,}", line.strip()):
            buf.append(line)
    out.append((title, "\n".join(buf)))
    return out

def tidy(text):
    # notes and labels
    text = re.sub(r"^\.\. (?!code-block|sourcecode).*$", "", text, flags=re.M)
    role = r":(?:ref|func|class|meth|attr|doc|data|mod|envvar|file):"
    text = re.sub(role + r"`([^`<]*?)(?:\s*<[^>]*>)?`", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

skip = {"changes", "license", "contributing"}
secs = []
for p in rst:
    name = os.path.relpath(p, "flask-3.1.0/docs")[:-4]
    if name in skip:
        continue
    for title, body in sections(p):
        body = tidy(body)
        if len(body.split()) >= 15:
            secs.append({"page": name, "section": title, "text": body})
words = [len(s["text"].split()) for s in secs]
print(f"{len(secs)} sections from {len({s['page'] for s in secs})} pages, "
      f"{sum(words):,} words")
print(f"words per section: median {np.median(words):.0f}, 90th percentile "
      f"{np.percentile(words, 90):.0f}, longest {max(words)}")
print("left out: changes, license, contributing")

# ---- from Project 9: c03.py ----
# chunks: pieces of about 150 words, never crossing a section boundary
def split_section(s, target=150):
    paras = [p for p in re.split(r"\n\s*\n", s["text"]) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        if cur and sum(len(x.split()) for x in cur) + len(p.split()) > target:
            chunks.append("\n\n".join(cur)); cur = []
        cur.append(p)
    if cur:
        last = "\n\n".join(cur)
        if chunks and len(last.split()) < 30:            # do not leave a tiny tail
            chunks[-1] += "\n\n" + last
        else:
            chunks.append(last)
    return chunks

chunks = []
for s in secs:
    for text in split_section(s):
        chunks.append({"id": len(chunks), "page": s["page"], "section": s["section"],
                       "text": text})
sizes = [len(c["text"].split()) for c in chunks]
print(f"{len(chunks)} chunks: median {np.median(sizes):.0f} words, "
      f"smallest {min(sizes)}, largest {max(sizes)}")
c = chunks[40]
print(f"\nchunk {c['id']} (page {c['page']}, section '{c['section']}'):")
print(c['text'][:420])

# ---- from Project 9: c04.py ----
# two ways to search: count the words (BM25), or compare meanings (embeddings)
from collections import Counter
import math
def words_of(t):
    return re.findall(r"[a-z0-9_]+", t.lower())

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(words_of(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf])
        self.avg, self.k1, self.b = self.len.mean(), k1, b
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    def scores(self, query):
        s = np.zeros(len(self.tf))
        for w in set(words_of(query)):
            if w not in self.idf:
                continue
            f = np.array([t.get(w, 0) for t in self.tf])
            s += self.idf[w] * f * (self.k1 + 1) / (
                f + self.k1 * (1 - self.b + self.b * self.len / self.avg))
        return s

import torch
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(4)
btok = AutoTokenizer.from_pretrained("bge-small-en")
bmodel = AutoModel.from_pretrained("bge-small-en").eval()
def embed(texts, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        enc = btok(texts[i:i + batch], padding=True, truncation=True, max_length=320,
                   return_tensors="pt")
        with torch.no_grad():
            v = bmodel(**enc).last_hidden_state[:, 0]            # the first token
        out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out)

t0 = time.time()
bm25 = BM25([c["section"] + " " + c["text"] for c in chunks])
E = embed([c["section"] + ". " + c["text"] for c in chunks])
print(f"indexed {len(chunks)} chunks in {time.time() - t0:.0f} s; "
      f"each chunk is {E.shape[1]} numbers")
QPREFIX = "Represent this sentence for searching relevant passages: "
def search(query, k=5, how="hybrid"):
    # returns (chunk id, score) pairs, best first
    s_b = bm25.scores(query)
    s_d = E @ embed([QPREFIX + query])[0]
    if how == "bm25":
        s = s_b
    elif how == "dense":
        s = s_d
    else:                                     # reciprocal rank fusion of the two lists
        s = np.zeros(len(chunks))
        for sc in (s_b, s_d):
            for rank, i in enumerate(np.argsort(-sc)[:50]):
                s[i] += 1 / (60 + rank)
    top = np.argsort(-s)[:k]
    return [(int(i), float(s_d[i] if how != "bm25" else s[i])) for i in top]
for how in ["bm25", "dense", "hybrid"]:
    hits = search("How do I keep a secret key out of my code?", 3, how)
    print(how, [(chunks[i]["page"], chunks[i]["section"][:24]) for i, _ in hits])

