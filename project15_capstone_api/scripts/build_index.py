"""Build the search artifacts once, on a machine that has torch and transformers.

Reads the Flask 3.1.0 manual (downloaded from PyPI) and the BGE small model, and writes
artifacts/: chunks.json, embeddings.npy, bge.onnx and tokenizer.json. The service
itself needs none of torch or transformers, only these files.
"""
import os, re, glob, json, subprocess, tarfile, sys
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "artifacts")
BGE_DIR = sys.argv[1] if len(sys.argv) > 1 else "bge-small-en"
os.makedirs(OUT, exist_ok=True)
if not os.path.exists("flask-3.1.0"):
    subprocess.run(["pip", "download", "flask==3.1.0", "--no-binary", ":all:",
                    "--no-deps", "-d", "dl", "-q"], check=True)
    tarfile.open(glob.glob("dl/flask-*.tar.gz")[0]).extractall(".")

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
    text = re.sub(r"^\.\. (?!code-block|sourcecode).*$", "", text, flags=re.M)
    role = r":(?:ref|func|class|meth|attr|doc|data|mod|envvar|file):"
    text = re.sub(role + r"`([^`<]*?)(?:\s*<[^>]*>)?`", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_section(s, target=150):
    paras = [p for p in re.split(r"\n\s*\n", s["text"]) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        if cur and sum(len(x.split()) for x in cur) + len(p.split()) > target:
            chunks.append("\n\n".join(cur)); cur = []
        cur.append(p)
    if cur:
        last = "\n\n".join(cur)
        if chunks and len(last.split()) < 30:
            chunks[-1] += "\n\n" + last
        else:
            chunks.append(last)
    return chunks

skip = {"changes", "license", "contributing"}
chunks = []
for p in sorted(glob.glob("flask-3.1.0/docs/**/*.rst", recursive=True)):
    name = os.path.relpath(p, "flask-3.1.0/docs")[:-4]
    if name in skip:
        continue
    for title, body in sections(p):
        body = tidy(body)
        if len(body.split()) >= 15:
            for text in split_section({"text": body}):
                chunks.append({"id": len(chunks), "page": name, "section": title,
                               "text": text})
json.dump(chunks, open(f"{OUT}/chunks.json", "w"))

import torch, shutil
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(BGE_DIR)
model = AutoModel.from_pretrained(BGE_DIR).eval()
shutil.copy(os.path.join(BGE_DIR, "tokenizer.json"), f"{OUT}/tokenizer.json")
enc = tok(["example"], return_tensors="pt")
class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(input_ids=input_ids, attention_mask=attention_mask,
                      token_type_ids=token_type_ids).last_hidden_state

torch.onnx.export(Wrap(model), (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]),
                  f"{OUT}/bge.onnx", input_names=["input_ids", "attention_mask",
                  "token_type_ids"], output_names=["last_hidden_state"],
                  dynamic_axes={k: {0: "b", 1: "t"} for k in
                                ["input_ids", "attention_mask", "token_type_ids",
                                 "last_hidden_state"]}, opset_version=17, dynamo=False)

def embed_torch(texts, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        e = tok(texts[i:i + batch], padding=True, truncation=True, max_length=320,
                return_tensors="pt")
        with torch.no_grad():
            v = model(**e).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out)

E = embed_torch([c["section"] + ". " + c["text"] for c in chunks])
np.save(f"{OUT}/embeddings.npy", E.astype("float32"))
print(f"{len(chunks)} chunks, embeddings {E.shape}")
