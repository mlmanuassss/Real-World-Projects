"""Search over the manual: BM25 and BGE small (run with ONNX), fused by rank."""
import json, math, os, re
from collections import Counter
import numpy as np

QPREFIX = "Represent this sentence for searching relevant passages: "


def words_of(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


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


class Retriever:
    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.chunks = json.load(open(os.path.join(path, "chunks.json")))
        self.E = np.load(os.path.join(path, "embeddings.npy"))
        self.bm25 = BM25([c["section"] + " " + c["text"] for c in self.chunks])
        self.tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        self.tok.enable_truncation(max_length=320)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(os.path.join(path, "bge.onnx"), opts,
                                            providers=["CPUExecutionProvider"])

    def embed(self, text):
        enc = self.tok.encode(QPREFIX + text)
        ids = np.array([enc.ids], dtype=np.int64)
        out = self.session.run(None, {
            "input_ids": ids,
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([enc.type_ids], dtype=np.int64)})[0]
        v = out[0, 0]
        return v / np.linalg.norm(v)

    def search(self, query, k=4):
        """Returns (chunk id, dense score) for the k best, by fused rank."""
        s_b = self.bm25.scores(query)
        s_d = self.E @ self.embed(query)
        fused = np.zeros(len(self.chunks))
        for sc in (s_b, s_d):
            for rank, i in enumerate(np.argsort(-sc)[:50]):
                fused[i] += 1 / (60 + rank)
        return [(int(i), float(s_d[i])) for i in np.argsort(-fused)[:k]]
