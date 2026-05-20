import json
import math
import re
from collections import defaultdict


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1          = k1
        self.b           = b
        self.docs:       list[dict]          = []
        self.doc_lens:   list[int]           = []
        self.inverted:   dict[str, list]     = defaultdict(list)
        self.idf:        dict[str, float]    = {}
        self.avg_len:    float               = 1.0
        self._finalised: bool                = False

    @staticmethod
    def tokenise(text: str) -> list[str]:
        tokens = []
        for m in re.finditer(r"\b[A-Z]\.\d+(?:\.\d+)?\b", text):
            tokens.append(m.group())
        for m in re.finditer(r"\b[A-Z]{2,6}\b", text):
            tokens.append(m.group())
        for m in re.finditer(r"\b[A-Z]{2,6}\b", text.upper()):
            if m.group() not in tokens:
                tokens.append(m.group())
        for m in re.finditer(r"\b[a-z]{3,}\b", text.lower()):
            tokens.append(m.group())
        return tokens

    def add(self, chunk_id: str, text: str, page_num: int, section: str,
            metadata: dict | None = None):
        assert not self._finalised
        idx    = len(self.docs)
        tokens = self.tokenise(text)
        freq: dict[str, int] = defaultdict(int)
        for t in tokens:
            freq[t] += 1
        for term, count in freq.items():
            self.inverted[term].append([idx, count])
        self.doc_lens.append(len(tokens))
        self.docs.append({
            "id":      chunk_id,
            "text":    text,
            "page":    page_num,
            "section": section,
            **(metadata or {}),
        })

    def finalise(self):
        N = len(self.docs)
        if N == 0:
            return
        self.avg_len = sum(self.doc_lens) / N
        for term, postings in self.inverted.items():
            df = len(postings)
            self.idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        self._finalised = True

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        if not self._finalised:
            raise RuntimeError("Call finalise() before searching")
        tokens = self.tokenise(query)
        scores: dict[int, float] = defaultdict(float)
        for term in tokens:
            if term not in self.inverted:
                continue
            idf = self.idf.get(term, 0.0)
            for doc_idx, tf in self.inverted[term]:
                dl   = self.doc_lens[doc_idx]
                norm = 1.0 - self.b + self.b * (dl / self.avg_len)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for doc_idx, score in ranked:
            d = dict(self.docs[doc_idx])
            d["bm25_score"] = round(score, 4)
            results.append(d)
        return results

    def save(self, path: str):
        assert self._finalised
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "k1":       self.k1,
                "b":        self.b,
                "avg_len":  self.avg_len,
                "docs":     self.docs,
                "doc_lens": self.doc_lens,
                "inverted": {k: v for k, v in self.inverted.items()},
                "idf":      self.idf,
            }, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        idx             = cls(k1=data["k1"], b=data["b"])
        idx.avg_len     = data["avg_len"]
        idx.docs        = data["docs"]
        idx.doc_lens    = data["doc_lens"]
        idx.inverted    = defaultdict(list, {
            k: [[int(x[0]), int(x[1])] for x in v]
            for k, v in data["inverted"].items()
        })
        idx.idf         = data["idf"]
        idx._finalised  = True
        return idx

    def __len__(self) -> int:
        return len(self.docs)
