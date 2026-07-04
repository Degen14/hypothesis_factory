# -*- coding: utf-8 -*-
"""
Ретривер по базе знаний (чанки из ingest.py).

Двухуровневая архитектура под условия хакатона:
  * BM25Retriever — работает везде без GPU и внешних загрузок. Русская
    нормализация: токенизация + лёгкий стемминг (усечение окончаний).
    Это базовый и запасной вариант.
  * DenseRetriever — sentence-transformers 'intfloat/multilingual-e5-base'
    (запускать на ВМ с GPU; интерфейс идентичен). Гибрид = RRF-слияние.

Интерфейс: retriever.search(query, top_k) -> list[Hit].
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


# ------------------------- нормализация (ru) -------------------------------

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.I)

# частотные окончания рус. словоформ (грубый стеммер: сущ/прил/глаг)
_ENDINGS = (
    "иями", "ями", "ами", "иях", "ях", "ах", "ией", "ей", "ой", "ий",
    "ия", "ие", "ии", "ию", "ья", "ье", "ью", "ых", "их", "ым", "им",
    "ыми", "ими", "ого", "его", "ому", "ему", "ая", "яя", "ую", "юю",
    "ое", "ее", "ов", "ев", "ом", "ем", "ам", "ям", "ы", "и", "а", "я",
    "о", "е", "у", "ю", "ь",
)


def stem(w: str) -> str:
    if len(w) <= 4:
        return w
    for e in _ENDINGS:
        if w.endswith(e) and len(w) - len(e) >= 4:
            return w[: -len(e)]
    return w


def tokenize(text: str) -> list[str]:
    return [stem(t.lower().replace("ё", "е")) for t in _TOKEN_RE.findall(text)]


# ------------------------------ модель -------------------------------------

@dataclass
class Hit:
    chunk_id: str
    title: str
    pages: str
    text: str
    score: float


def load_chunks(jsonl_path: str) -> list[dict]:
    with open(jsonl_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------ BM25 ---------------------------------------

class BM25Retriever:
    def __init__(self, chunks: list[dict]):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order[:top_k]:
            c = self.chunks[i]
            out.append(Hit(c["chunk_id"], c["title"], c["pages"],
                           c["text"], float(scores[i])))
        return out


# --------------------------- Dense (для ВМ) --------------------------------

class DenseRetriever:
    """intfloat/multilingual-e5-base. Требует sentence-transformers и сеть/кэш.
    На ВМ: pip install sentence-transformers; индекс строится ~минуты на T4."""

    MODEL = "intfloat/multilingual-e5-base"

    def __init__(self, chunks: list[dict], device: str = "cuda",
                 cache_path: str | None = None):
        import numpy as np
        from sentence_transformers import SentenceTransformer
        self.np = np
        self.chunks = chunks
        self.model = SentenceTransformer(self.MODEL, device=device)
        if cache_path:
            try:
                self.emb = np.load(cache_path)
                assert len(self.emb) == len(chunks)
                return
            except Exception:
                pass
        texts = ["passage: " + c["text"] for c in chunks]
        self.emb = self.model.encode(texts, batch_size=64,
                                     normalize_embeddings=True,
                                     show_progress_bar=True)
        if cache_path:
            np.save(cache_path, self.emb)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        order = scores.argsort()[::-1][:top_k]
        return [Hit(self.chunks[i]["chunk_id"], self.chunks[i]["title"],
                    self.chunks[i]["pages"], self.chunks[i]["text"],
                    float(scores[i])) for i in order]


# ------------------------------ гибрид -------------------------------------

class HybridRetriever:
    """RRF-слияние BM25 + dense. Если dense недоступен — чистый BM25."""

    def __init__(self, chunks: list[dict], use_dense: bool = False, **dense_kw):
        self.bm25 = BM25Retriever(chunks)
        self.dense = None
        if use_dense:
            try:
                self.dense = DenseRetriever(chunks, **dense_kw)
            except Exception as e:
                print(f"[retriever] dense недоступен ({e}); работаю на BM25")

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        if self.dense is None:
            return self.bm25.search(query, top_k)
        k_rrf, pool = 60, top_k * 4
        ranks: dict[str, float] = {}
        hits: dict[str, Hit] = {}
        for res in (self.bm25.search(query, pool), self.dense.search(query, pool)):
            for r, h in enumerate(res):
                ranks[h.chunk_id] = ranks.get(h.chunk_id, 0.0) + 1.0 / (k_rrf + r)
                hits[h.chunk_id] = h
        best = sorted(ranks, key=ranks.get, reverse=True)[:top_k]
        return [Hit(hits[c].chunk_id, hits[c].title, hits[c].pages,
                    hits[c].text, ranks[c]) for c in best]


if __name__ == "__main__":
    import sys
    kb = sys.argv[1] if len(sys.argv) > 1 else "../data/kb_chunks.jsonl"
    chunks = load_chunks(kb)
    r = HybridRetriever(chunks)
    print(f"Индекс: {len(chunks)} чанков. Запросы (пустая строка — выход):")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        for h in r.search(q, 3):
            print(f"  [{h.score:.2f}] {h.title}, {h.pages}")
            print(f"      {h.text[:220]}…")
