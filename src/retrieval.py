"""Retrieval components (Part D): embeddings, Chroma, BM25, reciprocal rank fusion, cross-encoder re-ranker."""
import json
import os
import re

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import torch  # noqa: F401
except Exception:
    pass
import numpy as np

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"


def load_corpus(path="data/help_center.json"):
    docs = json.load(open(path))
    ids = [d["doc_id"] for d in docs]
    texts = [d["text"] for d in docs]
    indexed = [f"{i}: {t}" for i, t in zip(ids, texts)]      # "<doc_id>: <text>" is what every retriever indexes
    return ids, texts, indexed


def tokenize(s: str):
    return re.findall(r"[a-z0-9]+", s.lower())               # ZPOL-GC-04 -> zpol, gc, 04


class Embedder:
    def __init__(self, fit_texts):
        self.tfidf = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMB_MODEL)
            self.kind = "sentence-transformers all-MiniLM-L6-v2"
            self.dim = int(self.model.get_sentence_embedding_dimension())
        except Exception as e:
            from sklearn.feature_extraction.text import TfidfVectorizer
            print("Embedding model unavailable -> TF-IDF stand-in:", repr(e)[:120])
            self.tfidf = TfidfVectorizer(token_pattern=r"[a-z0-9]+").fit(list(fit_texts))
            self.kind = "TF-IDF (stand-in for dense)"
            self.dim = len(self.tfidf.vocabulary_)

    def encode(self, texts):
        texts = list(texts)
        if self.tfidf is None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=float)
        return self.tfidf.transform(texts).toarray()


def _client(path=CHROMA_PATH):
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def build_collection(emb=None, path=CHROMA_PATH):
    ids, texts, indexed = load_corpus()
    emb = emb or Embedder(indexed)
    V = emb.encode(indexed)
    client = _client(path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    try:
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=ids, embeddings=V.tolist(), documents=indexed,
            metadatas=[{"category": i.split("-")[1]} for i in ids])   # the two letters after ZPOL-
    return col, emb, V


class Retriever:
    def __init__(self):
        self.ids, self.texts, self.indexed = load_corpus()
        self.by_id = dict(zip(self.ids, self.indexed))
        self.emb = Embedder(self.indexed)
        try:
            self.col = _client().get_collection(COLLECTION)
            if self.col.count() != len(self.ids):
                raise ValueError("stale collection")
        except Exception:
            self.col = build_collection(self.emb)[0]
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(s) for s in self.indexed])
        self._ce = None
        self.ce_available = None

    # (a) dense: cosine similarity = 1 - distance on the cosine collection
    def dense(self, q, k=10, where=None):
        qv = self.emb.encode([q])[0].tolist()
        res = self.col.query(query_embeddings=[qv], n_results=min(k, self.col.count()), where=where)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    # (b) BM25 over letter/digit tokens, positive scores only
    def bm25_rank(self, q, k=10):
        sc = self.bm25.get_scores(tokenize(q))
        order = np.argsort(-sc, kind="stable")
        return [(self.ids[i], float(sc[i])) for i in order[:k] if sc[i] > 0]

    # (c) hybrid: reciprocal rank fusion of the two top-10 lists, k = 60
    def hybrid(self, q, k=10, rrf_k=60):
        score = {}
        for lst in (self.dense(q, 10), self.bm25_rank(q, 10)):
            for rank, (i, _) in enumerate(lst, 1):
                score[i] = score.get(i, 0.0) + 1.0 / (rrf_k + rank)
        ranked = sorted(score.items(), key=lambda t: (-t[1], self.ids.index(t[0])))
        return ranked[:k]

    # (d) hybrid top 10 re-ordered by a cross-encoder
    def rerank(self, q, k=10):
        hyb = [i for i, _ in self.hybrid(q, 10)]
        if self._ce is None and self.ce_available is None:
            try:
                from sentence_transformers import CrossEncoder
                self._ce = CrossEncoder(CE_MODEL)
                self.ce_available = True
            except Exception as e:
                print("Cross-encoder unavailable -> row (d) equals row (c):", repr(e)[:100])
                self.ce_available = False
        if not self.ce_available:
            return [(i, 0.0) for i in hyb][:k]
        s = self._ce.predict([(q, self.by_id[i]) for i in hyb])
        order = np.argsort(-np.asarray(s), kind="stable")
        return [(hyb[j], float(s[j])) for j in order][:k]

    def top_similarity(self, q):
        return self.dense(q, 1)[0][1]