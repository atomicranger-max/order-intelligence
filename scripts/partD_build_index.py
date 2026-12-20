"""Rebuild the Chroma collection. Run: PYTHONPATH=. python scripts/partD_build_index.py"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.retrieval import Embedder, build_collection, load_corpus

os.makedirs("reports/partD_sections", exist_ok=True)
ids, texts, indexed = load_corpus()
emb = Embedder(indexed)
col, emb, V = build_collection(emb)

expected_dim = emb.dim
assert V.shape == (len(ids), expected_dim), V.shape
if emb.tfidf is None:
    assert expected_dim == 384
assert np.abs(np.linalg.norm(V, axis=1) - 1).max() < 1e-6, "vectors are not unit length"
print(f"Index assertions passed: {len(ids)} vectors of dimension {expected_dim}, all unit length (within 1e-6). Embedder: {emb.kind}")

max_text, max_idx = max(len(t) for t in texts), max(len(s) for s in indexed)
sp = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
assert all(len(sp.split_text(t)) == 1 for t in texts) and all(len(sp.split_text(s)) == 1 for s in indexed)
print(f"Longest policy text = {max_text} chars; longest indexed string = {max_idx} chars; splitter(300) leaves all {len(ids)} as single chunks")

q = "how do I get my money refunded"
res = col.query(query_embeddings=[emb.encode([q])[0].tolist()], n_results=3, where={"category": "RF"})
filt = [(i, round(1 - d, 4)) for i, d in zip(res["ids"][0], res["distances"][0])]
print("Collection count:", col.count())
print("Metadata-filtered query (category = RF):", filt)

R = ["## 2. Retrieval index", "",
     f"Every document is indexed as the string `<doc_id>: <text>` (for example `{indexed[0][:60]}...`). Embedder: **{emb.kind}**, "
     f"vector dimension {expected_dim}, normalised embeddings, the same model for documents and queries. Assertions: dimension and unit "
     "length (within 1e-6) pass.", "",
     f"Longest document: **{max_text}** characters for the policy text alone and **{max_idx}** characters for the indexed string. A recursive "
     "character splitter with chunk size 300 returns a single chunk for all 18 documents in both cases, so one document is one chunk. "
     "(Add your reason in your own words: why splitting these short, self-contained policies would only damage them.)", "",
     "Vectors are stored in a persisted ChromaDB collection created with cosine distance (similarity = 1 - distance) and metadata "
     "`{category: <two letters after ZPOL->}`. The folder `chroma_store/` is git-ignored; `scripts/partD_build_index.py` rebuilds it.", "",
     f"Collection count: **{col.count()}**.", "",
     f"Metadata-filtered query `{q}` restricted to `category = RF` (id, similarity): `{filt}`", ""]
open("reports/partD_sections/02_index.md", "w").write("\n".join(R))
print("Wrote reports/partD_sections/02_index.md")