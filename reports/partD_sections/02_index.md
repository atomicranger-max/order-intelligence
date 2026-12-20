## 2. Retrieval index

Every document is indexed as the string `<doc_id>: <text>` (for example `ZPOL-RF-01: Refunds for wrong or missing items are approved ...`). Embedder: **sentence-transformers all-MiniLM-L6-v2**, vector dimension 384, normalised embeddings, the same model for documents and queries. Assertions: dimension and unit length (within 1e-6) pass.

Longest document: **130** characters for the policy text alone and **142** characters for the indexed string. A recursive character splitter with chunk size 300 returns a single chunk for all 18 documents in both cases, so one document is one chunk. (Add your reason in your own words: why splitting these short, self-contained policies would only damage them.)

Vectors are stored in a persisted ChromaDB collection created with cosine distance (similarity = 1 - distance) and metadata `{category: <two letters after ZPOL->}`. The folder `chroma_store/` is git-ignored; `scripts/partD_build_index.py` rebuilds it.

Collection count: **18**.

Metadata-filtered query `how do I get my money refunded` restricted to `category = RF` (id, similarity): `[('ZPOL-RF-02', 0.4262), ('ZPOL-RF-01', 0.4258), ('ZPOL-RF-03', 0.379)]`
