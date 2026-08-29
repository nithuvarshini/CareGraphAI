"""
vectorstore.py — semantic-search half of "The Brain" (blueprint 1C).

Production blueprint calls for ChromaDB/Qdrant storing dense embeddings
(HNSW indexing, section 4). Those need a running vector-DB service or a
downloaded embedding model, neither available offline in this sandbox.
This module keeps the same interface (`index_document`, `search`) but
uses scikit-learn TF-IDF vectors + cosine similarity as a transparent,
dependency-light stand-in for dense semantic embeddings. See
IMPLEMENTATION.md, "Upgrading the Vector Store", for the swap-in path.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import db


def search(tenant_id, query, top_k=5):
    docs = db.list_documents(tenant_id)
    docs = [d for d in docs if d["status"] == "done"]
    if not docs:
        return []

    conn = db.get_conn()
    texts, meta = [], []
    for d in docs:
        row = conn.execute(
            "SELECT raw_text FROM documents WHERE doc_id=?", (d["doc_id"],)
        ).fetchone()
        texts.append(row["raw_text"] or "")
        meta.append(d)
    conn.close()

    corpus = texts + [query]
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return []  # empty vocabulary (e.g. no processed docs yet)

    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = sorted(zip(meta, texts, sims), key=lambda x: x[2], reverse=True)

    results = []
    for m, text, score in ranked[:top_k]:
        if score <= 0:
            continue
        snippet = text[:400].replace("\n", " ")
        results.append({
            "doc_id": m["doc_id"],
            "filename": m["filename"],
            "score": round(float(score), 4),
            "snippet": snippet,
        })
    return results
