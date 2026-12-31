"""
vectorstore.py — Tenant-isolated TF-IDF cosine similarity retrieval.

Returns ranked matching documents along with the most relevant excerpt
matching the user's query terms for transparent source citation (FR-3).
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import db


def _best_snippet(text, query, max_len=280):
    """Pick the sentence/line window with the most query-term overlap."""
    if not text:
        return ""
    clean_text = re.sub(r"\s+", " ", text).strip()
    query_terms = [
        t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2
    ]
    if not query_terms:
        return clean_text[:max_len]

    chunks = re.split(r"(?<=[.!?\n])\s+", text)
    best_chunk = ""
    best_score = -1

    for chunk in chunks:
        c_clean = re.sub(r"\s+", " ", chunk).strip()
        if not c_clean:
            continue
        low = c_clean.lower()
        score = sum(1 for t in query_terms if t in low)
        if score > best_score:
            best_score = score
            best_chunk = c_clean

    snippet = best_chunk if best_score > 0 else clean_text
    if len(snippet) > max_len:
        return snippet[: max_len - 1].rstrip() + "…"
    return snippet


def search(tenant_id, query, top_k=5):
    docs = [d for d in db.list_documents(tenant_id) if d["status"] == "done"]
    if not docs or not query.strip():
        return []

    conn = db.get_conn()
    texts, meta = [], []
    for d in docs:
        row = conn.execute(
            "SELECT raw_text FROM documents WHERE tenant_id=? AND doc_id=?",
            (tenant_id, d["doc_id"]),
        ).fetchone()
        raw = (row["raw_text"] if row else "") or ""
        if raw.strip():
            texts.append(raw)
            meta.append(d)
    conn.close()

    if not texts:
        return []

    corpus = texts + [query]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return []

    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = sorted(zip(meta, texts, sims), key=lambda x: x[2], reverse=True)

    results = []
    for m, text, score in ranked[:top_k]:
        if score <= 0:
            continue
        results.append({
            "doc_id": m["doc_id"],
            "filename": m["filename"],
            "score": round(float(score), 4),
            "snippet": _best_snippet(text, query),
        })
    return results
