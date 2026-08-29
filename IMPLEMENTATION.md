# Implementation Notes & How to Run

## What this MVP actually is

The full blueprint calls for FastAPI, Docling/PaddleOCR, SciSpacy/MedCAT,
Neo4j or Postgres+AGE, ChromaDB/Qdrant, LangChain + Ollama/Groq, Celery +
Redis, and a Next.js frontend. This build was done in a sandboxed
environment **with no internet access**, so none of those
services/packages could be installed or reached. Rather than produce
non-functional placeholder code, every module below was rewritten against
an **offline-only, already-installed** stack — but with the exact same
responsibilities and function signatures the blueprint describes, so the
architecture is real and the upgrade path is a rewrite of one file at a
time, not a redesign.

**Everything in this repo runs, was tested end-to-end (upload → OCR →
entity extraction → graph → vector search → RAG query → SOAP summary),
and works with no network connection at all.**

### Component-by-component mapping

| Blueprint component | Blueprint's OSS pick | What's implemented here | Why |
|---|---|---|---|
| Web framework | FastAPI + Uvicorn | **Flask** (`backend/app.py`) | `fastapi`/`uvicorn` aren't installable offline; Flask is preinstalled and the route shapes are identical |
| OCR / layout | Docling / PaddleOCR | **pdfminer.six** (PDFs) + **pytesseract + OpenCV** (images), `backend/extraction.py` | Both are offline and preinstalled; no bounding-box layout model available, so `bbox` is `None` for now (see below) |
| Clinical NER | SciSpacy / MedCAT | **Regex/heuristic mNER**, `backend/extraction.py` | No downloadable NLP models offline. Extracts medications+dosage, lab values, conditions (keyword list), dates, ICD-10-shaped codes |
| Knowledge Graph | Neo4j / Postgres+AGE | **networkx**, in-memory per tenant, edges persisted in SQLite, `backend/graphstore.py` | No graph DB server reachable; networkx gives the same node/edge/query model |
| Vector Store | ChromaDB / Qdrant | **TF-IDF + cosine similarity (scikit-learn)**, `backend/vectorstore.py` | No embedding model downloadable; TF-IDF is a transparent, dependency-light semantic-search stand-in |
| RAG orchestration | LangChain/LlamaIndex + Ollama/Groq | **Direct Python orchestration + templated answer composer**, `backend/rag.py` | No LLM reachable (local model download or cloud API both need network). Retrieval (graph facts + vector hits) is real; only the final "write this as a sentence" step is templated |
| Task queue | Celery + Redis | **Synchronous processing** in the upload request | No broker reachable; the upload endpoint still reports `processing_seconds` so you can see it comfortably beats the 30s NFR on a 3-page doc |
| Metadata DB | Postgres, partitioned by UserID | **SQLite**, every table carries `tenant_id` | Same partitioning logic, portable file, zero setup |
| Frontend | Next.js + Tailwind + Tremor | **Single static HTML page** (`frontend/index.html`), vanilla JS + Chart.js from CDN | No `npm install` possible offline; this needs zero build step and covers upload, entity confirmation, trend chart, RAG Q&A, SOAP summary, graph snapshot |

Nothing here is hidden — every stand-in has a comment block at the top of
its file explaining what it replaces and pointing back to this doc.

---

## How to run it

### Requirements
- Python 3.10+
- `tesseract-ocr` installed on your system (for scanned image uploads —
  PDF text extraction works without it)
  - macOS: `brew install tesseract`
  - Ubuntu/Debian: `sudo apt install tesseract-ocr`
  - Windows: install from the [Tesseract UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki) and ensure it's on PATH

### Steps

```bash
# 1. Go into the project
cd careergraph-ai/backend

# 2. (Recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
python3 app.py
```

You should see:

```
CareGraph AI backend running at http://127.0.0.1:5000
```

### Steps implemented in this build

1. `db.py` — created the multi-tenant SQLite schema (`users`, `documents`,
   `entities`, `graph_edges`) with every table carrying a `tenant_id`.
2. `extraction.py` — built the offline OCR wrapper (pdfminer for PDFs,
   OpenCV pre-processing + pytesseract for images) and the regex-based
   medication/lab-value/condition/date/ICD-10 extractor.
3. `graphstore.py` — built the per-tenant knowledge graph on top of
   networkx, plus a simple auto-linker (`MEDICATION -TREATS-> CONDITION`,
   `LAB -MEASURED_ON-> DATE`) and the temporal-trend query used by FR-4.
4. `vectorstore.py` — built TF-IDF-based semantic search over a tenant's
   processed documents.
5. `rag.py` — wired graph-trend lookups + vector search into a single
   `answer_query()` call, plus a SOAP-format `consult_summary()`.
6. `app.py` — exposed all of the above as a Flask API, with every route
   (except account creation) requiring an `X-API-Key` header that's
   resolved to a `tenant_id`, enforcing FR-5 data isolation at the
   framework level.
7. `frontend/index.html` — built a single-page dashboard: account
   creation, file upload with live status, a document list, an entity
   verification table (FR-2), a trend chart powered by Chart.js (FR-4), a
   Q&A box that shows sources (FR-3), a SOAP consult summary panel, and a
   knowledge-graph snapshot panel.
8. Tested the full pipeline end-to-end with a generated sample PDF
   (medication, lab value, condition, date) through every endpoint,
   including the 401 rejection when no API key is supplied.

### Using it

1. Open **http://127.0.0.1:5000** in a browser.
2. Click **"Create / Reset Demo Account"** — this calls `POST /api/users`
   and stores your API key in `localStorage`.
3. Upload a PDF or image report — it's OCR'd, entities are extracted, and
   a knowledge graph is built automatically.
4. Confirm/correct extracted entities in the table (FR-2).
5. Pick a biomarker and click **Show Trend** — this auto-charts it once
   ≥2 data points exist (FR-4). Upload a second report with a later date
   for the same biomarker to see the line populate.
6. Ask a question in the Q&A box — the answer cites its source document
   (FR-3).
7. Generate the SOAP consult summary for the doctor-facing view.

### API reference (all routes except `/api/users` require `X-API-Key`)

| Method | Route | Purpose |
|---|---|---|
| POST | `/api/users` | create a tenant, returns `api_key` |
| POST | `/api/documents` | upload + process a PDF/JPG/PNG (multipart `file`) |
| GET | `/api/documents` | list this tenant's documents |
| GET | `/api/entities?type=` | list extracted entities, optional type filter |
| POST | `/api/entities/<id>/confirm` | confirm (optionally correct) an entity |
| GET | `/api/trend/<biomarker>` | time series for a biomarker |
| POST | `/api/query` | RAG Q&A, body `{"query": "..."}` |
| GET | `/api/consult-summary` | SOAP-format summary |
| GET | `/api/graph-summary` | node/edge counts by type |
| GET | `/api/health` | health check |

---

## Upgrading each stand-in to the production stack

Once you have normal internet access, each swap below only touches one
file — nothing else in the codebase needs to change, because every module
keeps the same function signatures its callers already depend on.

### Swapping Flask for FastAPI
Reimplement `app.py`'s routes with `@app.get`/`@app.post` decorators and
Pydantic request/response models; keep `db.py`, `extraction.py`,
`graphstore.py`, `vectorstore.py`, `rag.py` untouched. Run with
`uvicorn app:app --reload`.

### Upgrading the Extraction Engine
Replace the body of `extract_text()`/`extract_entities()` in
`extraction.py` with Docling or PaddleOCR for layout-aware OCR (this also
gets you real `bbox` coordinates for FR-3's "deep link to the bounding
box"), and SciSpacy/MedCAT for clinical entity linking against a proper
ontology (UMLS/SNOMED) instead of the current regex list. Keep returning
the same list-of-dicts shape (`entity_type`, `name`, `value`, `unit`,
`bbox`, `confidence`, `entity_date`).

### Upgrading the Knowledge Graph
Point `graphstore.py` at Neo4j Community Edition (via the `neo4j` Python
driver) or Postgres+Apache AGE, translating `build_tenant_graph` and
`find_trend` into Cypher queries filtered by `tenant_id`. Keep
`auto_link_document_entities` as the place where you'd plug in a real
clinical-ontology-driven relationship extractor instead of the current
same-document heuristic.

### Upgrading the Vector Store
Replace TF-IDF in `vectorstore.py` with real embeddings (e.g.
`sentence-transformers` or an API embedding model) stored in
ChromaDB/Qdrant with HNSW indexing. Keep the `search(tenant_id, query,
top_k)` → `[{doc_id, filename, score, snippet}]` contract.

### Wiring in a real LLM
In `rag.py`, replace `compose_answer()` with a call to your LLM
(Ollama running Mistral/Llama 3 locally, or Groq/HF Inference in the
cloud), passing `graph_facts` and `vector_hits` as context in the prompt.
Everything upstream of that call (retrieval, source tracking) is already
production-shaped.

### Adding the async task queue
Wrap the processing block inside `POST /api/documents` in `app.py` into a
Celery task, push it to Redis, and return `{"status": "queued"}`
immediately; have the frontend poll `GET /api/documents` for the status
transition to `done`.

### Moving to Postgres
Point `db.py`'s `get_conn()` at `psycopg2`/SQLAlchemy instead of
`sqlite3`; the schema (including the `tenant_id` partition key) carries
over directly — add a real index on `tenant_id` for each table.

### Building the real frontend
Rebuild `frontend/index.html`'s views in Next.js + Tailwind + Tremor,
calling the same API routes. The "Simple Mode" for elderly patients,
Whisper voice input, the scrollable health timeline, and the
weight-vs-dosage correlation overlay described in the blueprint's UX
section aren't implemented in this static-HTML MVP and are the next
frontend milestones.

---

## Known limitations of this MVP (by design, given the offline constraint)

- `bbox` is always `null` — no layout-aware OCR model was available, so
  FR-3's "deep link to bounding box" currently only links to the source
  *document*, not a specific region on the page.
- The regex-based mNER (medications/labs/conditions) will miss anything
  outside its keyword/pattern list and isn't clinically validated —
  it's a functional stand-in, not a diagnostic-grade NER model. Don't use
  it for real medical decisions.
- The RAG "LLM" step is templated, not generative — it composes a
  sentence from retrieved facts rather than reasoning freely over them.
- No encryption at rest is implemented (NFR-1 is optional in the
  blueprint; flagged here as not yet built).
- Single-process, synchronous, SQLite-backed — fine for local/demo use,
  not for the concurrent multi-user load the production scaling section
  describes.
