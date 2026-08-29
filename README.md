# CareGraph AI

Turning unstructured medical paperwork (PDFs, scanned lab reports, photos of
prescriptions) into a structured, queryable **Knowledge Graph** of a
patient's health history — privacy-first, and built as a decoupled,
event-driven pipeline so heavy processing never blocks the UI.

This repository contains a **fully runnable MVP** of the architecture below,
plus notes on exactly which pieces are production-grade already and which
are stand-ins to be swapped in when you have normal internet access (see
`IMPLEMENTATION.md`).

---

## 1. Core Modules & Architecture

**A. Ingestion & Pre-processing** — secure upload, PDF/JPG→PNG normalization,
image enhancement.

**B. Extraction Engine ("The Reader")** — Hybrid OCR + Medical Named Entity
Recognition (mNER). Pulls out Medications, Dosages, Lab Values, Dates, and
ICD-10 codes, with layout awareness to tell a header apart from a lab
result.

**C. Knowledge Graph & Vector Storage ("The Brain")** — dual storage:

- **Graph**: relationships like `Medication -TREATS-> Condition`
- **Vector DB**: semantic embeddings of report text for RAG retrieval

**D. RAG Reasoning & Temporal Layer** — orchestrates an LLM to query both
the Graph (trends/logic) and the Vector DB (specific details), including
**Temporal Reasoning** — e.g. comparing a 2022 report to a 2024 report.

**E. Frontend Dashboard** — visualizes the "Health Story" and hosts the
Q&A interface.

```
 Upload ──▶ Ingestion ──▶ Extraction Engine ──▶ Knowledge Graph
                                    │                  │
                                    ▼                  ▼
                              Vector Store  ◀──── RAG Layer ──▶ Dashboard / Q&A
```

---

## 2. Functional & Non-Functional Requirements

| ID | Functional Requirement |
|----|--------------------------|
| FR-1 | Multi-modal upload: PDF, JPEG, PNG |
| FR-2 | Entity verification: user confirms/corrects extracted values before they're committed to the graph |
| FR-3 | Source traceability: every AI answer links back to its source document |
| FR-4 | Temporal analysis: auto-generate a line chart once ≥2 data points exist for a biomarker |
| FR-5 | Data isolation: cryptographically isolated tenant per user — no cross-user leakage into context or vector space |

| ID | Non-Functional Requirement |
|----|--------------------------|
| NFR-1 | Privacy: optional zero-knowledge / user-supplied encryption key |
| NFR-2 | Performance: OCR→Graph pipeline completes within 30s for a 3-page doc |
| NFR-3 | Accuracy: clinical NER ≥ 0.85 F1 on standard clinical datasets |
| NFR-4 | Availability: 99.5% uptime target via containerized health checks |

---

## 3. UX for Every User Type

- **Elderly / non-technical patients** — voice-first queries, high-contrast
  "Simple Mode" with plain-language status cards, guided chat onboarding.
- **Power users / chronic-disease patients** — scrollable health timeline,
  a correlation engine to overlay two variables (e.g. weight vs. dosage).
- **Doctors / consultants** — an auto-generated SOAP-format consult summary,
  with evidence markers linking a trend to the underlying report thumbnail.

---

## 4. Scalability & Infrastructure

- **Async processing**: Celery + Redis task queue so a 20-page upload
  doesn't block the API; the Extraction Engine scales as separate worker
  containers.
- **Database scaling**: Postgres partitioned by `UserID`; graph either
  per-user or a UserID-labelled global graph; vectors indexed with HNSW
  for sub-second retrieval at scale.
- **Bootstrap-cost stack**: Render/Railway for deploy, Supabase for
  Postgres+vectors, Groq/HF Inference for LLM calls, Cloudflare R2 for
  zero-egress-fee document storage.

**Architect's note**: the real moat isn't the LLM — it's the Knowledge
Graph. A generic model can read one document; only a graph reliably tracks
that *Medicine A was stopped in 2021 because Symptom B appeared, which
links to a Lab Value C spike in 2024*. Logic-based graph queries are what
make the clinical reasoning trustworthy.

---

## Repository layout

```
careergraph-ai/
├── backend/
│   ├── app.py          # API routes (Ingestion + orchestration)
│   ├── db.py            # Multi-tenant SQLite storage
│   ├── extraction.py    # OCR + rule-based mNER ("The Reader")
│   ├── graphstore.py     # Knowledge Graph (networkx)
│   ├── vectorstore.py   # Semantic search (TF-IDF)
│   ├── rag.py            # RAG Reasoning & Temporal Layer
│   └── requirements.txt
├── frontend/
│   └── index.html        # Dashboard + Q&A UI (no build step)
├── data/                 # SQLite DB + uploaded files (created at runtime)
└── IMPLEMENTATION.md      # what's built, how to run, how to upgrade
```

Start here → **`IMPLEMENTATION.md`** for exact run instructions and a
mapping of every blueprint component to what's implemented in this MVP vs.
what you'd swap in for a full production deployment.
