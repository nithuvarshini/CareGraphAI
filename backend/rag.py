"""
rag.py — RAG Reasoning & Temporal Layer (blueprint 1D).

Production blueprint orchestrates a local/private LLM (Ollama running
Mistral/Llama 3) or a cloud endpoint (Groq) via LangChain/LlamaIndex to
read the Graph + Vector store and produce an answer. This sandbox has no
network egress, so no LLM API can be called. Instead this module wires
the SAME retrieval steps (graph query + vector search) into a templated
answer composer, so the orchestration logic and FR-3 (source
traceability) are fully real and testable — only the final "write a
natural-language answer" step is a template rather than an LLM call.

To go to production: replace `compose_answer()` with a call to your LLM
of choice (see IMPLEMENTATION.md, "Wiring in a Real LLM") — the retrieved
`graph_facts` and `vector_hits` are already exactly the context you'd
pass into that prompt.
"""

import re
import graphstore
import vectorstore
import db

BIOMARKER_HINTS = [
    "HbA1c", "Glucose", "LDL", "HDL", "Cholesterol", "TSH", "Creatinine",
    "Vitamin D", "Hemoglobin", "WBC", "Platelets", "Triglycerides",
]

# Small lookup so the SOAP "Assessment" line can turn an already-extracted
# ICD-10 code into a readable condition name, instead of only relying on
# CONDITION_KEYWORDS (extraction.py). Fixes a real gap found during testing:
# a document had ICD-10 E78.5 (hyperlipidemia) extracted correctly, but the
# summary still said "No conditions flagged" because "hyperlipidemia" wasn't
# in the keyword list. Not exhaustive — extend as needed, or replace with a
# real ICD-10 lookup table/API when upgrading past the offline MVP stage.
ICD10_TO_CONDITION = {
    "E78.5": "Hyperlipidemia",
    "E11.9": "Type 2 Diabetes Mellitus",
    "I10": "Essential Hypertension",
    "E03.9": "Hypothyroidism",
    "J45.9": "Asthma",
}


def _detect_biomarker(query):
    for b in BIOMARKER_HINTS:
        if b.lower() in query.lower():
            return b
    return None


def answer_query(tenant_id, query):
    biomarker = _detect_biomarker(query)
    graph_facts = []
    trend = []

    if biomarker:
        trend = graphstore.find_trend(tenant_id, biomarker)
        if len(trend) >= 2:
            graph_facts.append(
                f"{biomarker} has {len(trend)} recorded points: "
                + ", ".join(f"{p['date']}={p['value']}{p['unit']}" for p in trend)
            )

    vector_hits = vectorstore.search(tenant_id, query, top_k=3)

    answer = compose_answer(query, biomarker, trend, vector_hits)

    return {
        "answer": answer,
        "biomarker_detected": biomarker,
        "trend_points": trend,          # feeds FR-4 auto line-chart
        "sources": [                    # FR-3: source traceability
            {"doc_id": h["doc_id"], "filename": h["filename"], "score": h["score"]}
            for h in vector_hits
        ],
    }


def compose_answer(query, biomarker, trend, vector_hits):
    parts = []

    if biomarker and len(trend) >= 2:
        first, last = trend[0], trend[-1]
        direction = "unchanged"
        try:
            if float(last["value"]) > float(first["value"]):
                direction = "increased"
            elif float(last["value"]) < float(first["value"]):
                direction = "decreased"
        except ValueError:
            pass
        parts.append(
            f"Looking at your records, {biomarker} {direction} from {first['value']}"
            f"{first['unit']} on {first['date']} to {last['value']}{last['unit']} "
            f"on {last['date']} ({len(trend)} data points found)."
        )
    elif biomarker:
        parts.append(f"I found fewer than 2 recorded values for {biomarker}, so a trend line isn't available yet.")

    if vector_hits:
        top = vector_hits[0]
        parts.append(
            f"The most relevant document is \"{top['filename']}\" "
            f"(similarity {top['score']}); you can open it to see the exact source."
        )
    elif not biomarker:
        parts.append("I couldn't find any processed documents matching that question yet.")

    return " ".join(parts) if parts else "I don't have enough data yet to answer that — try uploading a report first."


def consult_summary(tenant_id):
    """'Consult Summary' for doctors — SOAP-format one-pager (blueprint,
    UX section, Medical Doctors)."""
    entities = db.list_entities(tenant_id)
    meds = [e for e in entities if e["entity_type"] == "medication"]
    conditions = [e for e in entities if e["entity_type"] == "condition"]
    labs = [e for e in entities if e["entity_type"] == "lab_value"]
    icd10s = [e for e in entities if e["entity_type"] == "icd10"]

    subjective = "Patient-provided documents processed via CareGraph AI ingestion."
    # de-dup lab readings on (name, value, unit, date) — repeated uploads of
    # the same report, or overlapping OCR passes, were producing duplicate
    # lines in the Objective section.
    seen = set()
    dedup_labs = []
    for l in labs:
        key = (l["name"], l["value"], l["unit"], l["entity_date"])
        if key not in seen:
            seen.add(key)
            dedup_labs.append(l)
    objective = "; ".join(
        f"{l['name']}: {l['value']}{l['unit']} ({l['entity_date'] or 'date unknown'})"
        for l in dedup_labs[-10:]
    ) or "No lab values recorded."

    # Condition names come from two sources now: the keyword list
    # (extraction.py CONDITION_KEYWORDS) AND any ICD-10 code we can map to a
    # readable name — previously only the keyword list was used, so codes
    # like E78.5 (hyperlipidemia) were extracted but never surfaced here.
    condition_names = {c["name"] for c in conditions}
    condition_names |= {
        ICD10_TO_CONDITION[code["name"]]
        for code in icd10s
        if code["name"] in ICD10_TO_CONDITION
    }
    assessment = ", ".join(sorted(condition_names)) or "No conditions flagged."
    plan = ", ".join(sorted({f"{m['name']} {m['value']}{m['unit']}" for m in meds})) or "No medications recorded."

    return {
        "subjective": subjective,
        "objective": objective,
        "assessment": assessment,
        "plan": plan,
    }
