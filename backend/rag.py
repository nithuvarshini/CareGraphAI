"""
rag.py — Graph + TF-IDF Retrieval Reasoning, Source-Cited Q&A & SOAP Summaries.

Combines NetworkX temporal biomarker queries (12 tracked biomarkers) with
TF-IDF cosine document retrieval to produce clear, grounded answers with
exact source citations (FR-3) and doctor-ready SOAP consult summaries.
"""

import db
import extraction
import graphstore
import vectorstore

BIOMARKER_HINTS = extraction.BIOMARKERS

ICD10_TO_CONDITION = {
    "E78.5": "Hyperlipidemia",
    "E78.2": "Mixed Hyperlipidemia",
    "E11.9": "Type 2 Diabetes",
    "E11.65": "Type 2 Diabetes with Hyperglycemia",
    "E10.9": "Type 1 Diabetes",
    "E03.9": "Hypothyroidism",
    "E05.90": "Hyperthyroidism",
    "E55.9": "Vitamin D Deficiency",
    "I10": "Essential Hypertension",
    "J45.9": "Asthma",
    "J45.909": "Asthma",
    "J44.9": "COPD",
    "N18.9": "Chronic Kidney Disease",
    "D64.9": "Anemia",
    "E66.9": "Obesity",
    "F32.9": "Depression",
    "F41.9": "Anxiety",
    "K21.9": "GERD",
}


def _detect_biomarker(query):
    low = query.lower()
    # Check aliases longest-first (e.g. "hemoglobin a1c" before "hemoglobin")
    for alias in sorted(extraction.BIOMARKER_ALIASES.keys(), key=len, reverse=True):
        if alias in low:
            return extraction.BIOMARKER_ALIASES[alias]
    return None


def _is_med_query(query):
    low = query.lower()
    return any(w in low for w in ("medication", "medicine", "meds", "drug", "prescription", "taking", "dose", "dosage"))


def _is_condition_query(query):
    low = query.lower()
    return any(w in low for w in ("condition", "diagnosis", "diagnoses", "disease", "icd", "problem", "flagged"))


def _is_lab_query(query):
    low = query.lower()
    return any(w in low for w in ("lab", "result", "biomarker", "blood test", "all labs", "latest report"))


def _dedup_labs(labs):
    seen = set()
    out = []
    for l in labs:
        canon = extraction.canonical_biomarker(l.get("name")) or l.get("name")
        key = (canon, str(l.get("value")), (l.get("unit") or "").lower(), l.get("entity_date") or "")
        if key not in seen:
            seen.add(key)
            copy = dict(l)
            copy["name"] = canon
            out.append(copy)
    out.sort(key=lambda x: x.get("entity_date") or "")
    return out


def _collect_conditions(entities):
    names = {e["name"] for e in entities if e["entity_type"] == "condition" and e.get("name")}
    for e in entities:
        if e["entity_type"] == "icd10" and e.get("name") in ICD10_TO_CONDITION:
            names.add(ICD10_TO_CONDITION[e["name"]])
    return sorted(names)


def _collect_meds(entities):
    meds = set()
    for e in entities:
        if e["entity_type"] == "medication" and e.get("name"):
            val = e.get("value") or ""
            unit = e.get("unit") or ""
            meds.add(f"{e['name']} {val}{unit}".strip())
    return sorted(meds)


def answer_query(tenant_id, query):
    biomarker = _detect_biomarker(query)
    trend = graphstore.find_trend(tenant_id, biomarker) if biomarker else []
    vector_hits = vectorstore.search(tenant_id, query, top_k=3)
    entities = db.list_entities(tenant_id)

    answer = compose_answer(query, biomarker, trend, vector_hits, entities)

    return {
        "answer": answer,
        "biomarker_detected": biomarker,
        "trend_points": trend,
        "sources": [
            {
                "doc_id": h["doc_id"],
                "filename": h["filename"],
                "score": h["score"],
                "snippet": h["snippet"],
            }
            for h in vector_hits
        ],
    }


def compose_answer(query, biomarker, trend, vector_hits, entities):
    parts = []

    if biomarker:
        if len(trend) >= 2:
            first, last = trend[0], trend[-1]
            delta = round(last["value"] - first["value"], 2)
            if delta > 0:
                direction = f"increased by {delta}{last['unit']}"
            elif delta < 0:
                direction = f"decreased by {abs(delta)}{last['unit']}"
            else:
                direction = "remained unchanged"
            parts.append(
                f"Your {biomarker} {direction}, moving from {first['raw_value']}{first['unit']} "
                f"on {first['date']} to {last['raw_value']}{last['unit']} on {last['date']} "
                f"across {len(trend)} recorded readings."
            )
        elif len(trend) == 1:
            p = trend[0]
            parts.append(
                f"I found 1 recorded {biomarker} reading: {p['raw_value']}{p['unit']} on {p['date']} "
                f"(from \"{p['filename']}\"). Upload another dated report to plot a trend line."
            )
        else:
            parts.append(f"No recorded values for {biomarker} were found in your uploaded reports yet.")

    if _is_med_query(query):
        meds = _collect_meds(entities)
        if meds:
            parts.append("Recorded medications: " + ", ".join(meds) + ".")
        else:
            parts.append("No medications have been extracted from your reports yet.")

    if _is_condition_query(query):
        conds = _collect_conditions(entities)
        icd_codes = sorted({e["name"] for e in entities if e["entity_type"] == "icd10" and e.get("name")})
        if conds:
            line = "Identified conditions: " + ", ".join(conds)
            if icd_codes:
                line += f" (ICD-10: {', '.join(icd_codes)})"
            parts.append(line + ".")
        elif icd_codes:
            parts.append("Extracted ICD-10 codes: " + ", ".join(icd_codes) + ".")
        else:
            parts.append("No conditions or ICD-10 codes have been flagged in your reports yet.")

    if not biomarker and not _is_med_query(query) and not _is_condition_query(query) and _is_lab_query(query):
        labs = _dedup_labs([e for e in entities if e["entity_type"] == "lab_value"])
        if labs:
            latest = labs[-8:]
            parts.append(
                "Latest lab values: "
                + "; ".join(f"{l['name']} {l['value']}{l['unit']} ({l['entity_date'] or 'date unknown'})" for l in latest)
                + "."
            )

    if vector_hits:
        top = vector_hits[0]
        parts.append(
            f"Best matching source: \"{top['filename']}\" (relevance {top['score']:.2f})."
        )
    elif not parts:
        parts.append(
            "I couldn't find matching records in your account yet. "
            "Upload a PDF or scanned medical report to get started."
        )

    return " ".join(parts)


def consult_summary(tenant_id):
    """Generate a doctor-ready SOAP-format clinical summary."""
    docs = [d for d in db.list_documents(tenant_id) if d["status"] == "done"]
    entities = db.list_entities(tenant_id)
    labs = _dedup_labs([e for e in entities if e["entity_type"] == "lab_value"])
    meds = _collect_meds(entities)
    conditions = _collect_conditions(entities)
    icd10s = sorted({e["name"] for e in entities if e["entity_type"] == "icd10" and e.get("name")})

    confirmed_count = sum(1 for e in entities if e.get("confirmed"))
    total_count = len(entities)

    if docs:
        dates = sorted({e["entity_date"] for e in entities if e.get("entity_date")})
        span = f" spanning {dates[0]} to {dates[-1]}" if len(dates) >= 2 else (f" dated {dates[0]}" if dates else "")
        subjective = (
            f"Summary compiled from {len(docs)} uploaded patient report(s){span}. "
            f"{confirmed_count} of {total_count} extracted clinical entities verified by patient."
        )
    else:
        subjective = "No processed patient reports available yet."

    objective = (
        "; ".join(
            f"{l['name']}: {l['value']}{l['unit']} ({l['entity_date'] or 'date unknown'})"
            for l in labs[-15:]
        )
        or "No lab values recorded."
    )

    assessment_parts = []
    if conditions:
        assessment_parts.append(", ".join(conditions))
    if icd10s:
        assessment_parts.append(f"ICD-10 codes: {', '.join(icd10s)}")
    assessment = " | ".join(assessment_parts) if assessment_parts else "No conditions flagged."

    plan = ", ".join(meds) if meds else "No medications recorded."

    return {
        "subjective": subjective,
        "objective": objective,
        "assessment": assessment,
        "plan": plan,
        "source_documents": [d["filename"] for d in docs],
        "verified_entities": confirmed_count,
        "total_entities": total_count,
        "labs_table": [
            {
                "name": l["name"],
                "value": l["value"],
                "unit": l.get("unit") or "",
                "date": l.get("entity_date") or "Unknown",
                "confirmed": bool(l.get("confirmed")),
            }
            for l in labs
        ],
    }
