"""
extraction.py — The "Extraction Engine" / Reader (blueprint section 1B).

Production blueprint calls for Docling/PaddleOCR + SciSpacy/MedCAT for
layout-aware OCR and clinical entity linking. Those packages need network
access and GPU-friendly model downloads, which this sandbox does not have,
so this module implements a *stand-in* Reader with the same interface:

    extract_text(path)      -> raw text (pdfminer.six for PDFs, pytesseract
                                + OpenCV for images)
    extract_entities(text)  -> list of entity dicts (regex/heuristic mNER)

Swapping in a real mNER model later only means rewriting `extract_entities`
— every caller (app.py, graphstore.py) is unaffected because they only
depend on the dict shape returned here. See IMPLEMENTATION.md, section
"Upgrading the Extraction Engine".
"""

import re
import cv2
import numpy as np
from pdfminer.high_level import extract_text as pdf_extract_text
import pytesseract
from PIL import Image
from dateutil import parser as date_parser

# --- FR-1: Multi-modal ingestion -------------------------------------------

def extract_text(path, doc_type):
    if doc_type == "pdf":
        try:
            return pdf_extract_text(path) or ""
        except Exception:
            return ""
    else:
        img = cv2.imread(path)
        if img is None:
            return ""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # simple contrast/denoise pass standing in for the blueprint's
        # "OpenCV (image enhancement)" pre-processing step
        gray = cv2.fastNlMeansDenoising(gray, h=10)
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )
        return pytesseract.image_to_string(Image.fromarray(gray))


# --- FR-2 / 1B: rule-based mNER stand-in for MedCAT/SciSpacy ---------------
# Real clinical NER models classify text with a trained model; here we use
# transparent regex heuristics so the whole pipeline is runnable offline.
# NFR-3 (F1 >= 0.85) is a target for the production model, not this stub —
# flagged clearly in IMPLEMENTATION.md so it isn't mistaken for a finished
# clinical-grade component.

# Names that LAB_VALUE_RE already claims — excluded from MED_DOSAGE_RE via a
# negative lookahead so e.g. "Cholesterol 220 mg/dL" isn't ALSO captured as a
# medication called "Cholesterol" (bug found during manual testing: a lab
# result was leaking into the medication list / SOAP plan).
LAB_NAMES = (
    r"HbA1c|Hemoglobin A1c|Glucose|LDL|HDL|Cholesterol|TSH|Creatinine|"
    r"Vitamin D|Hemoglobin|WBC|Platelets|Triglycerides"
)

MED_DOSAGE_RE = re.compile(
    rf"\b(?!(?:{LAB_NAMES})\b)(?P<name>[A-Z][a-zA-Z]{{2,}}(?:in|ol|ide|azole|pril|statin|mycin|cillin)?)\s+"
    r"(?P<value>\d+(?:\.\d+)?)\s?(?P<unit>mg|mcg|g|ml|units?)\b",
    re.IGNORECASE,
)

LAB_VALUE_RE = re.compile(
    rf"(?P<name>{LAB_NAMES})\s*[:=]?\s*"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>%|mg/dL|ng/mL|mIU/L|mmol/L|g/dL|/uL)?",
    re.IGNORECASE,
)

# Matches D/M/Y or D-M-Y style dates, "Month D, YYYY" style, AND ISO
# YYYY-MM-DD (added — the original pattern couldn't match ISO dates at all,
# since \d{1,2} at the start can never match a 4-digit year).
DATE_RE = re.compile(
    r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b"
)

ICD10_RE = re.compile(r"\b[A-TV-Z][0-9][0-9AB](?:\.[0-9A-TV-Z]{1,4})?\b")


def normalize_date(raw_date):
    """Parse any of the date formats DATE_RE can match and return a
    zero-padded ISO YYYY-MM-DD string, so that dates SORT correctly as
    plain strings (bug found during testing: raw strings like '10/06/2024'
    and '15/03/2022' were being sorted alphabetically, putting the newer
    date first — this normalization makes string-sort = chronological-sort).
    Falls back to the raw string if parsing fails, rather than dropping data.
    """
    if not raw_date:
        return raw_date
    # An ISO-shaped string (YYYY-MM-DD / YYYY/MM/DD) is already unambiguous
    # — the year is clearly first. Passing dayfirst=True to dateutil for
    # these anyway silently swaps month and day (e.g. "2024-06-10" -> the
    # wrong "2024-10-06"), which is a bug I hit while testing this exact
    # fix. So: only use dayfirst=True for the genuinely ambiguous D/M/Y
    # style dates; parse ISO-shaped strings with yearfirst instead.
    is_iso_shaped = bool(re.match(r"^\d{4}[/-]\d{1,2}[/-]\d{1,2}$", raw_date))
    try:
        if is_iso_shaped:
            return date_parser.parse(raw_date, yearfirst=True, dayfirst=False).strftime("%Y-%m-%d")
        return date_parser.parse(raw_date, dayfirst=True).strftime("%Y-%m-%d")
    except (ValueError, OverflowError):
        return raw_date

CONDITION_KEYWORDS = [
    "diabetes", "hypertension", "hypothyroidism", "hyperthyroidism", "asthma",
    "arthritis", "depression", "anxiety", "anemia", "obesity",
]


def extract_entities(text, doc_date_hint=None):
    entities = []

    dates_found = [normalize_date(d) for d in DATE_RE.findall(text)]
    primary_date = normalize_date(doc_date_hint) if doc_date_hint else (
        dates_found[0] if dates_found else None
    )

    for m in MED_DOSAGE_RE.finditer(text):
        entities.append({
            "entity_type": "medication",
            "name": m.group("name"),
            "value": m.group("value"),
            "unit": m.group("unit"),
            "bbox": None,  # real bbox requires layout-aware OCR (Docling/PaddleOCR)
            "confidence": 0.6,
            "entity_date": primary_date,
        })

    for m in LAB_VALUE_RE.finditer(text):
        entities.append({
            "entity_type": "lab_value",
            "name": m.group("name"),
            "value": m.group("value"),
            "unit": m.group("unit") or "",
            "bbox": None,
            "confidence": 0.7,
            "entity_date": primary_date,
        })

    for kw in CONDITION_KEYWORDS:
        if re.search(rf"\b{kw}\b", text, re.IGNORECASE):
            entities.append({
                "entity_type": "condition",
                "name": kw.capitalize(),
                "value": None,
                "unit": None,
                "bbox": None,
                "confidence": 0.5,
                "entity_date": primary_date,
            })

    for code in set(ICD10_RE.findall(text)):
        entities.append({
            "entity_type": "icd10",
            "name": code,
            "value": None,
            "unit": None,
            "bbox": None,
            "confidence": 0.5,
            "entity_date": primary_date,
        })

    for d in dates_found:
        entities.append({
            "entity_type": "date",
            "name": "document_date",
            "value": d,
            "unit": None,
            "bbox": None,
            "confidence": 0.9,
            "entity_date": d,
        })

    return entities
