"""
extraction.py — Medical Document Parsing Pipeline (OCR + Clinical NER).

Extracts 5 structured types of clinical data from PDFs and scanned images:
  1. medication  (name, dosage value, unit)
  2. lab_value   (canonical biomarker name, numeric value, unit)
  3. condition   (standardized condition name)
  4. icd10       (ICD-10 diagnostic code)
  5. date        (normalized ISO YYYY-MM-DD date)
"""

import re
import cv2
import numpy as np
from dateutil import parser as date_parser
from pdfminer.high_level import extract_text as pdf_extract_text
from PIL import Image
import pytesseract

# --------------------------------------------------------------------------
# Canonical 12 tracked biomarkers (shared with rag.py & frontend)
# --------------------------------------------------------------------------
BIOMARKERS = [
    "HbA1c",
    "Glucose",
    "LDL",
    "HDL",
    "Cholesterol",
    "TSH",
    "Creatinine",
    "Vitamin D",
    "Hemoglobin",
    "WBC",
    "Platelets",
    "Triglycerides",
]

BIOMARKER_ALIASES = {
    "hemoglobin a1c": "HbA1c",
    "hba1c": "HbA1c",
    "hbalc": "HbA1c",  # common OCR confusion: 1 -> l
    "hbatc": "HbA1c",  # common OCR confusion: 1 -> t
    "hbaic": "HbA1c",  # common OCR confusion: 1 -> i
    "a1c": "HbA1c",
    "fasting glucose": "Glucose",
    "blood glucose": "Glucose",
    "glucose": "Glucose",
    "ldl cholesterol": "LDL",
    "ldl-c": "LDL",
    "ldl": "LDL",
    "hdl cholesterol": "HDL",
    "hdl-c": "HDL",
    "hdl": "HDL",
    "total cholesterol": "Cholesterol",
    "cholesterol": "Cholesterol",
    "tsh": "TSH",
    "thyroid stimulating hormone": "TSH",
    "creatinine": "Creatinine",
    "serum creatinine": "Creatinine",
    "vitamin d": "Vitamin D",
    "25-oh vitamin d": "Vitamin D",
    "hemoglobin": "Hemoglobin",
    "hgb": "Hemoglobin",
    "wbc": "WBC",
    "white blood cell": "WBC",
    "white blood cells": "WBC",
    "platelets": "Platelets",
    "platelet count": "Platelets",
    "triglycerides": "Triglycerides",
}

# Build regex longest-first so "LDL Cholesterol" matches before "Cholesterol"
_LAB_PATTERN = "|".join(
    re.escape(k) for k in sorted(BIOMARKER_ALIASES.keys(), key=len, reverse=True)
)

LAB_VALUE_RE = re.compile(
    rf"\b(?P<name>{_LAB_PATTERN})\b\s*[:=\-]?\s*"
    r"(?P<value>\d{1,5}(?:\.\d{1,3})?)\s*"
    r"(?P<unit>%|mg/dL|ng/mL|mIU/L|mmol/L|g/dL|K/uL|/uL|uIU/mL|10\^3/uL)?",
    re.IGNORECASE,
)

# Common clinical medications + drug suffixes to avoid extracting random words
KNOWN_MEDICATIONS = {
    "metformin", "lisinopril", "atorvastatin", "levothyroxine", "amlodipine",
    "omeprazole", "losartan", "aspirin", "insulin", "warfarin", "albuterol",
    "gabapentin", "sertraline", "simvastatin", "rosuvastatin", "prednisone",
    "amoxicillin", "azithromycin", "ibuprofen", "acetaminophen", "paracetamol",
    "pantoprazole", "glimepiride", "sitagliptin", "empagliflozin", "furosemide",
    "clopidogrel", "montelukast", "cetirizine", "metoprolol", "hydrochlorothiazide",
    "ramipril", "enalapril", "valsartan", "telmisartan", "pravastatin", "ezetimibe",
    "ciprofloxacin", "doxycycline", "fluoxetine", "escitalopram", "alprazolam",
    "lorazepam", "clonazepam", "tramadol", "naproxen", "celecoxib", "diclofenac",
    "esomeprazole", "rabeprazole", "famotidine", "ondansetron", "spironolactone",
    "carvedilol", "bisoprolol", "diltiazem", "verapamil", "digoxin", "apixaban",
    "rivaroxaban", "glipizide", "pioglitazone", "dapagliflozin", "semaglutide",
    "liraglutide", "fluticasone", "budesonide", "salbutamol", "tamsulosin",
    "finasteride", "allopurinol", "colchicine", "levetiracetam", "topiramate",
}

MED_SUFFIX_RE = re.compile(
    r"(?:formin|statin|pril|sartan|prazole|dipine|olol|mycin|cillin|azole|"
    r"mycine|gliptin|flozin|pam|lam|tidine|setron|lukast|mab|nib|vir|zole|xaban|parin)$",
    re.IGNORECASE,
)

MED_STOPLIST = {
    "total", "value", "level", "range", "dose", "dosage", "tablet", "tablets",
    "capsule", "capsules", "daily", "twice", "once", "every", "hours", "hour",
    "page", "date", "time", "report", "patient", "name", "normal", "high", "low",
    "result", "results", "lab", "test", "tests", "blood", "serum", "plasma",
    "urine", "take", "taken", "with", "food", "water", "after", "before",
    "morning", "evening", "night", "weight", "height", "about", "approx",
    "under", "over", "above", "below", "between", "less", "more", "than",
    "maximum", "minimum", "average", "target", "goal", "limit", "reference",
    "cholesterol", "glucose", "creatinine", "hemoglobin", "triglycerides",
    "platelets", "vitamin", "sodium", "potassium", "calcium", "magnesium",
    "protein", "albumin", "bilirubin", "urea", "iron", "ferritin", "zinc",
}

MED_DOSAGE_RE = re.compile(
    r"\b(?P<name>[A-Za-z][A-Za-z\-]{2,})\s+"
    r"(?P<value>\d{1,4}(?:\.\d{1,2})?)\s*"
    r"(?P<unit>mg|mcg|g|ml|units?|iu)\b",
    re.IGNORECASE,
)

DATE_RE = re.compile(
    r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)

LABELED_DATE_RE = re.compile(
    r"(?:report\s*date|date\s*collected|collected|visit\s*date|exam\s*date|date\s*of\s*service|date)"
    r"\s*[:=\-]?\s*"
    r"(?P<date>\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})",
    re.IGNORECASE,
)

# Valid ICD-10-CM shape: Letter (except U) + 2 digits (or digit+AB) + optional .1-4 alnum
ICD10_RE = re.compile(r"\b([A-TV-Z][0-9]{2}(?:\.[0-9A-TV-Z]{1,4})?)\b")

# Ignore short non-clinical codes that happen to look like ICD-10 (e.g., B12, D3, A1)
ICD10_IGNORE_PREFIX = {"ID", "RX", "NO", "PO", "IV", "IM", "PR", "QD", "PT"}

CONDITION_KEYWORDS = [
    ("type 2 diabetes", "Type 2 Diabetes"),
    ("type 1 diabetes", "Type 1 Diabetes"),
    ("prediabetes", "Prediabetes"),
    ("diabetes", "Diabetes"),
    ("essential hypertension", "Essential Hypertension"),
    ("hypertension", "Hypertension"),
    ("hyperlipidemia", "Hyperlipidemia"),
    ("dyslipidemia", "Dyslipidemia"),
    ("hypothyroidism", "Hypothyroidism"),
    ("hyperthyroidism", "Hyperthyroidism"),
    ("asthma", "Asthma"),
    ("copd", "COPD"),
    ("arthritis", "Arthritis"),
    ("depression", "Depression"),
    ("anxiety", "Anxiety"),
    ("anemia", "Anemia"),
    ("obesity", "Obesity"),
    ("chronic kidney disease", "Chronic Kidney Disease"),
    ("heart failure", "Heart Failure"),
    ("migraine", "Migraine"),
    ("gerd", "GERD"),
    ("gastritis", "Gastritis"),
    ("osteoporosis", "Osteoporosis"),
    ("pneumonia", "Pneumonia"),
    ("vitamin d deficiency", "Vitamin D Deficiency"),
]

# --------------------------------------------------------------------------
# OCR / Text Extraction
# --------------------------------------------------------------------------
def extract_text(path, doc_type):
    """Extract text from PDF (pdfminer.six) or scanned image (OpenCV + Tesseract OCR)."""
    if doc_type == "pdf":
        try:
            text = pdf_extract_text(path) or ""
            return text.strip()
        except Exception as exc:
            raise RuntimeError(f"PDF text extraction failed: {exc}") from exc

    img = cv2.imread(path)
    if img is None:
        raise RuntimeError("Could not read image file. Please upload a valid JPG or PNG.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Upscale small/low-res scans to improve Tesseract OCR accuracy
    h, w = gray.shape[:2]
    if max(h, w) < 1400:
        scale = min(2.0, 1400 / max(h, w))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoise + adaptive threshold for crisp black-on-white OCR input
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    processed = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )

    try:
        text = pytesseract.image_to_string(Image.fromarray(processed))
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR binary is not installed or not on PATH. "
            "Install Tesseract to parse JPG/PNG images."
        ) from exc

    return (text or "").strip()


# --------------------------------------------------------------------------
# Normalization Helpers
# --------------------------------------------------------------------------
def canonical_biomarker(raw_name):
    if not raw_name:
        return None
    key = re.sub(r"\s+", " ", raw_name.strip().lower())
    return BIOMARKER_ALIASES.get(key, raw_name.strip())


def normalize_date(raw_date):
    """Convert any supported date format to ISO YYYY-MM-DD so string sorting == chronological sorting."""
    if not raw_date:
        return None
    cleaned = raw_date.strip()
    is_iso = bool(re.match(r"^\d{4}[/-]\d{1,2}[/-]\d{1,2}$", cleaned))
    try:
        if is_iso:
            return date_parser.parse(cleaned, yearfirst=True, dayfirst=False).strftime("%Y-%m-%d")
        return date_parser.parse(cleaned, dayfirst=True).strftime("%Y-%m-%d")
    except (ValueError, OverflowError):
        return None


def _is_plausible_medication(name):
    low = name.lower().strip()
    if low in MED_STOPLIST or len(low) < 4:
        return False
    if low in KNOWN_MEDICATIONS:
        return True
    if MED_SUFFIX_RE.search(low):
        return True
    return False


def _is_plausible_icd10(code, text):
    if not code:
        return False
    # Filter obvious common non-ICD tokens like "ID10" or standalone vitamins like "B12"
    if len(code) <= 3 and code in {"B12", "D3", "C10", "A12"}:
        return False
    # Require either a decimal point (e.g. E11.9, E78.5) OR explicit ICD-10 context near it
    if "." in code:
        return True
    if code[:2] in ICD10_IGNORE_PREFIX:
        return False
    # Allow dotless classic codes like I10, J45, E11 when appearing near "ICD" or in known set
    known_dotless = {"I10", "I11", "I12", "E11", "E10", "E03", "E78", "J45", "J44", "N18", "F32", "F41", "K21"}
    if code in known_dotless:
        return True
    return bool(re.search(rf"icd[\-\s]*10[^\n]{{0,30}}\b{re.escape(code)}\b", text, re.IGNORECASE))


# --------------------------------------------------------------------------
# Clinical Entity Extraction (5 types)
# --------------------------------------------------------------------------
def extract_entities(text, doc_date_hint=None):
    """Extract medications, lab values, conditions, ICD-10 codes, and dates.
    Deduplicates identical entities inside the same document."""
    if not text:
        return []

    entities = []
    seen = set()

    def add(entity):
        key = (
            entity["entity_type"],
            (entity.get("name") or "").lower(),
            str(entity.get("value") or "").lower(),
            (entity.get("unit") or "").lower(),
            entity.get("entity_date") or "",
        )
        if key in seen:
            return
        seen.add(key)
        entities.append(entity)

    # 1. Dates (prefer explicitly labeled document date as primary_date)
    labeled_dates = [
        normalize_date(m.group("date")) for m in LABELED_DATE_RE.finditer(text)
    ]
    labeled_dates = [d for d in labeled_dates if d]

    all_dates = [normalize_date(d) for d in DATE_RE.findall(text)]
    all_dates = [d for d in all_dates if d]

    primary_date = (
        normalize_date(doc_date_hint)
        if doc_date_hint
        else (labeled_dates[0] if labeled_dates else (all_dates[0] if all_dates else None))
    )

    for d in all_dates:
        add({
            "entity_type": "date",
            "name": "document_date",
            "value": d,
            "unit": None,
            "bbox": None,
            "confidence": 0.92,
            "entity_date": d,
        })

    # 2. Lab values (canonicalized across the 12 biomarkers)
    for m in LAB_VALUE_RE.finditer(text):
        canonical = canonical_biomarker(m.group("name"))
        val = m.group("value")
        unit = m.group("unit") or ""
        try:
            fval = float(val)
            # Ignore obvious years mistaken for lab values (e.g. "Glucose 2024")
            if fval >= 1900 and fval <= 2100 and not unit:
                continue
        except ValueError:
            continue
        add({
            "entity_type": "lab_value",
            "name": canonical,
            "value": val,
            "unit": unit,
            "bbox": None,
            "confidence": 0.85 if unit else 0.72,
            "entity_date": primary_date,
        })

    # 3. Medications + dosage (strictly filtered so random words aren't captured)
    for m in MED_DOSAGE_RE.finditer(text):
        med_name = m.group("name").strip()
        if not _is_plausible_medication(med_name):
            continue
        unit = m.group("unit").lower()
        if unit == "unit":
            unit = "units"
        add({
            "entity_type": "medication",
            "name": med_name.capitalize(),
            "value": m.group("value"),
            "unit": unit,
            "bbox": None,
            "confidence": 0.86 if med_name.lower() in KNOWN_MEDICATIONS else 0.7,
            "entity_date": primary_date,
        })

    # 4. Conditions (longest phrases checked first to avoid duplicate substrings)
    lower_text = text.lower()
    matched_conditions = set()
    for phrase, display_name in CONDITION_KEYWORDS:
        if re.search(rf"\b{re.escape(phrase)}\b", lower_text):
            # Skip generic "Diabetes" if "Type 2 Diabetes" / "Type 1 Diabetes" already matched
            if phrase == "diabetes" and (
                "Type 2 Diabetes" in matched_conditions or "Type 1 Diabetes" in matched_conditions
            ):
                continue
            matched_conditions.add(display_name)
            add({
                "entity_type": "condition",
                "name": display_name,
                "value": None,
                "unit": None,
                "bbox": None,
                "confidence": 0.78,
                "entity_date": primary_date,
            })

    # 5. ICD-10 diagnostic codes
    for code in sorted(set(ICD10_RE.findall(text))):
        if not _is_plausible_icd10(code, text):
            continue
        add({
            "entity_type": "icd10",
            "name": code,
            "value": None,
            "unit": None,
            "bbox": None,
            "confidence": 0.75,
            "entity_date": primary_date,
        })

    return entities
