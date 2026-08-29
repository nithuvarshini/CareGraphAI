"""
app.py — API Engine (blueprint 1A "Ingestion" + orchestration glue).

NOTE ON WEB FRAMEWORK: the blueprint specifies FastAPI + Uvicorn. This
sandbox environment does not have network access to `pip install`
anything not already present, and fastapi/uvicorn are not preinstalled
here. Flask *is* preinstalled and offline-runnable, so this MVP uses
Flask with the exact same route shapes FastAPI would have — moving to
FastAPI later is a mechanical rewrite (see IMPLEMENTATION.md, "Swapping
Flask for FastAPI"), not a redesign.

Endpoints implement:
  FR-1 Multi-modal upload      -> POST /api/documents
  FR-2 Entity verification     -> GET/POST /api/entities
  FR-3 Source traceability     -> included in /api/query response
  FR-4 Temporal analysis       -> GET /api/trend/<biomarker>
  FR-5 Data isolation          -> every route requires X-API-Key -> tenant_id
"""

import os
import time
import uuid
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import db
import extraction
import graphstore
import vectorstore
import rag

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXT = {"pdf": "pdf", "jpg": "image", "jpeg": "image", "png": "image"}

app = Flask(__name__, static_folder="../frontend", static_url_path="")


# --------------------------------------------------------------------------
# FR-5: Data Isolation — resolve tenant strictly from API key on every call
# --------------------------------------------------------------------------
def current_tenant():
    api_key = request.headers.get("X-API-Key") or request.args.get("api_key")
    if not api_key:
        return None
    return db.get_tenant_by_key(api_key)


def require_tenant():
    tenant = current_tenant()
    if not tenant:
        return None, (jsonify({"error": "Missing or invalid API key"}), 401)
    return tenant, None


# --------------------------------------------------------------------------
# Onboarding
# --------------------------------------------------------------------------
@app.route("/api/users", methods=["POST"])
def create_user():
    body = request.get_json(force=True, silent=True) or {}
    name = body.get("display_name", "New Patient")
    user = db.create_user(name)
    return jsonify(user), 201


# --------------------------------------------------------------------------
# FR-1: Multi-modal upload  (goes to Celery/Redis queue in production;
# processed synchronously here since there is no broker in this sandbox —
# see IMPLEMENTATION.md "Adding the Async Task Queue")
# --------------------------------------------------------------------------
@app.route("/api/documents", methods=["POST"])
def upload_document():
    tenant, err = require_tenant()
    if err:
        return err

    if "file" not in request.files:
        return jsonify({"error": "No file part named 'file'"}), 400

    f = request.files["file"]
    filename = secure_filename(f.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXT:
        return jsonify({"error": f"Unsupported file type '.{ext}'. Allowed: pdf, jpg, jpeg, png"}), 400

    doc_type = "pdf" if ext == "pdf" else "image"
    doc_id = db.insert_document(tenant["tenant_id"], filename, doc_type)

    stored_name = f"{doc_id}_{filename}"
    stored_path = os.path.join(UPLOAD_DIR, stored_name)
    f.save(stored_path)

    db.update_document(doc_id, status="processing")
    t0 = time.time()
    try:
        text = extraction.extract_text(stored_path, doc_type)
        entities = extraction.extract_entities(text)
        db.insert_entities(tenant["tenant_id"], doc_id, entities)
        db.update_document(
            doc_id, status="done", raw_text=text, processed_at=time.time()
        )
        graphstore.auto_link_document_entities(tenant["tenant_id"], doc_id)
    except Exception as exc:
        db.update_document(doc_id, status="failed", processed_at=time.time())
        return jsonify({"error": f"Processing failed: {exc}", "doc_id": doc_id}), 500

    elapsed = round(time.time() - t0, 2)
    return jsonify({
        "doc_id": doc_id,
        "status": "done",
        "processing_seconds": elapsed,   # tracked against NFR-2 (<=30s / 3 pages)
        "entities_found": len(entities),
    }), 201


@app.route("/api/documents", methods=["GET"])
def list_documents():
    tenant, err = require_tenant()
    if err:
        return err
    return jsonify(db.list_documents(tenant["tenant_id"]))


# --------------------------------------------------------------------------
# FR-2: Entity verification
# --------------------------------------------------------------------------
@app.route("/api/entities", methods=["GET"])
def list_entities():
    tenant, err = require_tenant()
    if err:
        return err
    entity_type = request.args.get("type")
    return jsonify(db.list_entities(tenant["tenant_id"], entity_type))


@app.route("/api/entities/<entity_id>/confirm", methods=["POST"])
def confirm_entity(entity_id):
    tenant, err = require_tenant()
    if err:
        return err
    body = request.get_json(force=True, silent=True) or {}
    db.confirm_entity(tenant["tenant_id"], entity_id, body.get("corrected_value"))
    return jsonify({"ok": True})


# --------------------------------------------------------------------------
# FR-4: Temporal analysis (drives the auto-generated line chart)
# --------------------------------------------------------------------------
@app.route("/api/trend/<biomarker>", methods=["GET"])
def trend(biomarker):
    tenant, err = require_tenant()
    if err:
        return err
    points = graphstore.find_trend(tenant["tenant_id"], biomarker)
    return jsonify({"biomarker": biomarker, "points": points, "chart_ready": len(points) >= 2})


# --------------------------------------------------------------------------
# RAG Q&A (FR-3 source traceability lives in the response's `sources`)
# --------------------------------------------------------------------------
@app.route("/api/query", methods=["POST"])
def query():
    tenant, err = require_tenant()
    if err:
        return err
    body = request.get_json(force=True, silent=True) or {}
    q = body.get("query", "")
    if not q:
        return jsonify({"error": "query is required"}), 400
    return jsonify(rag.answer_query(tenant["tenant_id"], q))


@app.route("/api/consult-summary", methods=["GET"])
def consult_summary():
    tenant, err = require_tenant()
    if err:
        return err
    return jsonify(rag.consult_summary(tenant["tenant_id"]))


@app.route("/api/graph-summary", methods=["GET"])
def graph_summary():
    tenant, err = require_tenant()
    if err:
        return err
    return jsonify(graphstore.graph_summary(tenant["tenant_id"]))


# --------------------------------------------------------------------------
# NFR-4: lightweight health check for container orchestration
# --------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": time.time()})


# --------------------------------------------------------------------------
# Serve the frontend (Section 1E). In production this is a separately
# deployed Next.js app; served statically here to keep the MVP a single
# `python app.py` process.
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    db.init_db()
    print("CareGraph AI backend running at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
