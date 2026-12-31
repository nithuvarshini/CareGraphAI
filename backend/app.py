"""
app.py — CareGraph AI Multi-Tenant Flask REST API.

Authentication:
  POST /api/auth/register  - create account with name, email, password
  POST /api/auth/login     - sign in with email & password
  POST /api/auth/logout    - sign out (invalidates session token)
  GET  /api/auth/me        - current logged-in user info

Core 10 REST API Routes:
  1. POST /api/users                      - create API-key tenant
  2. POST /api/documents                  - upload & parse PDF/JPG/PNG
  3. GET  /api/documents                  - list tenant's documents
  4. GET  /api/entities?type=             - list extracted entities
  5. POST /api/entities/<id>/confirm      - verify/correct an entity
  6. GET  /api/trend/<biomarker>          - biomarker time series (12 biomarkers)
  7. POST /api/query                      - source-cited Graph + TF-IDF Q&A
  8. GET  /api/consult-summary            - doctor-ready SOAP summary
  9. GET  /api/graph-summary              - NetworkX graph snapshot (nodes & edges)
 10. GET  /api/health                     - health check

Record Management:
  DELETE /api/documents/<doc_id>          - delete a document + its entities/edges
  DELETE /api/entities/<entity_id>        - remove a false-positive entity
  GET    /api/biomarkers                  - list the 12 tracked biomarkers
"""

import os
import re
import time
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

import db
import extraction
import graphstore
import rag

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXT = {"pdf": "pdf", "jpg": "image", "jpeg": "image", "png": "image"}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

app = Flask(__name__, static_folder="../frontend", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit

# Ensure SQLite schema exists whether run via `python app.py` or `gunicorn`
db.init_db()


# --------------------------------------------------------------------------
# FR-5: Data Isolation — resolve tenant strictly from session token or API key
# --------------------------------------------------------------------------
def _extract_bearer_token():
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def current_tenant():
    token = _extract_bearer_token()
    if token:
        tenant = db.get_tenant_by_session(token)
        if tenant:
            return tenant
    api_key = request.headers.get("X-API-Key") or request.args.get("api_key")
    if api_key:
        return db.get_tenant_by_key(api_key)
    return None


def require_tenant():
    tenant = current_tenant()
    if not tenant:
        return None, (jsonify({"error": "Authentication required. Please log in."}), 401)
    return tenant, None


# --------------------------------------------------------------------------
# Authentication Endpoints (Real Sign Up / Log In / Log Out)
# --------------------------------------------------------------------------
@app.route("/api/auth/register", methods=["POST"])
def auth_register():
    body = request.get_json(force=True, silent=True) or {}
    name = (body.get("display_name") or "").strip()
    email = (body.get("email") or "").strip().lower()
    password = body.get("password") or ""

    if not name or len(name) < 2:
        return jsonify({"error": "Please enter your full name (at least 2 characters)."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"error": "Please enter a valid email address."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters long."}), 400

    user = db.create_user(display_name=name, email=email, password=password)
    if not user:
        return jsonify({"error": "An account with this email already exists. Try logging in."}), 409

    token = db.create_session(user["tenant_id"])
    return jsonify({
        "token": token,
        "user": {
            "tenant_id": user["tenant_id"],
            "display_name": user["display_name"],
            "email": user["email"],
            "api_key": user["api_key"],
        },
    }), 201


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    body = request.get_json(force=True, silent=True) or {}
    email = (body.get("email") or "").strip().lower()
    password = body.get("password") or ""

    if not email or not password:
        return jsonify({"error": "Email and password are required."}), 400

    user = db.authenticate_user(email, password)
    if not user:
        return jsonify({"error": "Invalid email or password."}), 401

    token = db.create_session(user["tenant_id"])
    return jsonify({
        "token": token,
        "user": {
            "tenant_id": user["tenant_id"],
            "display_name": user["display_name"],
            "email": user["email"],
            "api_key": user["api_key"],
        },
    })


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    token = _extract_bearer_token()
    if token:
        db.delete_session(token)
    return jsonify({"ok": True})


@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    tenant, err = require_tenant()
    if err:
        return err
    return jsonify({
        "user": {
            "tenant_id": tenant["tenant_id"],
            "display_name": tenant["display_name"],
            "email": tenant.get("email"),
            "api_key": tenant["api_key"],
        }
    })


# --------------------------------------------------------------------------
# Core Route 1: Create API-key tenant (kept for programmatic/API use)
# --------------------------------------------------------------------------
@app.route("/api/users", methods=["POST"])
def create_user():
    body = request.get_json(force=True, silent=True) or {}
    name = (body.get("display_name") or "New Patient").strip()
    user = db.create_user(name)
    return jsonify(user), 201


# --------------------------------------------------------------------------
# Core Routes 2 & 3: Document Upload & Listing (FR-1)
# --------------------------------------------------------------------------
@app.route("/api/documents", methods=["POST"])
def upload_document():
    tenant, err = require_tenant()
    if err:
        return err

    if "file" not in request.files:
        return jsonify({"error": "No file part named 'file'"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Please select a file to upload."}), 400

    filename = secure_filename(f.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXT:
        return jsonify({
            "error": f"Unsupported file type '.{ext}'. Allowed: PDF, JPG, JPEG, PNG."
        }), 400

    doc_date_hint = (request.form.get("doc_date") or "").strip() or None
    doc_type = "pdf" if ext == "pdf" else "image"
    doc_id = db.insert_document(tenant["tenant_id"], filename, doc_type)

    stored_name = f"{doc_id}_{filename}"
    stored_path = os.path.join(UPLOAD_DIR, stored_name)
    f.save(stored_path)

    db.update_document(doc_id, status="processing", stored_name=stored_name)
    t0 = time.time()
    try:
        text = extraction.extract_text(stored_path, doc_type)
        if not text:
            msg = (
                "No selectable text found in this PDF. If it is a scanned document, "
                "please upload it as a JPG or PNG image for OCR."
                if doc_type == "pdf"
                else "OCR could not read text from this image. Try a clearer, higher-contrast scan."
            )
            db.update_document(
                doc_id, status="failed", error_msg=msg, raw_text="", processed_at=time.time()
            )
            return jsonify({"error": msg, "doc_id": doc_id}), 422

        entities = extraction.extract_entities(text, doc_date_hint=doc_date_hint)
        db.insert_entities(tenant["tenant_id"], doc_id, entities)
        db.update_document(
            doc_id, status="done", raw_text=text, error_msg=None, processed_at=time.time()
        )
        graphstore.auto_link_document_entities(tenant["tenant_id"], doc_id)
    except Exception as exc:
        db.update_document(
            doc_id, status="failed", error_msg=str(exc), processed_at=time.time()
        )
        return jsonify({"error": f"Processing failed: {exc}", "doc_id": doc_id}), 500

    elapsed = round(time.time() - t0, 2)
    return jsonify({
        "doc_id": doc_id,
        "filename": filename,
        "status": "done",
        "processing_seconds": elapsed,
        "entities_found": len(entities),
        "text_preview": text[:280],
    }), 201


@app.route("/api/documents", methods=["GET"])
def list_documents():
    tenant, err = require_tenant()
    if err:
        return err
    return jsonify(db.list_documents(tenant["tenant_id"]))


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def remove_document(doc_id):
    tenant, err = require_tenant()
    if err:
        return err
    found, stored_name = db.delete_document(tenant["tenant_id"], doc_id)
    if not found:
        return jsonify({"error": "Document not found."}), 404
    if stored_name:
        file_path = os.path.join(UPLOAD_DIR, stored_name)
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
    return jsonify({"ok": True})


# --------------------------------------------------------------------------
# Core Routes 4 & 5: Entity Listing & Verification (FR-2)
# --------------------------------------------------------------------------
@app.route("/api/entities", methods=["GET"])
def list_entities():
    tenant, err = require_tenant()
    if err:
        return err
    entity_type = request.args.get("type") or None
    return jsonify(db.list_entities(tenant["tenant_id"], entity_type))


@app.route("/api/entities/<entity_id>/confirm", methods=["POST"])
def confirm_entity(entity_id):
    tenant, err = require_tenant()
    if err:
        return err
    body = request.get_json(force=True, silent=True) or {}
    ok = db.confirm_entity(
        tenant["tenant_id"],
        entity_id,
        new_value=body.get("corrected_value"),
        new_name=body.get("corrected_name"),
        new_unit=body.get("corrected_unit"),
        new_date=body.get("corrected_date"),
    )
    if not ok:
        return jsonify({"error": "Entity not found."}), 404
    return jsonify({"ok": True})


@app.route("/api/entities/<entity_id>", methods=["DELETE"])
def remove_entity(entity_id):
    tenant, err = require_tenant()
    if err:
        return err
    ok = db.delete_entity(tenant["tenant_id"], entity_id)
    if not ok:
        return jsonify({"error": "Entity not found."}), 404
    return jsonify({"ok": True})


# --------------------------------------------------------------------------
# Core Route 6: Biomarker Temporal Trend (FR-4, 12 tracked biomarkers)
# --------------------------------------------------------------------------
@app.route("/api/biomarkers", methods=["GET"])
def list_biomarkers():
    return jsonify({"biomarkers": extraction.BIOMARKERS})


@app.route("/api/trend/<biomarker>", methods=["GET"])
def trend(biomarker):
    tenant, err = require_tenant()
    if err:
        return err
    canonical = extraction.canonical_biomarker(biomarker) or biomarker
    points = graphstore.find_trend(tenant["tenant_id"], canonical)
    delta = None
    if len(points) >= 2:
        delta = round(points[-1]["value"] - points[0]["value"], 2)
    return jsonify({
        "biomarker": canonical,
        "points": points,
        "chart_ready": len(points) >= 2,
        "delta": delta,
        "latest": points[-1] if points else None,
    })


# --------------------------------------------------------------------------
# Core Routes 7, 8, 9: RAG Q&A, SOAP Summary, Knowledge Graph Snapshot
# --------------------------------------------------------------------------
@app.route("/api/query", methods=["POST"])
def query():
    tenant, err = require_tenant()
    if err:
        return err
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify({"error": "Please enter a question."}), 400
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
# Core Route 10: Health Check
# --------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "time": time.time()})


# --------------------------------------------------------------------------
# Frontend static serving
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File is too large. Maximum size is 20 MB."}), 413


if __name__ == "__main__":
    print("CareGraph AI running at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
