"""
db.py — Metadata & entity storage layer.

Blueprint mapping:
  This implements the "PostgreSQL partitioning by UserID" idea from
  section 4 (Database Scaling) using SQLite for local/MVP development.
  Every table carries a `tenant_id` column so a single physical database
  can safely hold multiple users' data (FR-5: Data Isolation) — in
  production you would swap this module for a Postgres connection pool
  (psycopg2 / SQLAlchemy) without changing any calling code, since all
  access goes through the functions below.
"""

import sqlite3
import json
import time
import uuid
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "caregraph.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        tenant_id   TEXT PRIMARY KEY,
        api_key     TEXT UNIQUE NOT NULL,
        display_name TEXT,
        created_at  REAL
    )""")

    c.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        doc_id      TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        filename    TEXT,
        doc_type    TEXT,
        raw_text    TEXT,
        status      TEXT,          -- queued | processing | done | failed
        uploaded_at REAL,
        processed_at REAL,
        FOREIGN KEY(tenant_id) REFERENCES users(tenant_id)
    )""")

    c.execute("""
    CREATE TABLE IF NOT EXISTS entities (
        entity_id   TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        doc_id      TEXT NOT NULL,
        entity_type TEXT,          -- medication | lab_value | condition | date | dosage
        name        TEXT,
        value       TEXT,
        unit        TEXT,
        bbox        TEXT,          -- JSON [x0,y0,x1,y1] for FR-3 source traceability
        confidence  REAL,
        confirmed   INTEGER DEFAULT 0,   -- FR-2: user verification flag
        entity_date TEXT,
        FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
    )""")

    c.execute("""
    CREATE TABLE IF NOT EXISTS graph_edges (
        edge_id     TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        source_id   TEXT NOT NULL,
        target_id   TEXT NOT NULL,
        relation    TEXT NOT NULL,  -- e.g. TREATS, STOPPED_BECAUSE_OF, MEASURED_ON
        created_at  REAL
    )""")

    conn.commit()
    conn.close()


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def create_user(display_name):
    conn = get_conn()
    tenant_id = new_id("tenant")
    api_key = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO users (tenant_id, api_key, display_name, created_at) VALUES (?,?,?,?)",
        (tenant_id, api_key, display_name, time.time()),
    )
    conn.commit()
    conn.close()
    return {"tenant_id": tenant_id, "api_key": api_key, "display_name": display_name}


def get_tenant_by_key(api_key):
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE api_key=?", (api_key,)).fetchone()
    conn.close()
    return dict(row) if row else None


def insert_document(tenant_id, filename, doc_type):
    conn = get_conn()
    doc_id = new_id("doc")
    conn.execute(
        "INSERT INTO documents (doc_id, tenant_id, filename, doc_type, status, uploaded_at) "
        "VALUES (?,?,?,?,?,?)",
        (doc_id, tenant_id, filename, doc_type, "queued", time.time()),
    )
    conn.commit()
    conn.close()
    return doc_id


def update_document(doc_id, **fields):
    conn = get_conn()
    sets = ", ".join(f"{k}=?" for k in fields)
    conn.execute(f"UPDATE documents SET {sets} WHERE doc_id=?", (*fields.values(), doc_id))
    conn.commit()
    conn.close()


def list_documents(tenant_id):
    conn = get_conn()
    rows = conn.execute(
        "SELECT doc_id, filename, doc_type, status, uploaded_at, processed_at "
        "FROM documents WHERE tenant_id=? ORDER BY uploaded_at DESC",
        (tenant_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_document(tenant_id, doc_id):
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM documents WHERE tenant_id=? AND doc_id=?", (tenant_id, doc_id)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def insert_entities(tenant_id, doc_id, entities):
    conn = get_conn()
    for e in entities:
        conn.execute(
            "INSERT INTO entities (entity_id, tenant_id, doc_id, entity_type, name, value, "
            "unit, bbox, confidence, confirmed, entity_date) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                new_id("ent"), tenant_id, doc_id, e["entity_type"], e.get("name"),
                e.get("value"), e.get("unit"), json.dumps(e.get("bbox")),
                e.get("confidence", 0.8), 0, e.get("entity_date"),
            ),
        )
    conn.commit()
    conn.close()


def list_entities(tenant_id, entity_type=None):
    conn = get_conn()
    if entity_type:
        rows = conn.execute(
            "SELECT * FROM entities WHERE tenant_id=? AND entity_type=? ORDER BY entity_date",
            (tenant_id, entity_type),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM entities WHERE tenant_id=? ORDER BY entity_date", (tenant_id,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def confirm_entity(tenant_id, entity_id, new_value=None):
    conn = get_conn()
    if new_value is not None:
        conn.execute(
            "UPDATE entities SET confirmed=1, value=? WHERE tenant_id=? AND entity_id=?",
            (new_value, tenant_id, entity_id),
        )
    else:
        conn.execute(
            "UPDATE entities SET confirmed=1 WHERE tenant_id=? AND entity_id=?",
            (tenant_id, entity_id),
        )
    conn.commit()
    conn.close()


def insert_edge(tenant_id, source_id, target_id, relation):
    conn = get_conn()
    conn.execute(
        "INSERT INTO graph_edges (edge_id, tenant_id, source_id, target_id, relation, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (new_id("edge"), tenant_id, source_id, target_id, relation, time.time()),
    )
    conn.commit()
    conn.close()


def list_edges(tenant_id):
    conn = get_conn()
    rows = conn.execute("SELECT * FROM graph_edges WHERE tenant_id=?", (tenant_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]
