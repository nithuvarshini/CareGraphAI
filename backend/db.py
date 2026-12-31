"""
db.py — Dual-mode multi-tenant storage layer (SQLite locally, Postgres in production).

If the `DATABASE_URL` environment variable is set (e.g. Supabase / Neon Postgres),
this module automatically connects to PostgreSQL via `psycopg2`.
Otherwise it falls back to local SQLite (`data/caregraph.db`) for zero-setup dev.

Every data table carries `tenant_id` for strict row-level isolation (FR-5).
"""

import json
import os
import secrets
import sqlite3
import time
import uuid

from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "caregraph.db")


def _database_url():
    url = (os.environ.get("DATABASE_URL") or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def is_postgres():
    return bool(_database_url())


class _CompatCursor:
    def __init__(self, cur):
        self._cur = cur

    @property
    def rowcount(self):
        return self._cur.rowcount

    def fetchone(self):
        row = self._cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(r) for r in self._cur.fetchall()]


class _CompatConn:
    """Thin wrapper so the exact same SQL (`?` placeholders) runs on both
    SQLite and PostgreSQL without duplicating queries."""

    def __init__(self, raw_conn, pg=False):
        self._conn = raw_conn
        self._pg = pg

    def execute(self, sql, params=()):
        if self._pg:
            pg_sql = sql.replace("?", "%s")
            cur = self._conn.cursor()
            cur.execute(pg_sql, params)
            return _CompatCursor(cur)
        cur = self._conn.execute(sql, params)
        return _CompatCursor(cur)

    def commit(self):
        self._conn.commit()

    def close(self):
        self._conn.close()


def get_conn():
    url = _database_url()
    if url:
        import psycopg2
        from psycopg2.extras import RealDictCursor

        raw = psycopg2.connect(url, cursor_factory=RealDictCursor)
        return _CompatConn(raw, pg=True)

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    raw = sqlite3.connect(DB_PATH)
    raw.row_factory = sqlite3.Row
    raw.execute("PRAGMA foreign_keys = ON")
    return _CompatConn(raw, pg=False)


def init_db():
    pg = is_postgres()
    conn = get_conn()
    ts_type = "DOUBLE PRECISION" if pg else "REAL"

    if pg:
        # Prevent concurrent gunicorn workers from racing on CREATE TABLE IF NOT EXISTS
        conn.execute("SELECT pg_advisory_lock(73491234)")

    try:
        _create_schema(conn, pg, ts_type)
        conn.commit()
    finally:
        if pg:
            try:
                conn.execute("SELECT pg_advisory_unlock(73491234)")
                conn.commit()
            except Exception:
                pass
        conn.close()


def _create_schema(conn, pg, ts_type):

    conn.execute(f"""
    CREATE TABLE IF NOT EXISTS users (
        tenant_id     TEXT PRIMARY KEY,
        api_key       TEXT UNIQUE NOT NULL,
        email         TEXT UNIQUE,
        password_hash TEXT,
        display_name  TEXT,
        created_at    {ts_type}
    )""")

    # Safe migration for older local SQLite databases
    if not pg:
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "email" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
        if "password_hash" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL"
        )

    conn.execute(f"""
    CREATE TABLE IF NOT EXISTS sessions (
        token       TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        created_at  {ts_type},
        expires_at  {ts_type},
        FOREIGN KEY(tenant_id) REFERENCES users(tenant_id) ON DELETE CASCADE
    )""")

    conn.execute(f"""
    CREATE TABLE IF NOT EXISTS documents (
        doc_id       TEXT PRIMARY KEY,
        tenant_id    TEXT NOT NULL,
        filename     TEXT,
        doc_type     TEXT,
        stored_name  TEXT,
        raw_text     TEXT,
        status       TEXT,
        error_msg    TEXT,
        uploaded_at  {ts_type},
        processed_at {ts_type},
        FOREIGN KEY(tenant_id) REFERENCES users(tenant_id) ON DELETE CASCADE
    )""")

    if not pg:
        doc_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "stored_name" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN stored_name TEXT")
        if "error_msg" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN error_msg TEXT")

    conn.execute(f"""
    CREATE TABLE IF NOT EXISTS entities (
        entity_id   TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        doc_id      TEXT NOT NULL,
        entity_type TEXT,
        name        TEXT,
        value       TEXT,
        unit        TEXT,
        bbox        TEXT,
        confidence  {ts_type},
        confirmed   INTEGER DEFAULT 0,
        entity_date TEXT,
        FOREIGN KEY(tenant_id) REFERENCES users(tenant_id) ON DELETE CASCADE,
        FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
    )""")

    conn.execute(f"""
    CREATE TABLE IF NOT EXISTS graph_edges (
        edge_id     TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        source_id   TEXT NOT NULL,
        target_id   TEXT NOT NULL,
        relation    TEXT NOT NULL,
        created_at  {ts_type},
        UNIQUE(tenant_id, source_id, target_id, relation)
    )""")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_tenant ON documents(tenant_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ent_tenant ON entities(tenant_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ent_doc ON entities(doc_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_tenant ON graph_edges(tenant_id)")


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------------
# Users & Authentication
# --------------------------------------------------------------------------
def _public_user(row):
    if not row:
        return None
    d = dict(row)
    d.pop("password_hash", None)
    return d


def create_user(display_name, email=None, password=None):
    conn = get_conn()
    tenant_id = new_id("tenant")
    api_key = secrets.token_hex(20)
    clean_email = email.strip().lower() if email else None
    pw_hash = generate_password_hash(password) if password else None

    try:
        conn.execute(
            "INSERT INTO users (tenant_id, api_key, email, password_hash, display_name, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (tenant_id, api_key, clean_email, pw_hash, display_name.strip(), time.time()),
        )
        conn.commit()
    except Exception as exc:
        # Handle IntegrityError for both sqlite3 and psycopg2
        if "unique" in str(exc).lower() or "duplicate" in str(exc).lower() or "constraint" in str(exc).lower():
            conn.close()
            return None
        conn.close()
        raise

    row = conn.execute("SELECT * FROM users WHERE tenant_id=?", (tenant_id,)).fetchone()
    conn.close()
    return _public_user(row)


def authenticate_user(email, password):
    if not email or not password:
        return None
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM users WHERE email=?", (email.strip().lower(),)
    ).fetchone()
    conn.close()
    if not row or not row["password_hash"]:
        return None
    if not check_password_hash(row["password_hash"], password):
        return None
    return _public_user(row)


def create_session(tenant_id, ttl_seconds=60 * 60 * 24 * 7):
    conn = get_conn()
    token = secrets.token_urlsafe(32)
    now = time.time()
    conn.execute(
        "INSERT INTO sessions (token, tenant_id, created_at, expires_at) VALUES (?,?,?,?)",
        (token, tenant_id, now, now + ttl_seconds),
    )
    conn.commit()
    conn.close()
    return token


def get_tenant_by_session(token):
    if not token:
        return None
    conn = get_conn()
    row = conn.execute(
        """
        SELECT u.* FROM sessions s
        JOIN users u ON u.tenant_id = s.tenant_id
        WHERE s.token=? AND s.expires_at>?
        """,
        (token, time.time()),
    ).fetchone()
    conn.close()
    return _public_user(row)


def delete_session(token):
    if not token:
        return
    conn = get_conn()
    conn.execute("DELETE FROM sessions WHERE token=?", (token,))
    conn.commit()
    conn.close()


def get_tenant_by_key(api_key):
    if not api_key:
        return None
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE api_key=?", (api_key,)).fetchone()
    conn.close()
    return _public_user(row)


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------
def insert_document(tenant_id, filename, doc_type, stored_name=None):
    conn = get_conn()
    doc_id = new_id("doc")
    conn.execute(
        "INSERT INTO documents (doc_id, tenant_id, filename, doc_type, stored_name, status, uploaded_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (doc_id, tenant_id, filename, doc_type, stored_name, "queued", time.time()),
    )
    conn.commit()
    conn.close()
    return doc_id


def update_document(doc_id, **fields):
    if not fields:
        return
    conn = get_conn()
    sets = ", ".join(f"{k}=?" for k in fields)
    conn.execute(
        f"UPDATE documents SET {sets} WHERE doc_id=?", (*fields.values(), doc_id)
    )
    conn.commit()
    conn.close()


def list_documents(tenant_id):
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT d.doc_id, d.filename, d.doc_type, d.status, d.error_msg,
               d.uploaded_at, d.processed_at,
               (SELECT COUNT(*) FROM entities e WHERE e.doc_id = d.doc_id) AS entity_count
        FROM documents d
        WHERE d.tenant_id=?
        ORDER BY d.uploaded_at DESC
        """,
        (tenant_id,),
    ).fetchall()
    conn.close()
    return rows


def get_document(tenant_id, doc_id):
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM documents WHERE tenant_id=? AND doc_id=?", (tenant_id, doc_id)
    ).fetchone()
    conn.close()
    return row


def delete_document(tenant_id, doc_id):
    conn = get_conn()
    row = conn.execute(
        "SELECT stored_name FROM documents WHERE tenant_id=? AND doc_id=?",
        (tenant_id, doc_id),
    ).fetchone()
    if not row:
        conn.close()
        return False, None
    ent_ids = [
        r["entity_id"]
        for r in conn.execute(
            "SELECT entity_id FROM entities WHERE tenant_id=? AND doc_id=?",
            (tenant_id, doc_id),
        ).fetchall()
    ]
    if ent_ids:
        placeholders = ",".join("?" for _ in ent_ids)
        conn.execute(
            f"DELETE FROM graph_edges WHERE tenant_id=? AND (source_id IN ({placeholders}) OR target_id IN ({placeholders}))",
            (tenant_id, *ent_ids, *ent_ids),
        )
    conn.execute(
        "DELETE FROM entities WHERE tenant_id=? AND doc_id=?", (tenant_id, doc_id)
    )
    conn.execute(
        "DELETE FROM documents WHERE tenant_id=? AND doc_id=?", (tenant_id, doc_id)
    )
    conn.commit()
    conn.close()
    return True, row["stored_name"]


# --------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------
def insert_entities(tenant_id, doc_id, entities):
    conn = get_conn()
    for e in entities:
        conn.execute(
            "INSERT INTO entities (entity_id, tenant_id, doc_id, entity_type, name, value, "
            "unit, bbox, confidence, confirmed, entity_date) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                new_id("ent"),
                tenant_id,
                doc_id,
                e["entity_type"],
                e.get("name"),
                str(e.get("value")) if e.get("value") is not None else None,
                e.get("unit"),
                json.dumps(e.get("bbox")),
                e.get("confidence", 0.8),
                0,
                e.get("entity_date"),
            ),
        )
    conn.commit()
    conn.close()


def list_entities(tenant_id, entity_type=None):
    conn = get_conn()
    base_sql = """
        SELECT e.*, d.filename
        FROM entities e
        LEFT JOIN documents d ON d.doc_id = e.doc_id
        WHERE e.tenant_id=?
    """
    if entity_type:
        rows = conn.execute(
            base_sql + " AND e.entity_type=? ORDER BY COALESCE(e.entity_date, '9999-99-99'), e.entity_type, e.name",
            (tenant_id, entity_type),
        ).fetchall()
    else:
        rows = conn.execute(
            base_sql + " ORDER BY COALESCE(e.entity_date, '9999-99-99'), e.entity_type, e.name",
            (tenant_id,),
        ).fetchall()
    conn.close()
    return rows


def confirm_entity(tenant_id, entity_id, new_value=None, new_name=None, new_unit=None, new_date=None):
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM entities WHERE tenant_id=? AND entity_id=?",
        (tenant_id, entity_id),
    ).fetchone()
    if not row:
        conn.close()
        return False

    updates = {"confirmed": 1}
    if new_value is not None and str(new_value).strip() != "":
        updates["value"] = str(new_value).strip()
    if new_name is not None and str(new_name).strip() != "":
        updates["name"] = str(new_name).strip()
    if new_unit is not None:
        updates["unit"] = str(new_unit).strip()
    if new_date is not None and str(new_date).strip() != "":
        updates["entity_date"] = str(new_date).strip()

    sets = ", ".join(f"{k}=?" for k in updates)
    conn.execute(
        f"UPDATE entities SET {sets} WHERE tenant_id=? AND entity_id=?",
        (*updates.values(), tenant_id, entity_id),
    )
    conn.commit()
    conn.close()
    return True


def delete_entity(tenant_id, entity_id):
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM entities WHERE tenant_id=? AND entity_id=?",
        (tenant_id, entity_id),
    )
    if cur.rowcount == 0:
        conn.close()
        return False
    conn.execute(
        "DELETE FROM graph_edges WHERE tenant_id=? AND (source_id=? OR target_id=?)",
        (tenant_id, entity_id, entity_id),
    )
    conn.commit()
    conn.close()
    return True


# --------------------------------------------------------------------------
# Graph Edges
# --------------------------------------------------------------------------
def insert_edge(tenant_id, source_id, target_id, relation):
    conn = get_conn()
    if is_postgres():
        conn.execute(
            "INSERT INTO graph_edges (edge_id, tenant_id, source_id, target_id, relation, created_at) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT (tenant_id, source_id, target_id, relation) DO NOTHING",
            (new_id("edge"), tenant_id, source_id, target_id, relation, time.time()),
        )
    else:
        conn.execute(
            "INSERT OR IGNORE INTO graph_edges (edge_id, tenant_id, source_id, target_id, relation, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (new_id("edge"), tenant_id, source_id, target_id, relation, time.time()),
        )
    conn.commit()
    conn.close()


def list_edges(tenant_id):
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM graph_edges WHERE tenant_id=?", (tenant_id,)
    ).fetchall()
    conn.close()
    return rows
