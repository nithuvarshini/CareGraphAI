"""
graphstore.py — The Knowledge Graph half of "The Brain" (blueprint 1C).

Production blueprint calls for PostgreSQL+Apache AGE or Neo4j Community
Edition with a "Graph-per-User" or UserID-labelled global graph. This
sandbox has no network access to run a Neo4j/AGE server, so this module
builds the same per-tenant, node/edge shaped graph in-memory with
networkx and persists edges via db.py (SQLite). The query interface
(`build_tenant_graph`, `find_trend`) is what RAG.py depends on — moving
to Neo4j later means rewriting this file's internals and keeping the
function signatures the same.
"""

import networkx as nx
import db


def build_tenant_graph(tenant_id):
    """Rebuild an in-memory graph for one tenant from entities + edges.
    Mirrors the blueprint's UserID-labelled global graph: every node/edge
    only ever comes from rows already filtered by tenant_id (FR-5)."""
    g = nx.MultiDiGraph()

    for e in db.list_entities(tenant_id):
        g.add_node(e["entity_id"], **e)

    for edge in db.list_edges(tenant_id):
        if edge["source_id"] in g and edge["target_id"] in g:
            g.add_edge(edge["source_id"], edge["target_id"], relation=edge["relation"])

    return g


def auto_link_document_entities(tenant_id, doc_id):
    """Very small heuristic linker: within one document, connect each
    medication to any condition mentioned in the same doc (MEDICATION
    -TREATS-> CONDITION), and each lab_value to the document's date node
    (LAB -MEASURED_ON-> DATE). This stands in for the graph-construction
    logic a production pipeline would drive off clinical ontologies."""
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT * FROM entities WHERE tenant_id=? AND doc_id=?", (tenant_id, doc_id)
    ).fetchall()
    conn.close()
    rows = [dict(r) for r in rows]

    meds = [r for r in rows if r["entity_type"] == "medication"]
    conditions = [r for r in rows if r["entity_type"] == "condition"]
    labs = [r for r in rows if r["entity_type"] == "lab_value"]
    dates = [r for r in rows if r["entity_type"] == "date"]

    for med in meds:
        for cond in conditions:
            db.insert_edge(tenant_id, med["entity_id"], cond["entity_id"], "TREATS")

    if dates:
        for lab in labs:
            db.insert_edge(tenant_id, lab["entity_id"], dates[0]["entity_id"], "MEASURED_ON")


def find_trend(tenant_id, biomarker_name):
    """FR-4: Temporal Analysis — return sorted (date, value) points for a
    biomarker across all of the tenant's documents, for line-chart data.
    NOTE: this string-sorts on p["date"]. That's only chronologically
    correct because extraction.py now normalizes every date to ISO
    YYYY-MM-DD before it's stored — previously raw strings like
    '10/06/2024' sorted before '15/03/2022' alphabetically, silently
    reversing every trend."""
    entities = db.list_entities(tenant_id, entity_type="lab_value")
    points = [
        {"date": e["entity_date"], "value": e["value"], "unit": e["unit"], "doc_id": e["doc_id"]}
        for e in entities
        if e["name"] and biomarker_name.lower() in e["name"].lower() and e["entity_date"]
    ]
    points.sort(key=lambda p: p["date"] or "")
    return points


def graph_summary(tenant_id):
    g = build_tenant_graph(tenant_id)
    by_type = {}
    for _, data in g.nodes(data=True):
        by_type.setdefault(data.get("entity_type", "unknown"), 0)
        by_type[data.get("entity_type", "unknown")] += 1
    return {
        "node_count": g.number_of_nodes(),
        "edge_count": g.number_of_edges(),
        "by_type": by_type,
    }
