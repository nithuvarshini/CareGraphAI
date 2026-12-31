"""
graphstore.py — Per-tenant Knowledge Graph built on NetworkX.

Connects each patient's clinical entities across uploaded documents:
  MEDICATION -TREATS-> CONDITION
  LAB_VALUE  -MEASURED_ON-> DATE
  CONDITION  -CODED_AS-> ICD10

Provides chronological biomarker trend queries across the 12 tracked
biomarkers and full node/edge snapshots for interactive visualization.
"""

import networkx as nx
import db
import extraction


def build_tenant_graph(tenant_id):
    """Build an isolated in-memory MultiDiGraph for one tenant."""
    g = nx.MultiDiGraph()

    for e in db.list_entities(tenant_id):
        g.add_node(e["entity_id"], **e)

    for edge in db.list_edges(tenant_id):
        if edge["source_id"] in g and edge["target_id"] in g:
            g.add_edge(edge["source_id"], edge["target_id"], relation=edge["relation"])

    return g


def auto_link_document_entities(tenant_id, doc_id):
    """Create deduplicated relationship edges among entities from the same document."""
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT * FROM entities WHERE tenant_id=? AND doc_id=?", (tenant_id, doc_id)
    ).fetchall()
    conn.close()
    rows = [dict(r) for r in rows]

    meds = [r for r in rows if r["entity_type"] == "medication"]
    conditions = [r for r in rows if r["entity_type"] == "condition"]
    labs = [r for r in rows if r["entity_type"] == "lab_value"]
    icd10s = [r for r in rows if r["entity_type"] == "icd10"]
    dates = sorted(
        [r for r in rows if r["entity_type"] == "date"],
        key=lambda r: r.get("entity_date") or "",
    )

    for med in meds:
        for cond in conditions:
            db.insert_edge(tenant_id, med["entity_id"], cond["entity_id"], "TREATS")

    for cond in conditions:
        for code in icd10s:
            db.insert_edge(tenant_id, cond["entity_id"], code["entity_id"], "CODED_AS")

    if dates:
        primary_date_node = dates[0]
        for lab in labs:
            # Prefer a date node matching the lab's entity_date if present
            target = next(
                (d for d in dates if d.get("entity_date") == lab.get("entity_date")),
                primary_date_node,
            )
            db.insert_edge(tenant_id, lab["entity_id"], target["entity_id"], "MEASURED_ON")


def find_trend(tenant_id, biomarker_name):
    """Return chronologically sorted data points for one biomarker across all documents."""
    target = (extraction.canonical_biomarker(biomarker_name) or biomarker_name).lower()
    entities = db.list_entities(tenant_id, entity_type="lab_value")

    points = []
    seen = set()
    for e in entities:
        name = (extraction.canonical_biomarker(e.get("name")) or "").lower()
        if not name or (target != name and target not in name):
            continue
        if not e.get("entity_date"):
            continue
        try:
            num_val = float(e["value"])
        except (TypeError, ValueError):
            continue

        dedup_key = (e["entity_date"], num_val, (e.get("unit") or "").lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        points.append({
            "date": e["entity_date"],
            "value": num_val,
            "raw_value": e["value"],
            "unit": e.get("unit") or "",
            "doc_id": e["doc_id"],
            "filename": e.get("filename") or "",
            "confirmed": bool(e.get("confirmed")),
        })

    points.sort(key=lambda p: p["date"])
    return points


def _node_label(data):
    etype = data.get("entity_type")
    name = data.get("name") or ""
    val = data.get("value") or ""
    unit = data.get("unit") or ""
    if etype == "date":
        return val or data.get("entity_date") or "Date"
    if etype == "lab_value":
        return f"{name}: {val}{unit}"
    if etype == "medication":
        return f"{name} {val}{unit}".strip()
    return name or etype or "Node"


def graph_summary(tenant_id):
    """Return node/edge counts plus full node & edge lists for interactive UI rendering."""
    g = build_tenant_graph(tenant_id)
    by_type = {}
    nodes = []
    for node_id, data in g.nodes(data=True):
        etype = data.get("entity_type", "unknown")
        by_type[etype] = by_type.get(etype, 0) + 1
        nodes.append({
            "id": node_id,
            "type": etype,
            "label": _node_label(data),
            "date": data.get("entity_date") or "",
            "confirmed": bool(data.get("confirmed")),
            "filename": data.get("filename") or "",
        })

    edges = []
    for src, dst, data in g.edges(data=True):
        edges.append({
            "source": src,
            "target": dst,
            "relation": data.get("relation", "RELATED_TO"),
        })

    return {
        "node_count": g.number_of_nodes(),
        "edge_count": g.number_of_edges(),
        "by_type": by_type,
        "nodes": nodes,
        "edges": edges,
    }
