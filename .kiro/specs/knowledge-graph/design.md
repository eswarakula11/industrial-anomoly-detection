# Design — Knowledge Graph

## Graph Construction Service

```python
# app/services/graph_service.py

def build_graph(db, analysis_id_str: str) -> dict:
    # 1. Clear existing nodes/edges for this analysis_id
    # 2. Query anomalies for this analysis
    # 3. For each anomaly:
    #    - get_or_create machine node (from machine_id)
    #    - create anomaly node
    #    - create HAS_ANOMALY edge (machine → anomaly) [inferred]
    #    - if sensor: create sensor node, HAS_SENSOR edge
    #    - if image: create image_inspection node, INSPECTED_BY + SHOWS_DEFECT edges
    # 4. Query text_records for this dataset
    #    - create text_report nodes
    #    - create DESCRIBED_BY edges
    #    - for each text_entity: create symptom/fault nodes + HAS_SYMPTOM edges
    # 5. db.commit()
    # 6. Return { n_nodes, n_edges, analysis_id }
```

### Key Fix Required (UUID-string bug)
All queries using `analysis_id` must use the STRING form, not `uuid_mod.UUID()` object:
```python
# WRONG (breaks GUID string type):
analysis_uuid = uuid_mod.UUID(analysis_id)
db.query(GraphNode).filter(GraphNode.analysis_id == analysis_uuid)

# CORRECT:
analysis_id_str = str(uuid_mod.UUID(analysis_id))  # validate then stringify
db.query(GraphNode).filter(GraphNode.analysis_id == analysis_id_str)
```

## Cytoscape.js Element Format

### Node Element
```json
{
  "data": {
    "id": "graph-node-uuid",
    "label": "PUMP-001",
    "type": "machine",
    "record_id": "MACHINE-001",
    "source_dataset": "Sensor Dataset A",
    "source_file": "sensors.csv",
    "timestamp": "2024-03-15T10:30:00",
    "verification_status": "verified",
    "confidence": null,
    "prediction": null,
    "score": null,
    "evidence": "Machine ID from column 'machine_id' in sensors.csv"
  }
}
```

### Edge Element
```json
{
  "data": {
    "id": "graph-edge-uuid",
    "source": "machine-node-id",
    "target": "anomaly-node-id",
    "type": "HAS_ANOMALY",
    "verification_status": "inferred",
    "confidence": 0.89,
    "evidence": "Isolation Forest detected anomaly (score=0.89)",
    "provenance": "model_prediction"
  }
}
```

## Frontend Component Architecture

```
frontend/src/components/graph/
├── CytoscapeGraph.tsx          Main Cytoscape canvas component
├── GraphNodeDetail.tsx         Right panel: node fields
├── GraphEdgeDetail.tsx         Right panel: edge fields
├── GraphToolbar.tsx            Reset, export, layout selector
├── GraphFilters.tsx            Left panel: filter checkboxes
├── GraphSearchBar.tsx          Node search input
├── GraphLegend.tsx             Node colors/shapes + edge styles
└── GraphAnalyticsPanel.tsx     Degree/betweenness centrality display
```

### CytoscapeGraph.tsx Core
```tsx
import CytoscapeComponent from 'react-cytoscapejs';
import Cytoscape from 'cytoscape';
import coseBilkent from 'cytoscape-cose-bilkent';
Cytoscape.use(coseBilkent);

const nodeStyles = [
  { selector: 'node[type = "machine"]',
    style: { 'background-color': '#3b82f6', 'shape': 'rectangle' } },
  { selector: 'node[type = "anomaly"]',
    style: { 'background-color': '#ef4444', 'shape': 'triangle' } },
  // ... all 12 types
  { selector: 'edge[verification_status = "verified"]',
    style: { 'line-style': 'solid', 'line-color': '#10b981', 'width': 2 } },
  { selector: 'edge[verification_status = "inferred"]',
    style: { 'line-style': 'dashed', 'line-color': '#f59e0b' } },
  { selector: 'edge[verification_status = "hypothetical"]',
    style: { 'line-style': 'dotted', 'line-color': '#ef4444' } },
  { selector: 'edge[verification_status = "confirmed"]',
    style: { 'line-style': 'solid', 'line-color': '#22c55e', 'width': 3 } },
];
```

## Path Highlighting (Root-Cause Mode)
```javascript
// When user clicks "Highlight paths" on a root_cause_candidate node:
cy.elements().removeClass('highlighted dimmed');
const paths = evidencePaths; // from API
paths.forEach(path => {
  path.forEach(nodeId => cy.$('#' + nodeId).addClass('highlighted'));
});
cy.elements(':not(.highlighted)').addClass('dimmed');
```

## NetworkX Analytics (backend)
```python
import networkx as nx

def compute_graph_analytics(db, analysis_id_str):
    nodes = db.query(GraphNode).filter(GraphNode.analysis_id == analysis_id_str).all()
    edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == analysis_id_str).all()
    
    G = nx.DiGraph()
    for n in nodes: G.add_node(str(n.id), type=n.type, label=n.label)
    for e in edges: G.add_edge(str(e.source_node_id), str(e.target_node_id), type=e.type)
    
    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "degree_centrality": dict(sorted(nx.degree_centrality(G).items(), key=lambda x: -x[1])[:10]),
        "betweenness_centrality": dict(sorted(nx.betweenness_centrality(G).items(), key=lambda x: -x[1])[:10]),
        "connected_components": nx.number_connected_components(G.to_undirected()),
        "disclaimer": "Graph metrics describe structural properties only — they do not prove causation."
    }
```
