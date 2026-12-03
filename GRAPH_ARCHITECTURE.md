# Graph Architecture

## Knowledge Graph Design

### Node Types (12)

| Node Type | Color | Shape | Description |
|-----------|-------|-------|-------------|
| Machine | Blue | Rectangle | Physical machine unit |
| Component | Cyan | RoundRect | Machine sub-component |
| Sensor | Green | Ellipse | Sensor attached to component |
| Image Inspection | Orange | Diamond | Image-based inspection event |
| Text Report | Purple | Hexagon | Maintenance/fault text record |
| Anomaly | Red | Triangle | Detected anomaly (any modality) |
| Symptom | Yellow | Ellipse | Reported symptom from text |
| Defect | Red-Orange | Diamond | Image-detected defect |
| Failure Mode | Dark Red | Triangle | Classified failure mode |
| Root Cause Candidate | Gold | Star | Ranked possible root cause |
| Maintenance Action | Teal | RoundRect | Action taken or recommended |
| Technical Document | Gray | Hexagon | RAG-retrieved document chunk |

### Edge Types (13)

| Edge Type | Source → Target | Verification | Description |
|-----------|-----------------|-------------|-------------|
| HAS_COMPONENT | Machine → Component | verified | Machine contains component |
| HAS_SENSOR | Component → Sensor | verified | Component has sensor |
| INSPECTED_BY | Component → Image Inspection | verified | Component inspected by image |
| PRODUCED_IMAGE | Inspection → Defect | inferred | Image analysis found defect |
| DESCRIBED_BY | Component → Text Report | verified | Component described in text |
| HAS_ANOMALY | Sensor → Anomaly | inferred | Sensor has anomaly (model) |
| SHOWS_DEFECT | Inspection → Defect | inferred | Image shows defect (model) |
| HAS_SYMPTOM | Text Report → Symptom | inferred | Text mentions symptom (NER) |
| ASSOCIATED_WITH | Any → Any | verified | General association from data |
| POSSIBLE_CAUSE | Anomaly → Root Cause | hypothetical | Graph analysis suggests cause |
| REQUIRES_INSPECTION | Root Cause → Inspection | hypothetical | Cause suggests inspection |
| RESOLVED_BY | Root Cause → Maintenance Action | inferred | Action addresses cause |
| SUPPORTED_BY_DOCUMENT | Root Cause → Document | verified | RAG retrieval supports cause |

## Graph Construction

### Input Sources
- Dataset mappings (Machine ID, Component ID, Sensor ID relationships).
- Image analysis results (defects, anomaly scores).
- Sensor analysis results (anomalies, abnormal readings).
- Text analysis results (entities, symptoms, faults).
- Multimodal matching results (cross-modal groups).
- GNN root-cause ranking (candidates, scores).
- RAG retrieval results (supporting documents).

### Construction Order
1. Create Machine nodes (from machine IDs in datasets).
2. Create Component nodes, link with HAS_COMPONENT.
3. Create Sensor nodes, link with HAS_SENSOR.
4. Create Image Inspection nodes, link with INSPECTED_BY.
5. Create Text Report nodes, link with DESCRIBED_BY.
6. Create Anomaly nodes (from sensor/image analysis), link with HAS_ANOMALY / SHOWS_DEFECT.
7. Create Symptom/Defect nodes (from text/image analysis), link with HAS_SYMPTOM.
8. Create Root Cause Candidate nodes (from GNN ranking), link with POSSIBLE_CAUSE.
9. Create Technical Document nodes (from RAG), link with SUPPORTED_BY_DOCUMENT.
10. Compute graph analytics (centrality, components, communities).

### Provenance Metadata (per node/edge)
- `record_id`: Original record ID from source dataset.
- `source_dataset`: Dataset name.
- `source_file`: Source file name.
- `timestamp`: When the data was recorded.
- `evidence`: Human-readable evidence description.
- `verification_status`: verified / inferred / hypothetical.
- `confidence`: Float [0,1] where calculable.

## Visualization (Cytoscape.js)

### Layout
- Default: cose (force-directed).
- Alternatives: breadthfirst, concentric, grid, circle.

### Edge Style by Verification Status
| Status | Line Style | Color |
|--------|-----------|-------|
| verified | solid | green |
| inferred | dashed | amber |
| hypothetical | dotted | red |

### Interactions
- Zoom (mouse wheel), pan (drag canvas), drag nodes.
- Click node/edge → detail panel.
- Search bar → highlight matching nodes.
- Filters: node type, edge type, machine, verification status.
- Expand/collapse: show/hide neighbors of selected node.
- Path highlighting: BFS from root cause to evidence nodes.
- Reset: return to default view.
- Export: JSON (full data) or PNG (rendered image).

### Root-Cause Graph Mode
- Root cause candidates displayed as gold stars.
- Highest-ranked candidate path highlighted (thick green edges).
- Alternative paths shown with thinner edges.
- Evidence nodes (images, sensors, text, documents) highlighted along paths.
- Legend overlay showing all node/edge types.

## Graph Analytics

| Metric | Method | Interpretation |
|--------|--------|----------------|
| Degree centrality | NetworkX | How connected a node is |
| Betweenness centrality | NetworkX | Bridge importance |
| Connected components | NetworkX | Isolated subgraphs |
| Community detection | NetworkX greedy_modularity | Natural groupings |
| Neighborhood exploration | BFS/DFS | Local structure |
| Evidence path analysis | Shortest path | Root cause → evidence chain |

**Important**: Graph metrics describe structure, not causation. The application never claims graph metrics prove causation.
