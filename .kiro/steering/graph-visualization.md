# Graph Visualization Steering — Cytoscape.js

## Primacy
The interactive knowledge graph is one of the most important outputs of the application. It MUST be implemented using Cytoscape.js and must be fully interactive — not a static image or a demo with hardcoded data.

## Mandatory Graph Structure (when data supports it)
```
Machine  [verified, blue rectangle]
  ├── Component  [verified, cyan roundrect]
  │     ├── Sensor  [verified, green ellipse]
  │     │     └── Anomaly  [inferred, red triangle]
  │     ├── Image Inspection  [verified, orange diamond]
  │     │     └── Defect  [inferred, red-orange diamond]
  │     └── Text Report  [verified, purple hexagon]
  │           └── Symptom  [inferred, yellow ellipse]
  └── Root Cause Candidate  [hypothetical→confirmed, gold/green star]
        ├── Technical Document  [verified, gray hexagon]
        └── Maintenance Action  [hypothetical, teal roundrect]
```
Build this structure ONLY when actual uploaded data supports it. Never fabricate nodes or edges.

---

## Node Types (Canonical — use exactly these DB values)

| Canonical Name          | DB type string         | Color      | Hex       | Shape      |
|-------------------------|------------------------|------------|-----------|------------|
| Machine                 | `machine`              | Blue       | #3b82f6   | rectangle  |
| Component               | `component`            | Cyan       | #06b6d4   | roundrectangle |
| Sensor                  | `sensor`               | Green      | #22c55e   | ellipse    |
| Image Inspection        | `image_inspection`     | Orange     | #f97316   | diamond    |
| Text Report             | `text_report`          | Purple     | #a855f7   | hexagon    |
| Anomaly                 | `anomaly`              | Red        | #ef4444   | triangle   |
| Symptom                 | `symptom`              | Yellow     | #eab308   | ellipse    |
| Defect                  | `defect`               | Red-Orange | #f97316   | diamond    |
| Failure Mode            | `failure_mode`         | Dark Red   | #991b1b   | triangle   |
| Root Cause Candidate    | `root_cause_candidate` | Gold       | #f59e0b   | star       |
| Maintenance Action      | `maintenance_action`   | Teal       | #14b8a6   | roundrectangle |
| Technical Document      | `technical_document`   | Gray       | #6b7280   | hexagon    |

---

## Edge Types (Canonical)

| Edge type             | Source → Target                       | verification_status |
|-----------------------|---------------------------------------|---------------------|
| HAS_COMPONENT         | machine → component                   | verified            |
| HAS_SENSOR            | component → sensor                    | verified            |
| INSPECTED_BY          | component → image_inspection          | verified            |
| PRODUCED_IMAGE        | component → defect                    | inferred            |
| DESCRIBED_BY          | component → text_report               | verified            |
| HAS_ANOMALY           | sensor → anomaly                      | inferred            |
| SHOWS_DEFECT          | image_inspection → defect             | inferred            |
| HAS_SYMPTOM           | text_report → symptom                 | inferred            |
| ASSOCIATED_WITH       | any → any (shared ID association)     | verified            |
| POSSIBLE_CAUSE        | anomaly → root_cause_candidate        | hypothetical        |
| REQUIRES_INSPECTION   | root_cause_candidate → maintenance_action | hypothetical    |
| RESOLVED_BY           | root_cause_candidate → maintenance_action | inferred        |
| SUPPORTED_BY_DOCUMENT | root_cause_candidate → technical_document | verified        |
| CONFIRMED_BY_EVIDENCE | root_cause_candidate → (confirmation) | confirmed           |

---

## Edge Visual Styles by verification_status

| Status       | Line style | Color   | Hex       | Width |
|--------------|-----------|---------|-----------|-------|
| verified     | solid     | Green   | #10b981   | 2px   |
| inferred     | dashed    | Amber   | #f59e0b   | 2px   |
| hypothetical | dotted    | Red     | #ef4444   | 2px   |
| confirmed    | solid     | Bright green | #22c55e | 3px |

---

## Node Visual Styles by verification_status

| Status       | Style modifier |
|--------------|----------------|
| verified     | Normal — full color fill |
| inferred     | 2px light grey border overlay |
| hypothetical | Dashed border (stroke-dasharray) |
| confirmed    | 3px bright-green border + badge overlay |

---

## Required Cytoscape.js Interactions

| Interaction | Implementation |
|-------------|---------------|
| Zoom | Mouse wheel + +/- buttons |
| Pan | Click-drag on canvas |
| Drag nodes | Drag individual nodes |
| Select node | Click → open node detail panel (right) |
| Select edge | Click → open edge detail panel (right) |
| Search | Text input → highlight matching nodes by label or record_id |
| Filter node types | Checkbox panel → show/hide nodes by type |
| Filter edge types | Checkbox panel → show/hide edges by type |
| Filter by machine | Dropdown → show only nodes related to selected machine |
| Filter by status | Checkbox → verified / inferred / hypothetical / confirmed |
| Expand neighbours | Button on selected node → fetch and show 1-hop neighbours |
| Collapse subtree | Collapse children of a selected node |
| Highlight path | Select root-cause candidate → highlight BFS path to evidence nodes |
| Reset view | Button → fit all nodes into viewport |
| Export JSON | Download full Cytoscape element JSON |
| Export PNG | Screenshot using Cytoscape `png()` method |
| Layout switch | Dropdown: cose (default), breadthfirst, concentric, grid |

---

## Node Detail Panel (shown when a node is selected)

Fields to display:
- Node ID (internal), canonical type, human-readable label
- Machine/component association
- Source record ID (from original dataset)
- Source dataset name + source file
- Timestamp (from original data)
- Model prediction (if applicable)
- Anomaly score (if applicable)
- Verification status (with color badge)
- Evidence description (text)

---

## Edge Detail Panel (shown when an edge is selected)

Fields to display:
- Source node label + type
- Target node label + type
- Relationship type (e.g., HAS_ANOMALY)
- Evidence text
- Provenance (how this edge was created: dataset_mapping / model_prediction / ner / graph_ranking / user_confirmed)
- Verification status (with color badge)
- Confidence (float, or "N/A")

---

## Root-Cause Graph Mode

Activated after root-cause ranking is run:
1. Root-cause candidates shown as gold stars (hypothetical) or bright-green stars (confirmed).
2. Highest-ranked candidate: its path to evidence nodes highlighted with thick bright-green edges.
3. Alternative paths shown with thinner edges.
4. All evidence nodes on the path are highlighted.
5. Legend displayed (node colors/shapes + edge line styles).

---

## Graph Legend (required element)

Must appear as an overlay or sidebar panel showing:
- All 12 node types with their color square and shape label.
- All 4 edge styles (solid/dashed/dotted/thick-solid) with their meaning.
- Verification status badges.

---

## Graph Analytics Panel (optional, toggle)

Computed on the backend with NetworkX and displayed in a side panel:
- Degree centrality (top 5 nodes by score)
- Betweenness centrality (top 5 nodes)
- Number of connected components
- Community count (greedy modularity)

**IMPORTANT**: Always accompany analytics with the disclaimer: "Graph metrics describe structural properties only — they do not prove causation."

---

## Performance Rules
- Target: up to ~5,000 nodes and ~10,000 edges without visible lag.
- For larger graphs: filter to the neighbourhood of selected machines before sending to frontend.
- Use server-side pagination for nodes/edges API; load visible subset into Cytoscape.
- Layout runs only on the visible subset, not the full graph.
- Default layout: `cose` (force-directed, handles sparse industrial graphs well).
