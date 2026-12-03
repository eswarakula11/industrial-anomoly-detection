# Tasks — Knowledge Graph

| ID | Task | Status |
|----|------|--------|
| T-KG-01 | Fix UUID-string bug in graph_service.py (all queries use string form) | ❌ |
| T-KG-02 | Implement build_graph(): machine + anomaly nodes + HAS_ANOMALY edges | ⚠️ Outline |
| T-KG-03 | Implement build_graph(): sensor nodes + HAS_SENSOR edges | ⚠️ |
| T-KG-04 | Implement build_graph(): image_inspection + INSPECTED_BY + SHOWS_DEFECT | ⚠️ |
| T-KG-05 | Implement build_graph(): text_report + DESCRIBED_BY | ⚠️ |
| T-KG-06 | Implement build_graph(): symptom/defect nodes + HAS_SYMPTOM edges | ⚠️ |
| T-KG-07 | Implement build_graph(): root_cause_candidate nodes + POSSIBLE_CAUSE edges | ❌ |
| T-KG-08 | Implement build_graph(): technical_document + SUPPORTED_BY_DOCUMENT edges | ❌ |
| T-KG-09 | Implement get_graph_cytoscape(): serialize to Cytoscape element format | ⚠️ Outline |
| T-KG-10 | Implement compute_graph_analytics() with NetworkX | ⚠️ Outline |
| T-KG-11 | Fix UUID-string bug in graph API endpoints (nodes, edges, paths) | ❌ |
| T-KG-12 | Build CytoscapeGraph.tsx React component | ❌ CRITICAL MISSING |
| T-KG-13 | Style all 12 node types (color + shape) | ❌ |
| T-KG-14 | Style all 4 edge verification states (solid/dashed/dotted) | ❌ |
| T-KG-15 | Build GraphNodeDetail.tsx right panel | ❌ |
| T-KG-16 | Build GraphEdgeDetail.tsx right panel | ❌ |
| T-KG-17 | Build GraphToolbar.tsx (reset, export, layout) | ❌ |
| T-KG-18 | Build GraphFilters.tsx (node type, edge type, machine, status) | ❌ |
| T-KG-19 | Build GraphSearchBar.tsx (search by name/ID) | ❌ |
| T-KG-20 | Build GraphLegend.tsx | ❌ |
| T-KG-21 | Implement zoom/pan/drag interactions | ❌ |
| T-KG-22 | Implement node/edge selection → detail panel | ❌ |
| T-KG-23 | Implement search: highlight matching nodes | ❌ |
| T-KG-24 | Implement filter: show/hide by type/status | ❌ |
| T-KG-25 | Implement expand/collapse neighbours | ❌ |
| T-KG-26 | Implement root-cause path highlighting | ❌ |
| T-KG-27 | Implement export JSON/PNG | ❌ |
| T-KG-28 | Build KnowledgeGraphExplorer.tsx full page | ❌ |
| T-KG-29 | Build GraphAnalyticsPanel.tsx with disclaimer | ❌ |
| T-KG-30 | Build empty state | ❌ |
| T-KG-31 | Write test: build_graph() creates machine + anomaly nodes | ❌ |
| T-KG-32 | Write test: every node has verification_status | ❌ |
| T-KG-33 | Write test: analytics endpoint returns degree_centrality dict | ❌ |
| T-KG-34 | Write test: Cytoscape renders without console errors | ❌ |
