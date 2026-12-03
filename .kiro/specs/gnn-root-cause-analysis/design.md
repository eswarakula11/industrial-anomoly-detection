# Design — GNN Root-Cause Analysis

## Service Design

```python
# app/services/gnn_service.py

def rank_root_causes(db, analysis_id_str, model_name="exploratory", top_k=10):
    nodes = db.query(GraphNode).filter(GraphNode.analysis_id == analysis_id_str).all()
    edges = db.query(GraphEdge).filter(GraphEdge.analysis_id == analysis_id_str).all()
    
    if model_name == "exploratory":
        candidates = _exploratory_ranking(db, analysis_id_str, nodes, edges, top_k)
        supervision_type = "exploratory"
    else:
        # Requires labels in the graph nodes
        candidates = _gnn_ranking(db, analysis_id_str, nodes, edges, model_name, top_k)
        supervision_type = "trained"
    
    # Clear old candidates, save new
    db.query(RootCauseCandidate).filter(RootCauseCandidate.analysis_id == analysis_id_str).delete()
    for i, c in enumerate(candidates):
        db.add(RootCauseCandidate(
            analysis_id=analysis_id_str,
            node_id=c["node_id"],
            rank=i+1, score=c["score"], model_name=model_name,
            supervision_type=supervision_type,
            verification_status="hypothetical",  # ALWAYS starts hypothetical
            candidate_description=c["description"],
            supporting_nodes=c["supporting_nodes"],
            evidence_paths=c["evidence_paths"],
            source_records=c["source_records"],
            evidence=c["evidence"],
        ))
    db.commit()
```

## Exploratory Ranking

```python
def _exploratory_ranking(db, analysis_id_str, nodes, edges, top_k):
    import networkx as nx
    
    G = nx.DiGraph()
    for n in nodes: G.add_node(str(n.id), type=n.type, score=n.score or 0)
    for e in edges: G.add_edge(str(e.source_node_id), str(e.target_node_id))
    
    anomaly_nodes = {str(n.id) for n in nodes if n.type in ("anomaly", "defect", "symptom")}
    candidate_types = {"machine", "component"}
    centrality = nx.degree_centrality(G)
    
    scored = []
    for node in nodes:
        if node.type not in candidate_types: continue
        node_id = str(node.id)
        
        # Anomaly proximity: 1 / (1 + shortest path to nearest anomaly)
        proximity = 0
        for an_id in anomaly_nodes:
            try:
                d = nx.shortest_path_length(G.to_undirected(), node_id, an_id)
                proximity = max(proximity, 1 / (1 + d))
            except nx.NetworkXNoPath: pass
        
        # Aggregated anomaly score of neighbours
        neighbors = list(G.neighbors(node_id))
        agg = np.mean([G.nodes[n].get("score", 0) for n in neighbors if G.nodes[n].get("type") == "anomaly"]) if neighbors else 0
        
        score = 0.4 * proximity + 0.3 * centrality.get(node_id, 0) + 0.3 * float(agg)
        
        # Evidence paths
        paths = []
        for an_id in list(anomaly_nodes)[:3]:
            try:
                path = nx.shortest_path(G.to_undirected(), node_id, an_id)
                if len(path) <= 5: paths.append(path)
            except nx.NetworkXNoPath: pass
        
        scored.append({
            "node_id": node_id,
            "score": round(score, 4),
            "description": f"Possible root cause: {node.label} (proximity={proximity:.3f}, centrality={centrality.get(node_id,0):.3f})",
            "supporting_nodes": [n for n in neighbors if G.nodes[n].get("type") in ("anomaly","defect","symptom")][:5],
            "evidence_paths": paths[:3],
            "source_records": [node.record_id] if node.record_id else [],
            "evidence": f"Exploratory: proximity={proximity:.3f}, centrality={centrality.get(node_id,0):.3f}, agg_anomaly={agg:.3f}"
        })
    
    return sorted(scored, key=lambda x: -x["score"])[:top_k]
```

## Confirmation Endpoint

```python
# app/api/v1/root_cause.py

@router.post("/{candidate_id}/confirm")
async def confirm_root_cause(candidate_id: str, body: dict, db: Session = Depends(get_db)):
    evidence = body.get("confirmation_evidence", "").strip()
    if not evidence:
        raise ValidationError("confirmation_evidence must not be empty")
    
    c_id = str(uuid.UUID(candidate_id))  # validate
    candidate = db.query(RootCauseCandidate).filter(RootCauseCandidate.id == c_id).first()
    if not candidate: raise NotFoundError("Candidate not found")
    
    # Insert confirmation record
    db.add(RootCauseConfirmation(
        candidate_id=candidate.id,
        confirmed_by=body.get("confirmed_by", "user"),
        confirmation_evidence=evidence,
        linked_record_id=body.get("linked_record_id"),
    ))
    
    # Upgrade status
    candidate.verification_status = "confirmed"
    db.commit()
    
    return create_response({"candidate_id": candidate_id, "status": "confirmed"})
```

## PyTorch Geometric GNN (supervised path)

```python
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

class GCNModel(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
    
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)
```
