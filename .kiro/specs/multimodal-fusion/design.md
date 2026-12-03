# Design — Multimodal Feature Fusion

## Matching Algorithm

```python
def match_records(image_records, sensor_records, text_records, strategy, window_min):
    matched = []
    unmatched = {"image": [], "sensor": [], "text": []}
    
    if strategy in ("auto", "inspection_id"):
        _match_by_inspection_id(image_records, sensor_records, text_records, matched, unmatched)
    
    if not matched or strategy in ("auto", "machine_timestamp"):
        _match_by_machine_timestamp(image_records, sensor_records, text_records, window_min, matched, unmatched)
    
    return matched, unmatched
```

### Strategy 1: Inspection ID
```python
def _match_by_inspection_id(img_recs, sen_recs, txt_recs, ...):
    # Group all records by inspection_id value
    by_id = defaultdict(lambda: {"image":[], "sensor":[], "text":[]})
    for r in img_recs: if r.inspection_id: by_id[r.inspection_id]["image"].append(r)
    for r in sen_recs: if r.inspection_id: by_id[r.inspection_id]["sensor"].append(r)
    for r in txt_recs: if r.inspection_id: by_id[r.inspection_id]["text"].append(r)
    
    for ins_id, groups in by_id.items():
        n_modalities = sum(1 for v in groups.values() if v)
        if n_modalities >= 2:
            matched.append(build_group(ins_id, "inspection_id", groups))
        else:
            mark_unmatched(groups, unmatched)
```

### Strategy 2: Machine + Timestamp
```python
def _match_by_machine_timestamp(img, sen, txt, window_min, ...):
    machines = set(r.machine_id for r in img+sen+txt if r.machine_id)
    window = timedelta(minutes=window_min)
    
    for machine in machines:
        m_img = [r for r in img if r.machine_id == machine and r.timestamp]
        m_sen = [r for r in sen if r.machine_id == machine and r.timestamp]
        m_txt = [r for r in txt if r.machine_id == machine and r.timestamp]
        
        for img_r in m_img:
            for sen_r in m_sen:
                if abs(img_r.timestamp - sen_r.timestamp) <= window:
                    # find closest text
                    txt_r = closest_within_window(img_r.timestamp, m_txt, window)
                    matched.append(build_group(machine, f"machine_id+ts±{window_min}min", img_r, sen_r, txt_r))
```

## Fusion Methods

### Early Fusion (Concatenation)
```python
def early_fusion(group, image_emb, sensor_emb, text_emb):
    present = [e for e in [image_emb, sensor_emb, text_emb] if e is not None]
    fused = np.concatenate(present, axis=-1)  # dim = sum of present dims
    return fused
```

### Late Fusion (Weighted Average)
```python
def late_fusion(group, image_score, sensor_score, text_score, weights=(0.4, 0.4, 0.2)):
    scores = [(s, w) for s, w in zip([image_score, sensor_score, text_score], weights) if s is not None]
    w_sum = sum(w for _, w in scores)
    return sum(s * w / w_sum for s, w in scores)
```

## Matching Report Builder
```python
def build_matching_report(matched, unmatched, strategy, window_min):
    return {
        "matching_method": describe_strategy(strategy, window_min),
        "total_matched_groups": len(matched),
        "total_unmatched": {k: len(v) for k, v in unmatched.items()},
        "matched_groups": matched[:100],  # cap for display
        "data_quality_warnings": generate_warnings(matched, unmatched)
    }
```

## Frontend Layout
```
┌─────────────────────────────────────────────────────────┐
│ Multimodal Analysis                                      │
│                                                         │
│  Image dataset:  [dropdown ▾]  Sensor: [dropdown ▾]     │
│  Text dataset:   [dropdown ▾]                           │
│  Strategy: [auto ▾]  Timestamp window: [30 min]        │
│                                         [Run ▶]         │
└─────────────────────────────────────────────────────────┘

Matching Report:
  ✅ 12 matched groups  ⚠️ 5 unmatched images
  [Data quality warnings: yellow banner]

Matched Groups Table:
  Group | Machine | Image | Sensor | Text | Missing
  G001  | M-001   | ✅    | ✅     | ❌  | text
  G002  | M-001   | ✅    | ✅     | ✅  | -
```
