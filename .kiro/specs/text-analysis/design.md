# Design — Industrial Text Analysis

## Processing Pipeline

```
Text dataset (CSV/TXT/DOCX/PDF)
  │
  ▼
Load text records
  CSV/XLSX: concatenate mapped text columns per row
  TXT: split by line
  DOCX: split by paragraph
  PDF: pdfplumber extract_text per page → split by line
  │
  ▼
Preprocessing
  strip, normalize Unicode, filter empty
  │
  ▼
Embeddings
  TextEmbeddingModel.encode(texts) → np.ndarray (n, 384)
  Keep in-memory for this request (not persisted to DB)
  │
  ├── Entity Extraction
  │   hybrid_ner(text) → entities []
  │   Store TextEntity rows per TextRecord
  │
  └── Classification (if labels)
      LogisticRegression on embeddings → cv_f1
      Store in ModelRun.metrics
  │
  ▼
Store TextRecord rows
Return { analysis_id, n_records, n_entities, status }
```

## NER Entity Patterns (rule-based baseline)

```python
ENTITY_PATTERNS = {
    "machine": r"\b(pump|motor|compressor|valve|bearing|gearbox|turbine|generator|conveyor|fan|blower|extruder|boiler|chiller)\b",
    "component": r"\b(shaft|seal|gasket|impeller|coupling|bearing|housing|rotor|stator|cylinder|piston|belt|chain|gear|flange|pipe|tube|hose|fitting)\b",
    "fault": r"\b(leak|leakage|crack|wear|corrosion|erosion|fatigue|overheating|vibration|misalignment|imbalance|looseness|fracture|deformation|galling|scoring|pitting|spalling)\b",
    "symptom": r"\b(noise|temperature\s+rise|pressure\s+drop|excessive|insufficient|reduced|degraded|abnormal|irregular|unusual)\b",
    "failure_mode": r"\b(fatigue\s+failure|overload|cavitation|water\s+hammer|short\s+circuit|bearing\s+failure|seal\s+failure|lubrication\s+failure)\b",
    "maintenance_action": r"\b(replace|repair|inspect|adjust|clean|calibrate|lubricate|tighten|align|balance|weld|rebuild|overhaul|retrofit)\b",
    "possible_cause": r"\b(caused\s+by|due\s+to|result\s+of|because\s+of|root\s+cause|likely\s+cause|probable\s+cause)\b",
}
```

## Key Module Functions

### `app/ml/text/embedding.py`
```python
class TextEmbeddingModel:
    def __init__(model_name="sentence-transformers/all-MiniLM-L6-v2")
    def _load_model() → None  # lazy-loads SentenceTransformer
    def encode(texts: list[str]) → np.ndarray  # (n, 384)
    def encode_single(text: str) → np.ndarray  # (384,)
    def _fallback_encode(texts) → np.ndarray  # hash BOW
```

### `app/ml/text/ner.py`
```python
def extract_entities(text: str) → list[dict]  # {type, text, span_start, span_end, confidence, method}
def extract_entities_batch(texts: list[str]) → list[list[dict]]
def _extract_with_transformer(text) → list[dict]  # lazy loads dslim/bert-base-NER
def _deduplicate_entities(entities) → list[dict]  # remove overlapping, keep longest
```

## Semantic Search Response

```json
POST /api/text/search
Response:
{
  "results": [
    {
      "record_id": "uuid",
      "source_record_id": "42",
      "text": "Pump bearing showing signs of corrosion...",
      "score": 0.87,
      "machine_id": "PUMP-001"
    }
  ],
  "query": "bearing failure"
}
```

## Frontend Entity Highlighting
Each entity rendered as `<span>` with color class:
- machine → blue background
- fault → red background
- symptom → orange background
- component → cyan background
- maintenance_action → teal background
- failure_mode → dark red background
- possible_cause → purple background
