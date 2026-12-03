# Data Integrity Steering — MANDATORY

These rules are non-negotiable. Every module must enforce them.

## Prohibited Actions
- Generating synthetic datasets, random sensor values, fabricated images, or invented text.
- Hardcoding model predictions or anomaly scores.
- Displaying fake accuracy, F1, or any metric not computed from an actual completed experiment.
- Inventing graph nodes or relationships not supported by actual uploaded data.
- Fabricating root-cause findings or document citations.
- Presenting placeholder results as actual results.
- Displaying zero-filled charts or tables that look like real data but aren't.

## Empty State Requirements
When no uploaded data exists for a page/module:
- Display a named empty-state component with a clear description of what needs to be uploaded.
- Provide sample schema documentation (schema only — no fake records).
- Always allow upload/ingestion from the empty state.
- Show `0` for count stats, never fabricated numbers.
- Do NOT show loading spinners indefinitely — resolve to empty state after the API returns.

## Distinction Layers
Every result must clearly distinguish which of these categories it belongs to:

| Layer | Description | Display label |
|-------|-------------|---------------|
| 1 | **Actual observation** | Directly from uploaded data | "From dataset" |
| 2 | **Model prediction** | Output of a trained model | "Model output" |
| 3 | **Model-inferred relationship** | Graph edge derived from model output | "Inferred" |
| 4 | **Domain knowledge** | From uploaded technical documents (RAG) | "From document" |
| 5 | **Possible root cause** | Ranked candidate — not confirmed | "Possible cause" |
| 6 | **Confirmed physical cause** | User-recorded physical/maintenance evidence | "Confirmed cause" |

## Verification Status (4-value domain)
All analysis tables (`anomalies`, `graph_nodes`, `graph_edges`, `root_cause_candidates`, `explanations`) carry a `verification_status` column.

| Value | When used | Visual style |
|-------|-----------|-------------|
| `verified` | Direct from uploaded data or user-confirmed | Solid green |
| `inferred` | Output of any ML model or NER | Dashed amber |
| `hypothetical` | Graph-ranking derived; root cause candidate not yet confirmed | Dotted red |
| `confirmed` | User recorded physical evidence via POST /api/root-cause/{id}/confirm | Thick solid bright-green |

**No value outside these four is valid.** The DB column is String(50). Implement as a CHECK constraint in the migration.

## Root-Cause Confirmation Rule
1. All root-cause candidates start as `hypothetical`.
2. A candidate is upgraded to `confirmed` ONLY via: `POST /api/root-cause/{candidate_id}/confirm` with `confirmation_evidence` (non-empty text) and optional `linked_record_id`.
3. The upgrade inserts a row into `root_cause_confirmations` and sets `candidate.verification_status = "confirmed"`.
4. No automated process, model, or background job may call this upgrade.
5. The UI must display confirmed candidates with a visually distinct style (see graph-visualization.md).

## Multimodal Matching Integrity
- Only combine records that share a valid Machine ID, Component ID, Inspection ID, Event ID, explicit mapping file, or timestamps within a configured proximity window.
- If records do not match on any criterion → analyse them independently and display a matching report showing unmatched counts and reasons.
- Never create graph edges or fused embeddings from unmatched records.
- Every matched group in the report must show: which modalities are present, which are missing, and the match key used.

## Source Provenance (required on all analysis output)
Every node, edge, prediction, entity, and explanation must retain:
- `source_record_id` — original record ID from the source dataset
- `source_dataset_id` — UUID of the Dataset record
- `source_file` — original uploaded filename
- `timestamp` — when the data was recorded (from the dataset, not processing time)
- `evidence` — human-readable text explaining how this entity was derived
- `verification_status` — one of the 4 values above
- `confidence` — float [0,1] where computable, NULL otherwise

## Model Evaluation Integrity
- Metrics only from actual completed experiments with real data.
- Train/validation/test splits must prevent data leakage (split by machine or by time when appropriate).
- Never display metrics for experiments with status ≠ "completed".
- Exploratory results (no supervision) must be labeled "Exploratory" — never mixed with supervised model metrics.
- Training history (loss/metric per epoch) must be stored and displayable.
