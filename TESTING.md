# Testing Guide

## Overview

The backend test suite covers all 13 phases. Frontend TypeScript type-checking is enforced via `tsc --noEmit`.

---

## Backend Tests

### Run All Tests

```bash
cd backend
python -m pytest tests/ -v
```

### Run a Specific Suite

```bash
python -m pytest tests/test_health.py -v        # Phase 2 health
python -m pytest tests/test_image.py -v         # Phase 4 image
python -m pytest tests/test_sensor.py -v        # Phase 5 sensor
python -m pytest tests/test_text.py -v          # Phase 6 text
python -m pytest tests/test_fusion.py -v        # Phase 7 fusion
python -m pytest tests/test_graph.py -v         # Phase 8 graph
python -m pytest tests/test_gnn.py -v           # Phase 9 GNN
python -m pytest tests/test_xai.py -v           # Phase 10 XAI
python -m pytest tests/test_rag.py -v           # Phase 11 RAG/LLM
python -m pytest tests/test_evaluation.py -v    # Phase 12 evaluation
python -m pytest tests/test_integration.py -v   # Phase 13 integration
```

### Test Database

All tests use an isolated temporary SQLite database created by `conftest.py`.

- Never uses the production `industrial_ai.db`
- Each test session creates a fresh temporary file DB
- All tables from current models are auto-created before tests run
- Cleaned up after the session

The conftest fixture (`scope="session", autouse=True`) runs before any test and replaces `app.db.session.engine` and `app.db.session.SessionLocal` with the test engine. `get_db()` and `init_db()` both use the dynamic module reference so they always pick up the test engine.

### Test Fixtures

Minimal synthetic fixtures are used. All are clearly labelled as test data:
- `_make_txt_fixture()` — creates a temporary TXT file with obviously fake content
- `_make_sensor_records_with_labels()` — creates 15 synthetic sensor records
- `_make_model_run()` — creates a minimal ModelRun row

**No real industrial data is used in tests.**

### Expected Skip Count

12 tests are expected to skip (not fail) when these libraries are absent:
- 7 image tests: torchvision not installed
- 2 text tests: sentence-transformers not installed
- 3 GNN tests: torch-geometric not installed

Install these for full test coverage:
```bash
pip install torch torchvision sentence-transformers torch-geometric
```

---

## Frontend Type-Checking

```bash
cd frontend
npx tsc --noEmit
```

Expected: 0 errors.

### Frontend Build Test

```bash
cd frontend
npm run build
```

Expected: successful production build in `dist/`.

---

## CI

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs:
1. Backend: Python 3.11, install deps, `pytest tests/ -q`
2. Frontend: Node 20, `npm ci`, `tsc --noEmit`, `npm run build`

Tests that require torchvision/sentence-transformers/torch-geometric skip automatically in CI.

---

## Test Coverage by Phase

| Test File | Phase | Tests | Expected Skips |
|-----------|-------|-------|----------------|
| `test_health.py` | 2 | 3 | 0 |
| `test_image.py` | 4 | 27 | 7 (torchvision) |
| `test_sensor.py` | 5 | 35 | 0 |
| `test_text.py` | 6 | 38 | 2 (sentence-transformers) |
| `test_fusion.py` | 7 | 37 | 0 |
| `test_graph.py` | 8 | 72 | 0 |
| `test_gnn.py` | 9 | 47 | 3 (torch-geometric) |
| `test_xai.py` | 10 | 64 | 0 |
| `test_rag.py` | 11 | 60 | 0 |
| `test_evaluation.py` | 12 | 39 | 0 |
| `test_integration.py` | 13 | ~40 | 0 |

---

## What Is Tested

### Data Integrity
- All candidates start `hypothetical` — never auto-confirmed
- All explanations have `verification_status="inferred"`
- All graph edges have non-null `evidence`
- API key never appears in health/status responses
- Reports never fabricate metrics — missing data shown as "N/A"

### Security
- Unsupported file extensions → 400
- Path traversal filenames → 400
- Empty LLM evidence → 422
- API key not in `/api/health` or `/api/llm/status` responses

### End-to-End Pipeline
- Dataset upload → inspection → mapping → retrieval
- Evaluation run → metrics stored → comparison
- Report generation → file on disk → download

---

## Known Test Limitations

1. **No browser-level E2E tests**: Playwright/Cypress tests are not implemented. Frontend testing is TypeScript type-checking + production build only.
2. **No load tests**: Performance under concurrent load is not measured.
3. **Cytoscape.js graph rendering**: Not unit-tested (browser-only).
4. **LLM response quality**: Not tested (requires LLM API key and human evaluation).
