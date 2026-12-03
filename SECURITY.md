# Security Guide

## Security Architecture

This document describes the security controls implemented in the Industrial AI application.

---

## File Upload Security

### Controls Implemented
- **Extension allowlist**: Only permitted extensions are accepted: `jpg, jpeg, png, tiff, bmp, csv, xlsx, json, txt, pdf, docx, zip`. All others → HTTP 400.
- **File size limit**: Configurable via `MAX_UPLOAD_SIZE_MB` (default 500 MB). Content-Length header checked before reading body.
- **Safe filenames**: All uploaded filenames are sanitized — alphanumeric, hyphens, underscores, and dots only. A UUID prefix is added.
- **Path traversal prevention**: Filenames containing `..`, `/`, or `\` are rejected with HTTP 400.
- **Storage isolation**: Each dataset is stored under its own UUID directory.

### Remaining Limitations
- ZIP bomb protection: uploaded ZIP files are not decompressed server-side (ZIP archives are stored as-is; extraction would need additional controls).
- MIME type verification: only file extension is checked, not actual MIME type content.

---

## Application Security

### CORS
- Explicit origin allowlist — no wildcard `*` in production.
- Configured via `CORS_ORIGINS` environment variable.
- Methods restricted to: GET, POST, PUT, PATCH, DELETE, OPTIONS.

### Input Validation
- All API route parameters are validated before database queries.
- UUID format is validated before use in DB filters (raises 404 for invalid format, not 500).
- Body parameters validated via FastAPI/Pydantic — missing required fields return 422.

### SQL Injection
- All database queries use SQLAlchemy ORM with parameterized queries.
- No raw SQL string construction with user input.

### Error Messages
- Production errors return generic messages without internal paths or stack traces.
- The `generic_error_handler` returns `{"code": "INTERNAL_ERROR", "message": "An unexpected error occurred"}`.
- Database connection details are never included in error responses.

---

## Secrets and Configuration

### Controls Implemented
- API keys stored in environment variables only (`.env` file).
- `.env` is in `.gitignore` — never committed.
- `.env.example` contains only placeholder values.
- LLM API key is never logged, never returned in API responses, never included in generated reports.
- `/api/health` returns `llm_configured: true/false` — the key value is never exposed.
- `/api/llm/status` returns model name and base URL — never the key.

### Rules
- Do not add real API keys to `docker-compose.yml`, `Dockerfile`, or any committed file.
- Rotate keys immediately if accidentally committed.

---

## RAG and LLM Security

### Prompt Injection Defense
- Retrieved document content is passed as user context (not system instructions).
- System prompt is set once and not modifiable by retrieved content.
- Retrieved documents are explicitly labelled as untrusted in the prompt construction.
- The LLM is instructed not to execute commands, database operations, or external requests.

### Output Validation
- LLM responses are stored as plain text — not executed or interpreted as code.
- Citations are verified against actually-retrieved chunks, not invented.
- The system explicitly instructs the LLM to state when evidence is insufficient.

### Remaining Limitations
- Adversarial prompt injection via uploaded documents is possible at a sophisticated level. Mitigated by: (1) chunked retrieval limiting context window exposure, (2) explicit system prompt instructions, (3) treating all retrieved content as untrusted data.
- Output filtering for specific harmful content patterns is not implemented.

---

## Privacy and Data Handling

- Uploaded industrial files are stored locally under `UPLOAD_DIR`.
- No data is sent to external services except: (1) LLM API calls when `LLM_API_KEY` is configured.
- Logs do not include sensor values, document content, or file paths beyond necessary context.
- Dataset deletion via DELETE endpoint removes all DB records and signals that files should be cleaned up.

---

## Dependency Security

- All Python dependencies are pinned in `requirements.txt`.
- All Node.js dependencies are pinned in `package-lock.json`.
- Run `pip audit` or `npm audit` to check for known vulnerabilities.

---

## Security Checklist

| Control | Status |
|---------|--------|
| File extension allowlist | ✅ Implemented |
| File size limits | ✅ Implemented |
| Safe filename sanitization | ✅ Implemented |
| Path traversal prevention | ✅ Implemented |
| CORS explicit allowlist | ✅ Implemented |
| SQL injection (ORM parameterized) | ✅ Implemented |
| API input validation | ✅ Implemented |
| Safe error messages | ✅ Implemented |
| API key in env only | ✅ Implemented |
| API key never in responses | ✅ Implemented |
| RAG prompt injection mitigation | ✅ Implemented |
| LLM output not executed | ✅ Implemented |
| ZIP bomb protection | ⚠️ Partial (no extraction) |
| MIME type content verification | ⚠️ Not implemented |
| Rate limiting | ⚠️ Not implemented |
| Authentication/authorization | ⚠️ Not implemented (single-user dev) |
| HTTPS enforcement | ⚠️ Infrastructure-level (not app-level) |
