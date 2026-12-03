# Tasks — Project Foundation

## Status Key
- ✅ Complete and verified
- ⚠️ Partial — code exists but not fully tested
- ❌ Not started

## Foundation Tasks

| ID | Task | Status | Notes |
|----|------|--------|-------|
| T-PF-01 | Backend directory structure created | ✅ | app/, core/, api/v1/, db/models/, services/, ml/, rag/, llm/ |
| T-PF-02 | FastAPI app with CORS, logging, error handlers, health endpoint | ✅ | main.py complete |
| T-PF-03 | pydantic-settings config from .env with SQLite default | ✅ | config.py complete |
| T-PF-04 | GUID TypeDecorator for SQLite/PostgreSQL compatibility | ✅ | guid_type.py complete |
| T-PF-05 | Dual-engine session (SQLite/PG), WAL pragma, init_db() | ✅ | session.py complete |
| T-PF-06 | All 24 SQLAlchemy models defined | ✅ | 7 model files, all_models list |
| T-PF-07 | Alembic configured (env.py, alembic.ini) | ⚠️ | Config present, no migration generated for current schema |
| T-PF-08 | 14 API routers registered in api/v1/__init__.py | ✅ | All present |
| T-PF-09 | Standardized JSON response envelope | ✅ | create_response() in errors.py |
| T-PF-10 | React 18 + TypeScript + Vite project | ✅ | package.json, vite.config.ts |
| T-PF-11 | Tailwind CSS configured | ✅ | tailwind.config.js, postcss.config.js |
| T-PF-12 | 16-route sidebar navigation | ✅ | Sidebar.tsx with all routes |
| T-PF-13 | Layout shell (Header + Sidebar + Outlet) | ✅ | Layout.tsx |
| T-PF-14 | Typed API client (api.ts) | ✅ | All dataset endpoints typed |
| T-PF-15 | Zustand store | ✅ | appStore.ts: datasets, sidebar, backend status |
| T-PF-16 | Shared TypeScript interfaces | ✅ | types/index.ts |
| T-PF-17 | EmptyState component | ✅ | components/empty-state/EmptyState.tsx |
| T-PF-18 | docker-compose.yml with db + backend + frontend | ✅ | Present |
| T-PF-19 | .env.example and README.md | ✅ | Present |
| T-PF-20 | Verify health endpoint returns 200 | ✅ | Tested manually |
| T-PF-21 | Verify all 24 tables created in SQLite | ⚠️ | Confirmed by server log, no automated test |
| T-PF-22 | Verify frontend 16 routes render | ✅ | Confirmed manually |
| T-PF-23 | Write automated test: health returns ok | ⚠️ | test_health.py exists, needs DB fixture isolation |
| T-PF-24 | Write automated test: all 24 tables exist after init_db() | ❌ | Not written |
| T-PF-25 | Write automated test: error envelope format | ❌ | Not written |
| T-PF-26 | Generate Alembic initial migration for all 24 tables | ❌ | Needed for PostgreSQL production |
| T-PF-27 | Vite proxy /api → :8000 configured | ✅ | vite.config.ts |
| T-PF-28 | Backend settings page: check connection, display config | ✅ | Settings.tsx |

## Remaining Foundation Work (before Phase 2 starts)
1. Write tests T-PF-24 and T-PF-25.
2. Fix T-PF-07: generate Alembic initial migration.
3. Fix UUID-based queries in graph/sensor/rag API files — they use `uuid_mod.UUID()` which returns a UUID object, but GUID type stores strings; queries must compare by string.
