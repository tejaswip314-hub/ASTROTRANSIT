# ASTROTRANSIT Deployment Guide (Phase 22; public portfolio readiness Phase 23B)

Deployment of the existing React/Vite frontend and FastAPI backend from a
clean Git clone. This is deployment engineering only: no scientific
algorithms, model semantics, or inference behavior change.

> **PUBLIC PORTFOLIO DEPLOYMENT (Phase 23B):** the first public deployment
> is a **read-only portfolio demo**, not a public analysis service. The
> backend has **no authentication and no rate limiting**, so the public
> Render service MUST run with `ASTROTRANSIT_PUBLIC_DEMO_MODE=true` (and
> `ASTROTRANSIT_MAST_RETRIEVAL_ENABLED=false` initially). In that mode
> uploads, analysis/BLS, target jobs, MAST retrieval, and CNN loading fail
> closed with structured HTTP 403 at the middleware, route, and service
> layers; only health/readiness/metrics/status and read-only metadata are
> public. **Never** expose the backend publicly with public demo mode off.
> The Docker Compose setup below remains a private-staging fallback
> (trusted network / VPN / SSH tunnel) with demo mode off.

## Architecture

```
browser ──► frontend (nginx:80, host ${ASTROTRANSIT_HTTP_PORT:-8080})
              │  serves static Vite build (SPA fallback)
              │  proxy_pass /api/ ──► backend:8000
              ▼
            backend (uvicorn, 1 worker, host 127.0.0.1:${ASTROTRANSIT_BACKEND_PORT:-8000})
              ├── src/astrotransit (pipeline + inference)
              ├── /models/phase5/best_model.keras  (bind mount, read-only)
              └── /app/data/cache/mast_downloads    (named volume)
```

- **Frontend image:** multi-stage `node:24-alpine` build (`npm ci`, pinned
  `package-lock.json`) → `nginx:1.27-alpine` runtime. The Vite dev proxy is
  never used in production; `VITE_API_BASE_URL=/api/v1` (same-origin
  relative) is baked at build time.
- **Backend image:** multi-stage `python:3.11-slim`; all dependencies from
  the pinned `requirements.txt`; selective `COPY` of `src/`, `backend/`,
  `config/`, `data/manifests/` only. No venvs, caches, raw data,
  datasets, model outputs, or Git metadata (`.dockerignore`).
- **Single backend worker is mandatory.** Jobs, analyses, and the loaded
  model singleton are in-process state; `--workers > 1` would break job
  tracking and multiply model memory.

## Public portfolio deployment (Vercel + Render, Phase 23B)

```
browser ──► Vercel (frontend/, Vite static build)
              │  fetch VITE_API_BASE_URL (build-time)
              ▼
            Render (native Python, uvicorn --workers 1, $PORT)
              ├── ASTROTRANSIT_PUBLIC_DEMO_MODE=true  (execution disabled)
              ├── ASTROTRANSIT_MAST_RETRIEVAL_ENABLED=false (initially)
              └── Phase 5 checkpoint: absent initially = degraded (below)
```

Three facts must stay distinct:

- **Application deployment readiness** — Vercel + Render configuration
  below makes the read-only portfolio servable.
- **CNN checkpoint availability** — the verified Phase 5 checkpoint is
  *not* in Git and is absent on a fresh Render clone, so serving reports
  `checkpoint_present: false` and `/ready` is `degraded` until an operator
  provisions it (see Render checkpoint provisioning). The portfolio must
  not depend on it being present.
- **CNN scientific validation** — unchanged and still **not validated**:
  the serving checkpoint is experimental / `not_domain_validated`; no
  threshold or performance claim exists. Phase 19A is never served.

### Vercel (frontend)

Create the project from the GitHub repo and set:

| Setting | Value |
|---|---|
| Root Directory | `frontend` |
| Framework Preset | Vite |
| Install Command | `npm ci` (uses tracked `frontend/package-lock.json`) |
| Build Command | `npm run build` (`tsc && vite build`) |
| Output Directory | `dist` |

Environment variable (Production; set **before** building — it is inlined
at build time, so changing it requires a redeploy):

```
VITE_API_BASE_URL=https://<render-service>.onrender.com/api/v1
```

Replace `<render-service>` with the actual Render service name once you
create it; no real URL is committed in this repo. Without this variable
the frontend falls back to the relative `/api/v1` path, which would hit
the Vercel origin and fail — never rely on that fallback, and never set a
`localhost` URL in a production build (the only localhost proxy is the
Vite *dev* server in `frontend/vite.config.ts`, unused in production).
Create the Render service first, then the Vercel project, so the URL is
known at first build. Preview deployments: CORS below only allows the
production origin, so previews will be blocked by the browser unless you
explicitly add each preview origin.

### Render (backend, native Python — no Docker)

Create a native Python web service from the same repo (root directory =
repo root) and set:

| Setting | Value |
|---|---|
| Python version | env `PYTHON_VERSION=3.11.x` (repo requires `>=3.11,<3.12`; pick a current 3.11.x offered by Render — this env var is **mandatory**, there is no `.python-version` in the repo) |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --workers 1` |
| Health Check Path | `/api/v1/health` |

The app does not read `PORT` itself; the start command must expand
`$PORT` (Render injects it; default 10000) exactly as shown. **One worker
only** — jobs, analyses, and the model singleton are in-process state.
Choose an instance with enough RAM for the TensorFlow-heavy import graph
(verify current plan specs in the Render dashboard; free-tier spin-down
also loses in-memory state and adds cold starts). Do not set `PORT`
manually.

Runtime environment variables (see [Environment variables](#environment-variables)):

```
PYTHON_VERSION=3.11.x
ASTROTRANSIT_PUBLIC_DEMO_MODE=true
ASTROTRANSIT_MAST_RETRIEVAL_ENABLED=false
ASTROTRANSIT_CORS_ORIGINS=https://<your-app>.vercel.app
ASTROTRANSIT_LOG_LEVEL=INFO
ASTROTRANSIT_MAX_UPLOAD_BYTES=52428800
```

`ASTROTRANSIT_CORS_ORIGINS` must be the **actual Vercel production
origin** (exact scheme+host, comma-separated if several; wildcards are
rejected at startup). CORS is not security — it only governs browsers;
the public-demo guard below is the security control. Leave
`ASTROTRANSIT_SERVING_CHECKPOINT*` unset initially (see provisioning).

### Public portfolio security behavior (`ASTROTRANSIT_PUBLIC_DEMO_MODE=true`)

Enforced at three layers — ASGI middleware (before body buffering),
FastAPI routes, and the service layer (`run_fits_analysis`,
`run_multi_fits_analysis`, target retrieval/jobs, `get_model_service`) —
so frontend buttons, direct API calls, and direct service calls all fail
closed. Disabled operations return HTTP **403** with the consistent body
`{detail, error_type: "public_demo_mode", context: {public_demo_mode: true}}`
and never fake success.

| Public demo mode ON | Public demo mode OFF (local/private dev) |
|---|---|
| `GET /api/v1/health`, `/ready`, `/metrics` — available | available |
| `GET /api/v1/datasets/info`, `/candidates` — available (read-only) | available |
| `GET /` — available | available |
| `POST /api/v1/analysis/fits` (upload → BLS/CNN) — **403** | enabled (size-bounded) |
| `POST /api/v1/predict` — **403** | 503 (no verified artifact; never simulated) |
| `POST /api/v1/analysis/targets/{kepid}` — **403** | enabled if MAST toggle on |
| `POST /api/v1/analysis/targets/{kepid}/jobs` — **403**, no job created | enabled if MAST toggle on (bounded) |
| `GET /api/v1/targets/search`, `GET /api/v1/targets/{kepid}/availability` — **403** (would query MAST) | enabled if MAST toggle on |
| `GET /api/v1/analysis/{id}`, `.../candidates/{cid}`, `GET .../jobs/{job_id}` — **403** | available (in-memory store) |
| CNN model loading (`get_model_service`) — **blocked** | lazy load on first inference |

Code default is `false` for local development; **production must set it
to `true` explicitly**. Invalid values fail fast at startup like every
other boolean here. The FastAPI `/docs` schema remains reachable; no
authentication or rate limiting exists on the read-only endpoints (see
[Remaining gaps](#remaining-gaps)).

### Render checkpoint provisioning decision

Decision: **launch without the checkpoint; provision later on a paid
instance with a persistent disk.** Do not make the public deployment
depend on an unavailable checkpoint.

1. **Initial launch (no checkpoint):** after the first deploy, verify
   `GET /api/v1/health` → `ok` with
   `model_status.serving_model.checkpoint_present: false`, and
   `GET /api/v1/ready` → `degraded` ("not present locally"). The
   portfolio works read-only; CNN serving is unavailable and is reported
   as such — never substituted, never faked.
2. **Later provisioning (optional):** on a paid Render service, attach a
   persistent disk (single-instance only; confirm current plan/disk
   limits in the dashboard), upload the operator's verified Phase 5 file
   to the disk (e.g. via the service shell if your plan offers one —
   verify in the dashboard), e.g. `/var/data/phase5/best_model.keras`,
   then set `ASTROTRANSIT_SERVING_CHECKPOINT=/var/data/phase5/best_model.keras`
   and leave `ASTROTRANSIT_SERVING_CHECKPOINT_SHA256` unset so the pinned
   hash `088949d5…64fa` applies. Restart/redeploy and confirm
   `/api/v1/ready` → `ok` with `checkpoint_verified: true`.
3. **Never:** commit the checkpoint, copy it into the repo, serve the
   Phase 19A experimental checkpoint, or override the expected hash to
   make a wrong file pass. Hash mismatch or absence fails closed
   (`degraded` + `blocked_unverified_checkpoint`); removing the env var
   and redeploying restores the honest absent state. A boot-time download
   from private storage would need new code (fetch + SHA-256 verify) and
   an operator-configured URL — not implemented here; do not invent one.

### Health verification (after each deploy)

```bash
curl -s https://<render-service>.onrender.com/api/v1/health   # status ok, public_demo_mode true
curl -s https://<render-service>.onrender.com/api/v1/ready    # degraded until checkpoint provisioned
curl -s https://<render-service>.onrender.com/api/v1/metrics  # experimental_not_domain_validated, threshold null
curl -s -X POST https://<render-service>.onrender.com/api/v1/analysis/targets/10748393/jobs
# expect HTTP 403 with error_type "public_demo_mode"
```

Then open the Vercel URL and confirm the overview/status pages load
model status from Render (no localhost requests in devtools).

### Rollback

- **Frontend:** in Vercel, promote the previous production deployment
  (Deployments → Promote to Production) or redeploy after fixing
  `VITE_API_BASE_URL`. No code change needed.
- **Backend:** in Render, roll back to the previous deploy from the
  service dashboard. Keep `ASTROTRANSIT_PUBLIC_DEMO_MODE=true` during any
  rollback on the public service.
- **Bad checkpoint:** unset `ASTROTRANSIT_SERVING_CHECKPOINT` (or fix the
  file on the disk) and redeploy — the service returns to the honest
  degraded/absent state instead of failing to start.
- **Wrong CORS origin:** fix `ASTROTRANSIT_CORS_ORIGINS` to the actual
  Vercel production origin and redeploy the backend (browser calls fail
  closed until then; the API itself stays up).

## Quick start (Docker Compose, private staging fallback)

Prerequisites: Docker with Compose v2.

```bash
cp .env.example .env          # adjust ports/origins as needed
# Provision the Phase 5 checkpoint (next section) — images build without it.
docker compose up --build -d
docker compose ps             # both services should become healthy
open http://localhost:8080
```

Local development workflows are unchanged (Vite dev server on `:3000`
proxying to `uvicorn backend.app.main:app --port 8000`).

## Phase 5 checkpoint provisioning

The checkpoint is **never** committed to Git, baked into images, or
downloaded from a URL. The operator supplies it explicitly:

- File: `best_model.keras`
- Expected SHA-256:
  `088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa`
- Host directory: `${ASTROTRANSIT_CHECKPOINT_HOST_DIR:-./model-artifacts/phase5}`
  (mounted read-only at `/models/phase5` in the backend container, where
  `ASTROTRANSIT_SERVING_CHECKPOINT=/models/phase5/best_model.keras`).

Procedure (from a machine that already has the verified checkpoint):

```bash
mkdir -p model-artifacts/phase5
cp /path/to/phase5_kepid_grouped_v1/checkpoints/best_model.keras \
   model-artifacts/phase5/best_model.keras
# Verify BEFORE starting (must print the expected hash above):
sha256sum model-artifacts/phase5/best_model.keras
# Windows PowerShell equivalent:
#   Get-FileHash model-artifacts\phase5\best_model.keras -Algorithm SHA256
docker compose up -d --force-recreate backend
curl -s http://localhost:8080/api/v1/ready   # confirm serving verified
```

Native (non-Docker) runs may instead set
`ASTROTRANSIT_SERVING_CHECKPOINT=/absolute/path/to/best_model.keras`.
The expected SHA-256 is pinned in code
(`astrotransit.models.astronet_inference.PHASE5_BEST_CHECKPOINT_SHA256`);
`ASTROTRANSIT_SERVING_CHECKPOINT_SHA256` exists only as an explicit
operator override and is validated as 64-hex at startup.

### Behavior when absent or invalid

- **Images build and start without the checkpoint.** `/api/v1/health`
  still reports process health (`ok`); `model_status.serving_model`
  reports `checkpoint_present: false`, `load_state:
  blocked_unverified_checkpoint`.
- **`/api/v1/ready` → `degraded`** with a note that the serving checkpoint
  is not provisioned. Discovery (BLS) can still run; CNN inference fails
  closed per candidate.
- **Hash mismatch → fail closed.** Status reports
  `checkpoint_verified: false` with the actual SHA-256; the loader refuses
  the file. There is **no fallback** to any other checkpoint (in
  particular the Phase 19A training checkpoint is never served), and no
  artifact or hash is ever fabricated.
- Phase 19A remains a training-only experiment in all states; Phase 21
  model-status semantics are unchanged by deployment configuration.

## Environment variables

See `.env.example` for the authoritative list. Highlights:

| Variable | Consumed by | Default |
|---|---|---|
| `ASTROTRANSIT_HTTP_PORT` | Compose (frontend host port) | `8080` |
| `ASTROTRANSIT_BACKEND_PORT` | Compose (backend host port, localhost-only) | `8000` |
| `ASTROTRANSIT_CHECKPOINT_HOST_DIR` | Compose (bind mount source) | `./model-artifacts/phase5` |
| `ASTROTRANSIT_CORS_ORIGINS` | Backend settings | `http://localhost:8080` (Compose); Render: actual Vercel production origin |
| `ASTROTRANSIT_MAX_UPLOAD_BYTES` | Backend settings + upload middleware | `52428800` (50 MiB) |
| `ASTROTRANSIT_LOG_LEVEL` | Backend logging | `INFO` |
| `ASTROTRANSIT_PUBLIC_DEMO_MODE` | Backend settings + middleware/routes/services | `false` (code default); **Render public: `true` (mandatory)** |
| `PYTHON_VERSION` | Render build (native Python only) | unset — **set `3.11.x` on Render** |
| `ASTROTRANSIT_MAST_RETRIEVAL_ENABLED` | Backend settings | `true` (local); **`false` initially on Render** |
| `ASTROTRANSIT_SERVING_CHECKPOINT` | Status service + loader | repo `external/...` path (native) |
| `ASTROTRANSIT_SERVING_CHECKPOINT_SHA256` | Status service + loader | pinned hash |
| `VITE_API_BASE_URL` | Frontend **build** | `/api/v1` |

Invalid values (non-integer sizes, bad booleans, malformed SHA-256,
wildcard/invalid CORS origins, unknown log levels) **fail fast at startup**
with an error naming the variable. Wildcard CORS (`*`) is rejected in all
environments; origins must be explicit `http(s)://host[:port]` values.

## Security controls implemented

- **Public demo mode (Phase 23B):** with
  `ASTROTRANSIT_PUBLIC_DEMO_MODE=true`, all execution/outbound operations
  (FITS upload analysis, `/predict`, sync + async target analysis/job
  creation, MAST search/availability/retrieval, stored analysis/job
  retrieval, CNN loading) return structured HTTP 403
  (`error_type: "public_demo_mode"`) at the middleware, route, and
  service layers, while health/readiness/metrics and read-only metadata
  remain available. This is the control that makes the unauthenticated
  public deployment safe to expose; CORS alone is not security.
- Explicit-origin CORS allowlist (no wildcard; credentials disabled;
  methods limited to `GET/POST/OPTIONS`, header `Content-Type`).
- Upload size enforced **before body buffering** via `Content-Length`
  middleware (`backend/app/core/request_limits.py`), plus a bounded
  streaming read in the endpoint and the service-level check. Oversized
  uploads get a structured `413` (`upload_too_large`).
- Bounded async job concurrency: at most
  `ASTROTRANSIT_MAX_ACTIVE_TARGET_JOBS` (default 2) active target jobs;
  excess starts receive `429 job_capacity_exceeded`. Stored jobs/analyses
  are capped with oldest-first eviction. MAST download concurrency stays
  semaphore-bounded (`ASTROTRANSIT_MAST_MAX_CONCURRENT_JOBS`, default 1)
  with per-target product and timeout limits.
- Backend port bound to `127.0.0.1` on the host; browsers reach the API
  only through the frontend service's `/api/` proxy.
- nginx: `client_max_body_size` aligned with the upload limit, gzip,
  `X-Content-Type-Options`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, and a restrictive CSP.
- 500 responses no longer leak exception text or filesystem paths
  (details stay in server logs); job errors already strip local paths.
- Container images run as non-root (backend) and contain no secrets,
  datasets, or model weights.

## Persistence and job lifecycle limitations

- **All job and analysis state is in-memory and process-local.** Docker
  container recreation or backend restart loses queued/running jobs and
  every stored analysis (polling then returns 404). Jobs cannot be
  reattached across restarts or workers.
- **Exactly one backend worker/process** is supported. Multi-worker or
  multi-instance deployment would split job tracking and load duplicate
  model copies; do not scale out until state is externalized (database /
  queue) in a future phase.
- The MAST FITS cache **does** persist (`mast-cache` volume at
  `/app/data/cache/mast_downloads`), so previously downloaded FITS files
  survive container recreation. Provenance manifests are baked into the
  image from the tracked `data/manifests/`.

## Remaining gaps (before any public exposure beyond the read-only demo)

1. **Authentication/authorization** — none today. Public demo mode
   compensates by disabling every execution path; enabling uploads/jobs/
   MAST on a public host requires auth first. Never run the public
   service with `ASTROTRANSIT_PUBLIC_DEMO_MODE=false`.
2. **Rate limiting / abuse controls** — none today (job caps bound work
   in dev mode, but request rate is unlimited; read-only endpoints rely
   on platform-level abuse controls).
3. **TLS** — terminate HTTPS at a reverse proxy / load balancer in front
   of the frontend service; do not serve plain HTTP publicly.
4. **Persistence** — externalize jobs/analyses if restart-resilience or
   horizontal scale is needed.
5. **Operational controls** — log aggregation/retention, alerting,
   backup/restore of the checkpoint + cache volume, dependency patching
   cadence, and secrets management for the eventual auth layer.

## Troubleshooting

- `ready: degraded` + "not present locally": checkpoint not provisioned —
  see [provisioning](#phase-5-checkpoint-provisioning).
- "SHA-256 does not match": wrong/corrupt file — re-verify with
  `sha256sum`; the backend fails closed by design.
- `429 job_capacity_exceeded`: wait for a running job to finish, or raise
  `ASTROTRANSIT_MAX_ACTIVE_TARGET_JOBS`.
- `413 upload_too_large`: raise `ASTROTRANSIT_MAX_UPLOAD_BYTES` **and**
  the nginx `client_max_body_size` together.
- `403 public_demo_mode` on upload/job/target calls on the public site:
  expected — the portfolio deployment is read-only. Locally, unset
  `ASTROTRANSIT_PUBLIC_DEMO_MODE` (dev default) to use those features.
- Frontend loads but every API call fails / 404s on Vercel: check that
  `VITE_API_BASE_URL=https://<render-service>.onrender.com/api/v1` was set
  *before* the Vercel build and redeploy after changing it; check the
  browser console for CORS errors against the production origin.
- `ready: degraded` on Render after first deploy: expected until the
  Phase 5 checkpoint is provisioned on a persistent disk (see above).
- Backend unhealthy but frontend up: `docker compose logs backend`;
  first `/health` after start may take seconds while hashing the
  checkpoint (cached afterwards). Total RAM must fit TensorFlow + model
  (several GB).
