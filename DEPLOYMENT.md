# ASTROTRANSIT Deployment Guide (Phase 22)

Private-staging deployment of the existing React/Vite frontend and FastAPI
backend from a clean Git clone. This is deployment engineering only: no
scientific algorithms, model semantics, or inference behavior change.

> **PUBLIC DEPLOYMENT IS BLOCKED.** The application has **no authentication
> and no rate limiting**. Do not expose it to the public internet. The
> controls in this phase (explicit CORS allowlist, upload-size limits,
> bounded jobs, localhost-only backend port, security headers) make it
> suitable for a **private staging** environment (trusted network / VPN /
> SSH tunnel). Public launch requires, at minimum: authentication +
> authorization, rate limiting, TLS termination, and the operational
> controls listed under [Remaining gaps](#remaining-gaps).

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

## Quick start (Docker Compose)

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
| `ASTROTRANSIT_CORS_ORIGINS` | Backend settings | `http://localhost:8080` (Compose) |
| `ASTROTRANSIT_MAX_UPLOAD_BYTES` | Backend settings + upload middleware | `52428800` (50 MiB) |
| `ASTROTRANSIT_LOG_LEVEL` | Backend logging | `INFO` |
| `ASTROTRANSIT_MAST_RETRIEVAL_ENABLED` | Backend settings | `true` |
| `ASTROTRANSIT_SERVING_CHECKPOINT` | Status service + loader | repo `external/...` path (native) |
| `ASTROTRANSIT_SERVING_CHECKPOINT_SHA256` | Status service + loader | pinned hash |
| `VITE_API_BASE_URL` | Frontend **build** | `/api/v1` |

Invalid values (non-integer sizes, bad booleans, malformed SHA-256,
wildcard/invalid CORS origins, unknown log levels) **fail fast at startup**
with an error naming the variable. Wildcard CORS (`*`) is rejected in all
environments; origins must be explicit `http(s)://host[:port]` values.

## Security controls implemented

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

## Remaining gaps (before any public exposure)

1. **Authentication/authorization** — none today; the API trusts whoever
   can reach it. Required before public staging beyond a trusted network.
2. **Rate limiting / abuse controls** — none today (job caps bound work,
   but request rate is unlimited).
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
- Backend unhealthy but frontend up: `docker compose logs backend`;
  first `/health` after start may take seconds while hashing the
  checkpoint (cached afterwards). Total RAM must fit TensorFlow + model
  (several GB).
