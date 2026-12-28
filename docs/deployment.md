# Deployment

The backend and the terminal ([algotr-frontend](https://github.com/med-builds/algotr-frontend)) are built and shipped separately. The terminal only needs the API's address.

## How the terminal reaches the API

| Setup | What to do |
| --- | --- |
| One address for both (default) | The terminal's nginx image serves `/ui/` and proxies every other path, and the `/stream` WebSocket, to the API (`API_UPSTREAM`). The browser sees one origin, so there is nothing to configure and no CORS. Docker Compose and the Helm chart use this. |
| Another origin | List the terminal's origin in `CORS_ORIGINS` (a JSON list). No origin is allowed unless it is listed. The terminal itself calls its own origin, so this needs a reverse proxy in front of both rather than a terminal setting. |

## Docker Compose

```bash
cp .env.example .env     # ALPACA_API_KEY and ALPACA_API_SECRET (paper keys)
docker compose up -d --build
```

Starts Postgres, Redis, a one-off `migrate` job, the API (8000), the trading node, a Celery worker and beat, and the terminal (8080, built from the frontend repository's `main`). The terminal is at http://localhost:8080/ui/ (`/` redirects there). The node stays in `NODE_MODE=validate` until `.env` says otherwise. State lives in the `data`, `catalog`, `events`, `results` and `pgdata` volumes. `deploy/oracle/` adds authenticated access through an SSH tunnel or an optional HTTPS overlay; direct public HTTP is not supported.

## Helm

`deploy/helm/algotr` runs the API, the live node, Celery, the research jobs and the terminal. The terminal is `frontend.image` (build it from the frontend repository and push it); `ingress.enabled` publishes it on `ingress.host`, and it proxies to the API's Service.

## Models

The API image carries FinRL's environment. On start the API checks `data/models/finbert` and `data/models/kronos` and fetches what is missing in the background, each file checked against a pinned SHA-256, without delaying startup. `data/` is a volume, so it happens once. FinBERT's weights are CC BY-NC-SA 4.0 (non-commercial). `AUTO_FETCH_MODELS=false` (Helm: `config.autoFetchModels`) stops it; `uv run poe setup` fetches them by hand. For Kronos, research inference copies only the pinned model, tokenizer and source files into a private temporary snapshot; it verifies every staged SHA-256 and the revision manifest before importing code or loading weights. Unlisted files are never copied. The host refuses a zero-shot evaluation starting before 2025-09-10; this is a conservative release cutoff, not proof of independent or profitable performance. Use verified post-release historical data for benchmarking.

### Opt-in authenticated browser integration

With a disposable PostgreSQL database, built sibling frontend, Caddy, Node
and the frontend's pinned Playwright Chromium installed, set
`ALGOTR_FRONTEND_DIR` to the checkout and run
`uv run --locked pytest -q -s tests/test_authenticated_browser.py`.
The test uses the existing isolated database fixtures, a locally started
gateway, and an explicitly fake paper broker. Only the ten supervised read
contracts and built UI assets are served; other dependencies are deliberately
unavailable. It never submits orders or verifies real paper fills.
