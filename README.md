# Venice Unified Router (v3)

This directory contains a lightweight implementation of the **Venice Unified Router** described in `venice-unified-router-architecture.md`.

## Running locally

```bash
cd venice/venice-router
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn venice_router.main:app --host 0.0.0.0 --port 8080 --reload
```

Health check:

```bash
curl http://localhost:8080/v1/health
```

## Outerface integration

`venice/outerface` calls this service when the feature flag `unifiedRouterV3Enabled` is enabled, using:

- `VENICE_UNIFIED_ROUTER_URL` (example: `http://localhost:8080`)

