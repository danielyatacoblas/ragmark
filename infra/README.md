# Infrastructure

| File | What it is | Applied? |
|---|---|---|
| `Dockerfile` | API image: Python 3.12 slim, uv, non-root user, healthcheck | Not built in CI yet |
| `docker-compose.yml` | Local stack: API + Postgres/pgvector, optional Ollama profile | For local use |
| `cloudrun/service.yaml` | Read-only public demo on Cloud Run, scale to zero, max 1 instance | **Not applied** |

```mermaid
flowchart LR
  subgraph Local ["Local (docker compose), $0"]
    API[ragmark API :8000] --> PG[(Postgres + pgvector)]
    API -. profile ollama .-> OL[Ollama :11434]
  end
  subgraph Demo ["Public demo, $0"]
    V[Static platform] --> EX[demo/export: JSON index + search.js]
  end
  subgraph Optional ["Optional, not applied"]
    CR[Cloud Run, min 0 / max 1] --> IMG[image with baked read-only index]
  end
```

The public demo needs no server: the portfolio platform serves `demo/export/` as static
files and `search.js` runs BM25 + vectors + RRF in the browser. Cloud Run is only a template
for an API demo; deploying it needs approval, a GCP project and a budget alert.
