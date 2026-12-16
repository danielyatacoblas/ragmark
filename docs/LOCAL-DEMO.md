# Local demo

One command starts the whole demo on your machine, at $0: Postgres + pgvector, the corpus
indexed into it, the ragmark API answering with a local LLM through Ollama, and the
in-browser search page. No API key, no paid service, nothing leaves the machine.

## Requirements

- Docker Desktop (or Docker Engine with Compose v2).
- [Ollama](https://ollama.com) on the host with the model pulled once:

  ```powershell
  ollama pull deepseek-r1:8b
  ```

  No Ollama on the host? Use the containerized one, see [Ollama in a container](#ollama-in-a-container).

## Start

From the repository root:

```powershell
docker compose -f infra/docker-compose.yml up --build -d
```

or, with GNU make, `make demo`.

What starts:

| Service | What it does | Address |
|---|---|---|
| `db` | Postgres 17 + pgvector, data in the `pgdata` volume | internal only |
| `seed` | Indexes `corpora/ragmark-demo-es/docs` into Postgres (14 documents, 58 chunks), then exits | - |
| `api` | ragmark API over Postgres; answers with `ollama:deepseek-r1:8b` on the host | http://127.0.0.1:8800/docs |
| `web` | Static page: hybrid search in the browser over `demo/export/` | http://127.0.0.1:8880/web/ |

Ports are configurable with `RAGMARK_API_PORT` and `RAGMARK_WEB_PORT`. Check that it is up:

```powershell
curl http://127.0.0.1:8800/health
```

Expected: `{"status":"ok","version":"0.1.1","store":"pgvector","embedder":"fake:256","docs":14,"chunks":58}`.

## Show it live (about 5 minutes)

1. **Browser search, instant.** Open http://127.0.0.1:8880/web/ and type
   `índice HNSW de pgvector`. Each row shows the BM25 rank and score, the vector rank and score,
   and the fused RRF score; `pgvector.md § Índices` comes first. Everything runs in the page.
2. **Recorded answers.** On the same page, pick a question under *Recorded answers*: each
   answer shows its `source` (`ollama:deepseek-r1:8b` or `synthetic`) and whether its citations
   are supported.
3. **API, retrieval only, instant.** Open http://127.0.0.1:8800/docs, expand `POST /query`,
   *Try it out*, and send:

   ```json
   {"question": "¿Qué índice de pgvector da mejor recall?", "method": "hybrid", "k": 3}
   ```

   The hits now come from Postgres; `scores` show `bm25` (here Postgres `ts_rank_cd`, which is
   not BM25), `vector` and `rrf`.
4. **API with a local LLM.** Same endpoint with `"generate": true`:

   ```json
   {"question": "¿Qué valor se usa normalmente para la constante k de RRF?", "method": "hybrid", "k": 3, "generate": true}
   ```

   The answer cites `[1]` and says `"source": "ollama:deepseek-r1:8b"`. On a CPU-only machine
   this takes minutes (measured: 174 s for this question, answer `La constante k suele valer 60 [3].` with the citation supported); start it before you need it, or show a
   recorded answer from step 2.
5. **Benchmark (optional, on the host):** `uv run ragmark bench configs/bench/demo-es.yaml`
   prints recall@5 and MRR@10 with confidence intervals, and the configs that stay `pending`.

## Stop

```powershell
docker compose -f infra/docker-compose.yml down
```

(`make demo-down`). Add `-v` (`make demo-reset`) to also delete the database volume. Ollama on
the host keeps running; stop it from its tray icon if you want.

## Ollama in a container

If Ollama is not installed on the host:

```powershell
$env:OLLAMA_HOST = "http://ollama:11434"
docker compose -f infra/docker-compose.yml --profile ollama up --build -d
docker compose -f infra/docker-compose.yml exec ollama ollama pull deepseek-r1:8b
```

The model download is about 5 GB and lives in the `ollama` volume.

## Notes

- The database is reachable only inside the compose network. Its default password
  (`ragmark-local-demo`) is for this local demo only; set `POSTGRES_PASSWORD` to change it.
- The API image uses the offline `fake` embedder so it stays small (no torch). Semantic
  embeddings run on the host: `uv sync --extra local`, see the README.
- `RAGMARK_ALLOW_SPEND` is `0`: no paid provider can run in this demo.
- Tested on Windows 11 with Docker Desktop (engine 29.9.3) and Ollama 0.40.20 on 2026-12-04.
