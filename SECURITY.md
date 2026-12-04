# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | Yes |
| < 0.1 | No |

## Reporting a vulnerability

Do not open a public issue.

Use GitHub private reporting: the **Security** tab → **Report a vulnerability**
(GitHub private vulnerability reporting). It goes to the maintainer,
[@danielyatacoblas](https://github.com/danielyatacoblas).

Include the version, steps to reproduce, the impact and, if you can, a proposed fix.
Do not include real keys or personal data in the report.

## Scope

In scope:

- Code in `src/ragmark/` (library, CLI and HTTP API).
- `infra/Dockerfile` and `infra/docker-compose.yml`.
- `demo/export/` and `scripts/`.

Out of scope:

- Vulnerabilities in third-party dependencies without an attack vector specific to ragmark.
  Report them to the upstream project as well.
- An API exposed to the internet against this guide (see "No authentication").
- Content from external providers (Claude, Gemini, DeepSeek on Vertex, Voyage).

## Secrets

- Secrets come in only through environment variables.
- `.env.example` lists only **names**: `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`,
  `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `RAGMARK_PG_DSN`, `POSTGRES_PASSWORD`, among others.
- Never commit `.env`. The Vertex adapters use Application Default Credentials
  (`google-auth`); no credential lives in the repo.
- CI uses no secrets. The CI Postgres container is disposable.

## Spend guard

Paid adapters call `require_spend` (`src/ragmark/llm/base.py`) before any HTTP call.
Without `RAGMARK_ALLOW_SPEND=1` they raise `SpendNotAllowedError` and the API returns
`403`.

Guarded adapters: Claude (`anthropic:<model>`), Gemini on Vertex
(`gemini-vertex:<model>`), DeepSeek on Vertex (`deepseek-vertex:<model>`), Voyage rerank
(`voyage[:<model>]`) and Vertex AI RAG Engine (`bench/vertex_rag.py`).

## HTTP API

### No authentication

The API (`ragmark serve`, `src/ragmark/api/app.py`) **has no authentication**.
Do not expose it to the internet or to untrusted networks.

- `ragmark serve` listens on `127.0.0.1` by default.
- `infra/docker-compose.yml` publishes the port only on `127.0.0.1:8000`.
- If you publish it behind a proxy, add authentication and rate limits at the proxy.

### `/ingest`

- Disabled if `RAGMARK_INGEST_ROOT` is not set (`403`).
- Reads only paths inside `RAGMARK_INGEST_ROOT`.
- `resolve_inside` resolves the path and rejects any escape with `403`:
  `..`, absolute paths or links that leave the root.

### `/eval/run`

- Runs only YAML configs inside `configs/bench` (`RAGMARK_BENCH_ROOT`).
- Uses the same `resolve_inside` check against path traversal.
- A config that spends is still subject to `RAGMARK_ALLOW_SPEND`.

## What data leaves the machine

| Provider | What leaves | Destination |
|---|---|---|
| `fake` embedder, local sentence-transformers, local reranker | Nothing | |
| `mock` | Nothing | |
| Ollama (`ollama:<model>`) | Nothing if `OLLAMA_HOST` is local (default `http://localhost:11434`) | The `OLLAMA_HOST` host |
| Claude (`anthropic:<model>`) | Chunk text, questions, prompts | `api.anthropic.com` |
| Gemini / DeepSeek on Vertex | Chunk text, questions, prompts | `*-aiplatform.googleapis.com` |
| Voyage rerank | Question and text of the candidate chunks | `api.voyageai.com` |
| Vertex AI RAG Engine | Documents of the imported corpus and questions | Google Cloud |
| Postgres (`RAGMARK_PG_DSN`) | Documents, chunks and vectors | The DSN server |

Contextual retrieval (`--contextual-llm`) sends the **whole document** to the configured
LLM as a cacheable prefix. With a paid provider, the entire document leaves the machine.

The downloaders (`scripts/download_datasets.py --yes`) and local models use the network
only to download. They do not send user data.

## Prompt injection

Retrieved text is **data**, not instructions. An ingested document may contain text
that tries to give orders to the LLM.

- The system prompt (`src/ragmark/generate/answer.py`) asks to answer only from the
  numbered passages, cite every sentence with `[n]` and ignore instructions written
  inside the passages.
- `verify_citations` checks, without an LLM, that each citation has lexical support in its chunk.
- ragmark does not run tools or actions based on the LLM response.
- This mitigates the risk but does not remove it. There is no complete defense against prompt injection.
- Do not ingest untrusted documents into an index that others query without reviewing
  the answers.
