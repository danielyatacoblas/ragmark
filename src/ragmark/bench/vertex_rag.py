"""Vertex AI RAG Engine as a :class:`~ragmark.retrieve.base.Retriever` (bench config V1).

Talks to the REST API with httpx. Every call is paid (Spanner for RagManagedDb,
embeddings) and runs only with ``RAGMARK_ALLOW_SPEND=1`` (``require_spend``).

All endpoints and payload shapes below are **sin verificar 2026-12-03**: written from
the public v1 REST reference, not yet exercised against a real project. Delete the
corpus when done (:meth:`VertexRagEngineRetriever.delete_corpus`): an idle
RagManagedDb corpus keeps billing Spanner.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from typing import Any, cast

import httpx

from ragmark.llm.base import require_spend
from ragmark.models import Chunk, SearchHit, stable_id
from ragmark.retrieve.base import RetrievalResult

PROVIDER = "vertex-rag-engine"


def gcloud_access_token() -> str:
    """Access token from the local gcloud CLI (``gcloud auth print-access-token``)."""
    out = subprocess.run(
        ["gcloud", "auth", "print-access-token"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


class VertexRagEngineRetriever:
    """Retriever backed by a Vertex AI RAG Engine corpus.

    ``rag_corpus`` is the full resource name
    ``projects/<p>/locations/<l>/ragCorpora/<id>``; leave it ``None`` and call
    :meth:`create_corpus` to make one.
    """

    name = "vertex"

    def __init__(
        self,
        project: str,
        location: str = "us-central1",
        rag_corpus: str | None = None,
        token_provider: Callable[[], str] = gcloud_access_token,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.project = project
        self.location = location
        self.rag_corpus = rag_corpus
        self.token_provider = token_provider
        self.client = client or httpx.Client(timeout=timeout)

    @property
    def base_url(self) -> str:
        # sin verificar 2026-12-03: regional endpoint of the v1 API.
        return f"https://{self.location}-aiplatform.googleapis.com/v1"

    @property
    def parent(self) -> str:
        return f"projects/{self.project}/locations/{self.location}"

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        require_spend(PROVIDER)
        resp = self.client.request(
            method,
            f"{self.base_url}/{path}",
            json=body,
            headers={"Authorization": f"Bearer {self.token_provider()}"},
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def _corpus(self) -> str:
        if not self.rag_corpus:
            raise RuntimeError("no rag_corpus: pass one or call create_corpus() first")
        return self.rag_corpus

    def create_corpus(
        self,
        display_name: str,
        embedding_model: str = "publishers/google/models/gemini-embedding-001",
    ) -> dict[str, Any]:
        """``POST {parent}/ragCorpora`` (sin verificar 2026-12-03). Returns the operation.

        The new corpus name is in the finished operation's ``response.name``; see
        :meth:`wait_operation`.
        """
        body = {
            "display_name": display_name,
            "vector_db_config": {
                "rag_embedding_model_config": {
                    "vertex_prediction_endpoint": {"endpoint": f"{self.parent}/{embedding_model}"}
                }
            },
        }
        op = cast(dict[str, Any], self._request("POST", f"{self.parent}/ragCorpora", body))
        return op

    def wait_operation(
        self, operation: dict[str, Any], poll_s: float = 5.0, timeout_s: float = 1800.0
    ) -> dict[str, Any]:
        """Poll ``GET {operation.name}`` until ``done`` (sin verificar 2026-12-03).

        If the operation created a corpus, ``rag_corpus`` is set from its response.
        """
        deadline = time.monotonic() + timeout_s
        op = operation
        while not op.get("done"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"operation {op.get('name')} not done after {timeout_s}s")
            time.sleep(poll_s)
            op = cast(dict[str, Any], self._request("GET", str(operation["name"])))
        if "error" in op:
            raise RuntimeError(f"Vertex operation failed: {op['error']}")
        response = cast(dict[str, Any], op.get("response", {}))
        name = response.get("name")
        if isinstance(name, str) and "/ragCorpora/" in name and "/ragFiles" not in name:
            self.rag_corpus = name
        return op

    def import_files(
        self, gcs_uris: list[str], chunk_size: int | None = None, chunk_overlap: int | None = None
    ) -> dict[str, Any]:
        """``POST {corpus}/ragFiles:import`` from Cloud Storage (sin verificar 2026-12-03).

        Without ``chunk_size`` the engine's default chunking is used (V1 = defaults).
        """
        config: dict[str, Any] = {"gcs_source": {"uris": gcs_uris}}
        if chunk_size is not None:
            fixed: dict[str, int] = {"chunk_size": chunk_size}
            if chunk_overlap is not None:
                fixed["chunk_overlap"] = chunk_overlap
            config["rag_file_transformation_config"] = {
                "rag_file_chunking_config": {"fixed_length_chunking": fixed}
            }
        body = {"import_rag_files_config": config}
        return cast(
            dict[str, Any], self._request("POST", f"{self._corpus()}/ragFiles:import", body)
        )

    def delete_corpus(self) -> dict[str, Any]:
        """Teardown: ``DELETE {corpus}?force=true`` (sin verificar 2026-12-03)."""
        op = cast(dict[str, Any], self._request("DELETE", f"{self._corpus()}?force=true"))
        self.rag_corpus = None
        return op

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        """``POST {parent}:retrieveContexts`` (sin verificar 2026-12-03).

        Hits carry ``source`` = the file's ``sourceUri``. The response's ``score`` is
        used when present; otherwise ``1 - distance`` (cosine distance assumed).
        """
        body = {
            "vertex_rag_store": {"rag_resources": [{"rag_corpus": self._corpus()}]},
            "query": {"text": query, "rag_retrieval_config": {"top_k": k}},
        }
        start = time.perf_counter()
        data = cast(dict[str, Any], self._request("POST", f"{self.parent}:retrieveContexts", body))
        latency = (time.perf_counter() - start) * 1000
        outer = cast(dict[str, Any], data.get("contexts", {}))
        contexts = cast(list[dict[str, Any]], outer.get("contexts", []))
        hits: list[SearchHit] = []
        for i, ctx in enumerate(contexts[:k]):
            uri = str(ctx.get("sourceUri", ctx.get("sourceDisplayName", "")))
            text = str(ctx.get("text", ""))
            if "score" in ctx:
                score = float(ctx["score"])
            elif "distance" in ctx:
                score = 1.0 - float(ctx["distance"])
            else:
                score = 0.0
            chunk = Chunk(id=stable_id("vertex", uri, text), doc_id=uri, index=i, text=text)
            hits.append(
                SearchHit(
                    chunk=chunk, score=score, source=uri, method="vertex", scores={"vertex": score}
                )
            )
        return RetrievalResult(
            query=query,
            hits=hits,
            method="vertex",
            latency_ms={"retrieve": latency},
            source="live:vertex:rag-engine",
            data={
                "rag_corpus": self.rag_corpus,
                "cost_note": "not per query: Spanner hours + embedding tokens (plan §9)",
            },
        )
