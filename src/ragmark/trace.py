"""Trace format shared with the portfolio demo platform (see CONTRATO-DEMO).

Every trace and step carries an honest ``source``:

- ``"ollama:<model>"``: real output of a local Ollama model.
- ``"synthetic"``: hand-made or deterministic fixture (tests, UI, no LLM involved).
- ``"live:<provider>:<model>"``: real output of a paid API (only with spend approval).
- ``"local:<what>"``: real output of local, non-LLM code (BM25, hashing embedder, RRF).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

StepType = Literal["llm", "tool_call", "tool_result", "retrieval", "message", "judge"]


@dataclass(slots=True)
class Step:
    type: StepType
    provider: str | None = None
    model: str | None = None
    started_ms: float = 0.0
    duration_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd_estimated: float = 0.0
    price_source: str | None = None
    content: str = ""
    data: dict[str, Any] = field(default_factory=lambda: {})


@dataclass(slots=True)
class Trace:
    id: str
    title: str
    source: str
    input: str
    steps: list[Step] = field(default_factory=lambda: [])
    output: str = ""
    metrics: dict[str, Any] = field(default_factory=lambda: {})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
