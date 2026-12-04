from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ragmark.demo.export import export_demo
from ragmark.llm.mock import MockLLM

ROOT = Path(__file__).resolve().parent.parent
STAMP = "2026-12-03T00:00:00Z"


def fake_bench(config: Path) -> dict[str, Any]:
    return {"name": "stub", "config": config.name, "configs": []}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def export(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("demo") / "export"
    export_demo(out=out, generated_at=STAMP, bench_fn=fake_bench)
    return out


def test_layout_and_manifest(export: Path) -> None:
    names = sorted(p.name for p in export.iterdir())
    assert names == [
        "bench.json",
        "corpus",
        "index",
        "manifest.json",
        "queries.json",
        "search.js",
        "traces",
    ]
    manifest = load(export / "manifest.json")
    assert manifest["project"] == "ragmark" and manifest["generated_at"] == STAMP
    assert manifest["corpus"]["license"] == "CC BY 4.0"
    assert (export / manifest["corpus"]["license_file"]).is_file()
    assert manifest["embedder"] == {
        "spec": "fake:256",
        "dim": 256,
        "semantic": False,
        "browser_reproducible": True,
    }
    traces = [i for i in manifest["items"] if i["kind"] == "trace"]
    assert len(traces) == 30
    for item in manifest["items"]:
        assert (export / item["path"]).is_file()
        assert item["source"]  # every item states where it came from


def test_indexes_are_consistent(export: Path) -> None:
    chunks = load(export / "index" / "chunks.json")
    bm25 = load(export / "index" / "bm25.json")
    vectors = load(export / "index" / "vectors.json")
    ids = [c["id"] for c in chunks]
    assert bm25["ids"] == ids and vectors["ids"] == ids
    assert vectors["dim"] == 256 and all(len(v) == 256 for v in vectors["vectors"])
    assert "FNV-1a" in vectors["algorithm"]
    assert {c["file"] for c in chunks} == {
        p.name for p in (ROOT / "corpora/ragmark-demo-es/docs").iterdir()
    }


def test_queries_and_traces_are_honest(export: Path) -> None:
    data = load(export / "queries.json")
    rows = data["queries"]
    assert len(rows) == 30 and data["k"] == 5
    assert sum(r["hit_at_k"] for r in rows) >= 25  # hashing embedder + BM25 on 30 questions
    row = rows[0]
    scores = row["chunks"][0]["scores"]
    assert "rrf" in scores and ("bm25" in scores or "vector" in scores)
    assert row["answer"]["source"] == "synthetic"
    trace = load(export / row["trace"])
    assert trace["source"] == "synthetic"
    assert [s["type"] for s in trace["steps"]] == ["retrieval", "retrieval", "retrieval", "message"]
    answer_step = trace["steps"][-1]
    assert answer_step["cost_usd_estimated"] == 0
    assert answer_step["data"]["equivalent_cost_usd_if_claude_haiku_5_5"] > 0
    assert answer_step["data"]["equivalent_price_source"].startswith("https://")
    assert set(trace) == {"id", "title", "source", "input", "steps", "output", "metrics"}


def test_export_is_deterministic(export: Path, tmp_path: Path) -> None:
    again = tmp_path / "export"
    export_demo(out=again, generated_at=STAMP, bench_fn=fake_bench)
    for rel in ("index/bm25.json", "index/vectors.json", "index/chunks.json", "manifest.json"):
        assert (export / rel).read_bytes() == (again / rel).read_bytes(), rel
    q1, q2 = load(export / "queries.json"), load(again / "queries.json")
    assert [r["chunks"] for r in q1["queries"]] == [r["chunks"] for r in q2["queries"]]


def test_reexport_cleans_only_its_files(tmp_path: Path) -> None:
    out = tmp_path / "export"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    (out / "traces").mkdir()
    (out / "traces" / "stale.json").write_text("{}", encoding="utf-8")
    export_demo(out=out, generated_at=STAMP, bench_fn=fake_bench)
    assert (out / "keep.txt").exists() and not (out / "traces" / "stale.json").exists()


def test_llm_answers_carry_llm_source(tmp_path: Path) -> None:
    out = tmp_path / "export"
    llm = MockLLM(["Respuesta de prueba [1]."])
    manifest = export_demo(out=out, generated_at=STAMP, bench_fn=fake_bench, llm=llm)
    trace = load(out / "traces" / "q01.json")
    assert trace["steps"][-1]["type"] == "llm"
    assert trace["source"] == "synthetic"  # MockLLM output is never labeled as a real model
    assert manifest["answers"]["source"] == "synthetic"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_search_reproduces_python(export: Path) -> None:
    script = ROOT / "scripts" / "check_search_js.mjs"
    proc = subprocess.run(
        ["node", str(script), str(export)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "30/30 queries match" in proc.stdout
