from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from ragmark.eval.datasets import (
    article_id,
    load_miracl,
    load_queries_json,
    load_squad_format,
    regroup_by_article,
    sample_items,
)
from ragmark.models import stable_id

FIX = Path(__file__).parent / "fixtures"
MIRACL = FIX / "miracl"


def test_load_queries_json() -> None:
    items = load_queries_json(FIX / "queries_tiny.json")
    assert [it.id for it in items] == ["h1", "h2", "h3"]
    assert items[0].relevant_doc_ids == ["horario.md"]
    assert items[0].answers == ["A las 8:00"]
    assert items[0].lang == "es"


def test_load_queries_json_validates(tmp_path: Path) -> None:
    bad = tmp_path / "q.json"
    bad.write_text(json.dumps([{"id": "x", "question": "q"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="relevant_doc_ids"):
        load_queries_json(bad)
    bad.write_text(json.dumps({"id": "x"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_queries_json(bad)


def test_load_squad_format() -> None:
    docs, items = load_squad_format(FIX / "squad_tiny.json", "es", dataset="sqac")
    assert [d.title for d in docs] == ["Lima", "Cusco"]
    lima = docs[0]
    assert lima.id == stable_id("sqac", "Lima")
    assert lima.text.startswith("# Lima\n\n")
    # Repeated title merged, duplicate paragraph dropped, blank line between paragraphs.
    assert lima.text.count("El río Rímac cruza la ciudad.") == 1
    assert lima.text.endswith("El río Rímac cruza la ciudad.\n\nSu clima es árido y templado.")
    # q2 is impossible and skipped.
    assert [it.id for it in items] == ["q1", "q3", "q4"]
    assert items[0].answers == ["Lima"]  # duplicates removed
    assert items[1].answers == ["Rímac", "el río Rímac"]
    assert items[1].relevant_doc_ids == [lima.id]
    assert items[2].relevant_doc_ids == [stable_id("sqac", "Cusco")]
    assert all(it.lang == "es" for it in items)


def test_article_id() -> None:
    assert article_id("500#2") == "500"
    assert article_id("a#b#3") == "a#b"
    assert article_id("weird-id") is None
    assert article_id("500#x") is None
    assert article_id("#3") is None


def test_load_miracl_full() -> None:
    _, items, stats = load_miracl(
        MIRACL / "topics.tsv", MIRACL / "qrels.tsv", MIRACL / "corpus.jsonl", "es"
    )
    assert stats.topics == 4
    assert stats.qrels_positive == 5  # 600#0 has relevance 0
    assert stats.passages == 6
    assert stats.queries_without_positive == 1  # 103
    assert stats.queries_without_corpus_passage == 1  # 104: 999#0 not in corpus
    assert stats.missing_relevant == ["999#0"]
    assert [it.id for it in items] == ["101", "102"]
    assert items[0].relevant_doc_ids == ["500#0", "500#2"]
    assert items[0].answers == []


def test_load_miracl_judged_articles_gz_and_regroup(tmp_path: Path) -> None:
    shard = tmp_path / "docs-0.jsonl.gz"
    with gzip.open(shard, "wt", encoding="utf-8") as fh:
        fh.write((MIRACL / "corpus.jsonl").read_text(encoding="utf-8"))
    docs, items, _ = load_miracl(
        MIRACL / "topics.tsv", MIRACL / "qrels.tsv", [shard], "es", only_judged_articles=True
    )
    # Articles 500, 700, 999 and the raw id weird-id are judged; 600 and 800 are dropped.
    assert sorted(d.id for d in docs) == ["500#0", "500#2", "700#1", "weird-id"]

    articles, mapped, stats = regroup_by_article(docs, items)
    assert stats.passages == 4
    assert stats.articles == 3
    assert stats.unmatched_ids == ["weird-id"]
    by_id = {d.id: d for d in articles}
    amazonas = by_id["500"]
    # Passages ordered by <n>, not by file order.
    assert amazonas.text == (
        "# Río Amazonas\n\nEl Amazonas nace en los Andes del Perú.\n\n"
        "Su caudal es el mayor del mundo."
    )
    assert amazonas.source == "miracl-es:500"
    assert amazonas.metadata["passages"] == 2
    assert [it.relevant_doc_ids for it in mapped] == [["500"], ["700", "weird-id"]]


def test_sample_items_is_deterministic() -> None:
    _, items = load_squad_format(FIX / "squad_tiny.json", "es")
    assert sample_items(items, 10) == items
    one = sample_items(items, 2, seed=7)
    assert len(one) == 2
    assert one == sample_items(items, 2, seed=7)
    assert [it.id for it in one] == [it.id for it in items if it in one]  # original order
