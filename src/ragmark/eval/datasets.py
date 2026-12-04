"""Dataset loaders: demo queries JSON, SQuAD 2.0 / SQAC and MIRACL.

Nothing here downloads data; see ``scripts/download_datasets.py``.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from ragmark.models import Document, stable_id


@dataclass(frozen=True, slots=True)
class QAItem:
    id: str
    question: str
    relevant_doc_ids: list[str]
    answers: list[str]
    lang: str


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _str_list(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast(list[Any], value)):
        raise ValueError(f"{what} must be a list of strings")
    return list(cast(list[str], value))


def load_queries_json(path: str | Path) -> list[QAItem]:
    """Demo corpus queries: a JSON list of objects.

    Keys: ``id``, ``question``, ``relevant_doc_ids`` (required), ``answers``, ``lang``.
    """
    raw = _read_json(path)
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of queries")
    items: list[QAItem] = []
    for n, entry in enumerate(cast(list[Any], raw)):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry {n} is not an object")
        row = cast(dict[str, Any], entry)
        missing = {"id", "question", "relevant_doc_ids"} - set(row)
        if missing:
            raise ValueError(f"{path}: entry {n} lacks {sorted(missing)}")
        items.append(
            QAItem(
                id=str(row["id"]),
                question=str(row["question"]),
                relevant_doc_ids=_str_list(row["relevant_doc_ids"], f"entry {n} relevant_doc_ids"),
                answers=_str_list(row.get("answers", []), f"entry {n} answers"),
                lang=str(row.get("lang", "")),
            )
        )
    return items


def load_squad_format(
    path: str | Path, lang: str, dataset: str = "squad"
) -> tuple[list[Document], list[QAItem]]:
    """SQuAD 2.0 / SQAC JSON to one Document per article plus answerable questions.

    Paragraphs of the same title are joined by blank lines (duplicates dropped); the
    text starts with ``# {title}``. Doc id is ``stable_id(dataset, title)``. Questions
    with ``is_impossible`` or without answers are skipped.
    """
    raw = _read_json(path)
    data = cast(list[dict[str, Any]], raw["data"])
    paragraphs: dict[str, list[str]] = {}
    items: list[QAItem] = []
    for article in data:
        title = str(article["title"])
        doc_id = stable_id(dataset, title)
        contexts = paragraphs.setdefault(title, [])
        for para in cast(list[dict[str, Any]], article["paragraphs"]):
            context = str(para["context"]).strip()
            if context not in contexts:
                contexts.append(context)
            for qa in cast(list[dict[str, Any]], para["qas"]):
                if qa.get("is_impossible", False):
                    continue
                answers = list(
                    dict.fromkeys(
                        str(a["text"]) for a in cast(list[dict[str, Any]], qa.get("answers", []))
                    )
                )
                if not answers:
                    continue
                items.append(
                    QAItem(
                        id=str(qa["id"]),
                        question=str(qa["question"]),
                        relevant_doc_ids=[doc_id],
                        answers=answers,
                        lang=lang,
                    )
                )
    docs = [
        Document(
            id=stable_id(dataset, title),
            source=f"{dataset}:{title}",
            text=f"# {title}\n\n" + "\n\n".join(contexts),
            format="md",
            title=title,
            metadata={"dataset": dataset, "lang": lang},
        )
        for title, contexts in paragraphs.items()
    ]
    return docs, items


def _open_text(path: Path) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        yield from fh


def article_id(docid: str) -> str | None:
    """Article part of a MIRACL passage id ``"<article>#<n>"``; ``None`` if it does not match.

    The ``<article>#<n>`` format is unverified (plan §5): callers must check the stats.
    """
    article, sep, n = docid.rpartition("#")
    if not sep or not article or not n.isdigit():
        return None
    return article


@dataclass(slots=True)
class MiraclStats:
    topics: int = 0
    qrels_positive: int = 0
    passages: int = 0
    queries_without_positive: int = 0
    queries_without_corpus_passage: int = 0
    missing_relevant: list[str] = field(default_factory=lambda: [])


def load_miracl(
    topics_tsv: str | Path,
    qrels_tsv: str | Path,
    corpus_jsonl: str | Path | Sequence[str | Path],
    lang: str,
    only_judged_articles: bool = False,
) -> tuple[list[Document], list[QAItem], MiraclStats]:
    """MIRACL topics (``qid\\tquery``), qrels (``qid Q0 docid rel``) and corpus JSONL.

    Corpus lines are ``{"docid", "title", "text"}`` (``.jsonl`` or ``.jsonl.gz``, one
    or several shards). Returns one Document per passage (id = docid) and one QAItem
    per topic with at least one positive judgment present in the corpus; judged
    passages absent from the given shards are dropped from the labels and listed in
    ``stats.missing_relevant``. MIRACL has no gold answers, so
    ``answers`` is empty. ``only_judged_articles`` keeps only passages of articles
    (by :func:`article_id`) that have a positive judgment for some loaded topic: a
    small corpus whose distractors are the other topics' relevant articles.
    """
    stats = MiraclStats()
    topics: dict[str, str] = {}
    with Path(topics_tsv).open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 2:
                topics[row[0]] = row[1]
    stats.topics = len(topics)
    positives: dict[str, list[str]] = {}
    with Path(qrels_tsv).open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 4 and int(parts[3]) > 0:
                positives.setdefault(parts[0], []).append(parts[2])
                stats.qrels_positive += 1
    paths = (
        [Path(corpus_jsonl)] if isinstance(corpus_jsonl, str | Path) else map(Path, corpus_jsonl)
    )
    keep: set[str] | None = None
    if only_judged_articles:
        keep = {article_id(d) or d for q in topics for d in positives.get(q, [])}
    docs: list[Document] = []
    for path in paths:
        for line in _open_text(path):
            if not line.strip():
                continue
            row = cast(dict[str, Any], json.loads(line))
            docid = str(row["docid"])
            if keep is not None and (article_id(docid) or docid) not in keep:
                continue
            title = str(row.get("title", ""))
            docs.append(
                Document(
                    id=docid,
                    source=f"miracl-{lang}:{docid}",
                    text=str(row["text"]),
                    format="md",
                    title=title or None,
                    metadata={"dataset": f"miracl-{lang}", "lang": lang},
                )
            )
    stats.passages = len(docs)
    present = {d.id for d in docs}
    items: list[QAItem] = []
    for qid, question in topics.items():
        relevant = positives.get(qid, [])
        if not relevant:
            stats.queries_without_positive += 1
            continue
        stats.missing_relevant.extend(d for d in relevant if d not in present)
        found = [d for d in dict.fromkeys(relevant) if d in present]
        if not found:
            stats.queries_without_corpus_passage += 1
            continue
        items.append(QAItem(qid, question, found, [], lang))
    return docs, items, stats


@dataclass(slots=True)
class RegroupStats:
    passages: int = 0
    articles: int = 0
    unmatched_ids: list[str] = field(default_factory=lambda: [])


def regroup_by_article(
    passages: Sequence[Document], items: Sequence[QAItem] = ()
) -> tuple[list[Document], list[QAItem], RegroupStats]:
    """Join MIRACL passages into one Document per article (passage order by ``<n>``).

    Passage ids that do not match ``<article>#<n>`` are kept as their own article and
    listed in ``stats.unmatched_ids``: a non-empty list means the id format assumption
    does not hold for that data. ``items`` get their relevant ids mapped to articles.
    """
    stats = RegroupStats(passages=len(passages))
    groups: dict[str, list[tuple[int, Document]]] = {}
    for p in passages:
        art = article_id(p.id)
        if art is None:
            stats.unmatched_ids.append(p.id)
            groups.setdefault(p.id, []).append((0, p))
        else:
            groups.setdefault(art, []).append((int(p.id.rpartition("#")[2]), p))
    docs: list[Document] = []
    for art, members in groups.items():
        members.sort(key=lambda m: m[0])
        first = members[0][1]
        title = first.title
        body = "\n\n".join(m[1].text.strip() for m in members)
        docs.append(
            Document(
                id=art,
                source=first.source.rpartition(":")[0] + f":{art}",
                text=f"# {title}\n\n{body}" if title else body,
                format="md",
                title=title,
                metadata={**first.metadata, "passages": len(members)},
            )
        )
    stats.articles = len(docs)
    mapped = [
        replace(
            it,
            relevant_doc_ids=list(dict.fromkeys(article_id(d) or d for d in it.relevant_doc_ids)),
        )
        for it in items
    ]
    return docs, mapped, stats


def sample_items(items: Sequence[QAItem], n: int, seed: int = 0) -> list[QAItem]:
    """Deterministic sample of ``n`` items (all of them, in order, if ``n >= len``)."""
    if n >= len(items):
        return list(items)
    picked = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in picked]
