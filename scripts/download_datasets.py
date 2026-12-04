"""Download the benchmark datasets into ``data/`` (not versioned).

Dry run by default: prints dataset, URL, license and approximate size. Downloads only
with ``--yes``. Datasets are never redistributed with the repo (plan §5).

    uv run python scripts/download_datasets.py            # show the plan
    uv run python scripts/download_datasets.py --yes      # download
    uv run python scripts/download_datasets.py --yes --only squad2

MessIRve (spanish-ir/messirve) is excluded on purpose: cc-by-nc-4.0, non-commercial.

URLs and file layouts are "sin verificar 2026-12-03" unless noted: if one 404s, check
the dataset card and fix the URL here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
HF = "https://huggingface.co/datasets"


@dataclass(frozen=True, slots=True)
class Item:
    dataset: str
    url: str
    target: str  # relative to the data dir
    license: str
    approx_size: str


def plan(miracl_shards: int) -> list[Item]:
    miracl = f"{HF}/miracl/miracl/resolve/main/miracl-v1.0-es"
    corpus = f"{HF}/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-es"
    items = [
        Item(
            "miracl-es",
            f"{miracl}/topics/topics.miracl-v1.0-es-dev.tsv",
            "miracl-es/topics.miracl-v1.0-es-dev.tsv",
            "apache-2.0 (card); text from Wikipedia, CC BY-SA (sin verificar)",
            "< 1 MB (sin verificar)",
        ),
        Item(
            "miracl-es",
            f"{miracl}/qrels/qrels.miracl-v1.0-es-dev.tsv",
            "miracl-es/qrels.miracl-v1.0-es-dev.tsv",
            "apache-2.0 (card)",
            "< 1 MB (sin verificar)",
        ),
    ]
    items += [
        Item(
            "miracl-es",
            f"{corpus}/docs-{i}.jsonl.gz",
            f"miracl-es/corpus/docs-{i}.jsonl.gz",
            "apache-2.0 (card); text from Wikipedia, CC BY-SA (sin verificar)",
            "shard size sin verificar (10,373,953 passages in all shards)",
        )
        for i in range(miracl_shards)
    ]
    items += [
        Item(
            "sqac",
            f"{HF}/PlanTL-GOB-ES/SQAC/resolve/main/dev.json",
            "sqac/dev.json",
            "ambiguous on the card (cc-by-sa-4.0 tag, 'CC Attribution 4.0' text): "
            "treated as CC BY-SA 4.0",
            "a few MB (sin verificar)",
        ),
        Item(
            "squad2",
            "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
            "squad2/dev-v2.0.json",
            "cc-by-sa-4.0 (rajpurkar/squad_v2 card)",
            "~4 MB (sin verificar)",
        ),
    ]
    return items


def download(item: Item, data_dir: Path, client: httpx.Client) -> None:
    target = data_dir / item.target
    if target.exists():
        print(f"  skip (exists) {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with client.stream("GET", item.url) as resp:
        resp.raise_for_status()
        with partial.open("wb") as fh:
            for block in resp.iter_bytes(1 << 20):
                fh.write(block)
    partial.replace(target)
    print(f"  saved {target} ({target.stat().st_size / 1e6:.1f} MB)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--yes", action="store_true", help="really download")
    parser.add_argument("--only", choices=["miracl-es", "sqac", "squad2"], action="append")
    parser.add_argument(
        "--miracl-shards",
        type=int,
        default=1,
        help="MIRACL-es corpus shards docs-0..N-1 (relevant passages in other shards are "
        "reported as missing by the loader)",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args(argv)
    items = [i for i in plan(args.miracl_shards) if not args.only or i.dataset in args.only]
    for item in items:
        print(f"{item.dataset:10} {item.approx_size}\n  {item.url}\n  license: {item.license}")
    if not args.yes:
        print("\nDry run. Re-run with --yes to download into", args.data_dir)
        return 0
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        for item in items:
            print(f"downloading {item.url}")
            download(item, args.data_dir, client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
