"""Import pinned French text sources and keep attribution beside each document."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from data.artifacts import atomic_json, file_identity
from tokenizer.normalization import normalize_text


BASE_SOURCE = {
    "dataset": "OpenLLM-France/Luciole-Training-Dataset",
    "url": "https://huggingface.co/datasets/OpenLLM-France/Luciole-Training-Dataset",
    "original_dataset_url": "https://huggingface.co/datasets/epfml/FineWeb2-HQ",
    "config": "Fineweb2-HQ",
    "split": "fr",
    "license": "ODC-BY-1.0",
    "license_url": "https://opendatacommons.org/licenses/by/1-0/",
    "compilation_license": "CC-BY-SA-4.0",
    "compilation_license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    "credit": "OpenLLM France et EPFL Machine Learning and Optimization Laboratory",
    "citation": "https://arxiv.org/abs/2502.10361",
}
BOOKS = {
    "dataset": "phuvey/romans-francais-19e",
    "revision": "fc371b434691f35e0dc4084ee032aa9b3c3f60fb",
    "license": "CC0-1.0",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "credit": "phuvey et les bénévoles du Project Gutenberg",
}
WIKIPEDIA = {
    "dataset": "wikimedia/wikipedia",
    "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    "config": "20231101.fr",
    "file": "20231101.fr/train-00011-of-00017.parquet",
    "license": "CC-BY-SA-3.0",
    "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
    "credit": "Contributeurs de Wikipédia",
}


def _download(source, filename, directory):
    options = {
        "repo_id": source["dataset"],
        "filename": filename,
        "repo_type": "dataset",
        "revision": source["revision"],
        "local_dir": directory / source["dataset"].rsplit("/", 1)[1],
        "token": False,
    }
    try:
        return Path(hf_hub_download(**options, local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(hf_hub_download(**options))


def _read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def _text_digest(text, normalization):
    canonical = " ".join(normalize_text(text, normalization).split())
    if canonical:
        return hashlib.blake2b(canonical.encode("utf-8"), digest_size=16).digest()
    return None


def _book_documents(path):
    for row in _read_jsonl(path):
        book_id = row["gutenberg_id"]
        yield {
            "id": f"gutenberg:{book_id}", "title": row["title"], "author": row["author"],
            "url": f"https://www.gutenberg.org/ebooks/{book_id}", "text": row["text"],
            "source": BOOKS,
        }


def _wiki_documents(path, split):
    with parquet.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=512, columns=["id", "title", "url", "text"]):
            for row in batch.to_pylist():
                article_id = f"wikipedia-fr:{row['id']}"
                bucket = int.from_bytes(hashlib.sha256(article_id.encode()).digest()[:8], "big") % 100
                if (bucket < 1) == (split == "val"):
                    yield {**row, "id": article_id, "source": WIKIPEDIA}


def prepare_additions(output_dir, train_path, val_path, normalization):
    """Build supplements with exact normalized deduplication against both base splits."""
    base = {"train": file_identity(train_path), "val": file_identity(val_path)}
    outputs = {split: output_dir / f"{split}.jsonl" for split in base}
    manifest = output_dir / "sources.json"
    contract = {
        "base": base,
        "normalization": normalization,
        "sources": [BOOKS, WIKIPEDIA],
        "wikipedia_validation_percent": 1,
    }
    if manifest.is_file() and all(p.is_file() for p in outputs.values()):
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["contract"] == contract and saved["outputs"] == {s: file_identity(p) for s, p in outputs.items()}:
            return outputs

    downloads = output_dir.parent / "corpus_sources" / "downloads"
    books = {
        "train": _download(BOOKS, "train.jsonl", downloads),
        "val": _download(BOOKS, "validation.jsonl", downloads),
    }
    wikipedia = _download(WIKIPEDIA, WIKIPEDIA["file"], downloads)

    print("[corpus] Indexation des doublons exacts dans les jeux de base", flush=True)
    seen = set()
    for path in (train_path, val_path):
        for row in _read_jsonl(path):
            digest = _text_digest(row["text"], normalization)
            if digest is not None:
                seen.add(digest)

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = {split: path.with_suffix(".jsonl.tmp") for split, path in outputs.items()}
    counts = {}
    for split in ("val", "train"):
        counts[split] = {}
        with temporary[split].open("w", encoding="utf-8") as output:
            for source, rows in (
                (BOOKS, _book_documents(books[split])),
                (WIKIPEDIA, _wiki_documents(wikipedia, split)),
            ):
                accepted = 0
                for row in rows:
                    digest = _text_digest(row["text"], normalization)
                    if digest is None or digest in seen:
                        continue
                    seen.add(digest)
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    accepted += 1
                counts[split][source["dataset"]] = accepted
                print(f"[corpus] {split} | {source['dataset']} | {accepted:,} documents", flush=True)

    if base != {"train": file_identity(train_path), "val": file_identity(val_path)}:
        raise RuntimeError("Un fichier de base a change pendant le dedoublonnage.")
    for split, path in outputs.items():
        temporary[split].replace(path)
    atomic_json(manifest, {
        "contract": contract,
        "documents": counts,
        "outputs": {split: file_identity(path) for split, path in outputs.items()},
    })
    return outputs
