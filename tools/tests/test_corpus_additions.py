import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as parquet

from data import corpus_additions
from data.artifacts import load_token_cache
from prepare_data import prepare_local_dataset
from tokenizer.normalization import FRENCH_NORMALIZATION
from tokenizer.tokenizer import Tokenizer


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class CorpusAdditionsTests(unittest.TestCase):
    def test_import_deduplicates_and_preserves_document_credits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path, val_path = root / "base_train.jsonl", root / "base_val.jsonl"
            write_rows(train_path, [{"id": "tr", "text": "Un texte déjà connu."}])
            write_rows(val_path, [{"id": "val", "text": "Un article de référence."}])
            books_train, books_val = root / "books_train.jsonl", root / "books_val.jsonl"
            write_rows(books_train, [
                {"gutenberg_id": 1, "title": "Titre A", "author": "Auteur", "text": "Une nouvelle histoire."},
                {"gutenberg_id": 2, "title": "Titre B", "author": "Auteur", "text": "Un texte 中文 déjà connu."},
            ])
            write_rows(books_val, [
                {"gutenberg_id": 3, "title": "Titre C", "author": "Auteur", "text": "Un roman distinct."},
            ])
            wikipedia = root / "wiki.parquet"
            parquet.write_table(pa.Table.from_pylist([
                {"id": "100", "title": "Sciences", "url": "https://fr.wikipedia.org/wiki/Sciences",
                 "text": "Un article scientifique inédit."},
                {"id": "101", "title": "Article", "url": "https://fr.wikipedia.org/wiki/Article",
                 "text": "Un article de référence."},
            ]), wikipedia)
            output_dir = root / "additions"
            with patch.object(corpus_additions, "_download", side_effect=[books_train, books_val, wikipedia]):
                outputs = corpus_additions.prepare_additions(output_dir, train_path, val_path, FRENCH_NORMALIZATION)
            train = list(corpus_additions._read_jsonl(outputs["train"]))
            val = list(corpus_additions._read_jsonl(outputs["val"]))
            by_id = {row["id"]: row for row in train + val}
            self.assertEqual(set(by_id), {"gutenberg:1", "gutenberg:3", "wikipedia-fr:100"})
            self.assertIn("gutenberg:1", {row["id"] for row in train})
            self.assertIn("gutenberg:3", {row["id"] for row in val})
            self.assertEqual(by_id["gutenberg:1"]["source"]["license"], "CC0-1.0")
            self.assertEqual(by_id["wikipedia-fr:100"]["source"]["license"], "CC-BY-SA-3.0")
            self.assertEqual(by_id["wikipedia-fr:100"]["url"], "https://fr.wikipedia.org/wiki/Sciences")
            with patch.object(corpus_additions, "_download", side_effect=AssertionError("Import already prepared")):
                self.assertEqual(
                    corpus_additions.prepare_additions(output_dir, train_path, val_path, FRENCH_NORMALIZATION), outputs,
                )

    def test_enrichment_appends_to_a_compatible_encoded_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val = root / "train.jsonl", root / "val.jsonl"
            train_add, val_add = root / "train_add.jsonl", root / "val_add.jsonl"
            write_rows(train, [{"text": "Je prépare les données."}])
            write_rows(val, [{"text": "Un fichier de validation."}])
            write_rows(train_add, [{"text": "Un texte ajouté."}])
            write_rows(val_add, [{"text": "Une autre phrase."}])
            tokenizer = Tokenizer(normalization=FRENCH_NORMALIZATION)
            tokenizer.train(["Je prépare les données. Un fichier de validation. Un texte ajouté. Une autre phrase."] * 4, 42)
            model = root / "bpe.json"
            tokenizer.save(model)
            base, enriched = root / "base", root / "enriched"
            options = {
                "sample_path": train, "sample_bytes": 1000,
                "seed_tokenizer_path": root / "missing", "normalization": FRENCH_NORMALIZATION,
            }
            prepare_local_dataset(train, val, base, model, tokenizer.vocab_size(), 2, **options)
            prepare_local_dataset(
                train, val, enriched, model, tokenizer.vocab_size(), 2, **options,
                additions={"train": train_add, "val": val_add}, reuse_cache_dir=base,
            )
            eos = tokenizer.get_token_to_id()["<EOS>"]
            for split, added in (("train", "Un texte ajouté."), ("val", "Une autre phrase.")):
                manifest = f"{split}_tokens.json"
                before = load_token_cache(base / manifest, tokenizer).tolist()
                after = load_token_cache(enriched / manifest, tokenizer).tolist()
                self.assertEqual(after, before + tokenizer.encode(added) + [eos])


if __name__ == "__main__":
    unittest.main()
