"""
████████████   ██ ██████              ██                            ████      ██
██        ██ ████     ████            ███                          ██ ███     ██
██        ██████        ███ ██████████████████ ████████           ███  ███    ██
███████████████         ███ ██        ███      ██                ██     ███   ██
██          ███         ███ ██        ███      ██     █████████ ████████████  ██
██           █████   █████  ██        ████     ██              ███        ███ ██
██             █████████    ██         ███████ ██             ███          ██ ██

auteur : @ChatGPT(LLM)

File name : test_pretraining.py

Checks for model configuration, corpus preparation and pretraining validation.

"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import main
import prepare_data
import training.train as training
from data.artifacts import load_token_cache
from tokenizer.normalization import FRENCH_NORMALIZATION, LEGACY_NORMALIZATION, normalize_text
from tokenizer.tokenizer import Tokenizer


class PretrainingTests(unittest.TestCase):
    def test_global_configuration_builds_the_32k_model(self):
        with torch.device("meta"):
            model = main._new_base_model()
        self.assertEqual(main.VOCAB_SIZE, 32_000)
        self.assertEqual(main._base_parameter_count(), 994_510_080)
        self.assertIs(model.embedding.token_emb.weight, model.output_head.weight)
        self.assertTrue(model.activation_checkpointing)
        self.assertEqual(model.blocks[0].attention.head_dim, 128)
        self.assertEqual(main.BATCH_SIZE_CUDA * main.GRAD_ACCUM_STEPS_CUDA * main.SEQ_LENGTH, 131_072)

    def test_activation_checkpointing_preserves_gradients_with_dropout(self):
        model = main.GPT(16, 8, embedding_dim=16, num_heads=2, num_blocks=2, dropout=0.1)
        tokens = torch.arange(8).unsqueeze(0)
        torch.manual_seed(13)
        expected = model(tokens)
        expected.square().mean().backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)

        model.activation_checkpointing = True
        torch.manual_seed(13)
        actual = model(tokens)
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected)
        for parameter, gradient in zip(model.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient)

    def test_hugging_face_menu_writes_a_compact_cache_and_builds_loaders(self):
        text = "Une série de petits textes en français, avec des mots variés pour le test."
        tokenizer = Tokenizer(normalization=FRENCH_NORMALIZATION)
        tokenizer.train([text] * 4, target_vocab_size=48)
        expected = tokenizer.encode(text) + [tokenizer.get_token_to_id()["<EOS>"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_path, tokenizer_path = root / "seed.json", root / "bpe.json"
            tokenizer.save(seed_path)
            cache_dir = root / "cache"
            rows = [("train", text), ("val", text)]
            with patch.multiple(
                main, VOCAB_SIZE=tokenizer.vocab_size(), SEQ_LENGTH=4,
                PRETRAIN_TOKEN_BUDGET=2 * len(expected), PRETRAIN_TOKENIZER_SAMPLE_BYTES=1024,
                PRETRAIN_TOKENIZER_SEED_PATH=seed_path, TOKENIZER_MODEL_PATH=tokenizer_path,
                PRETRAIN_TOKENIZER_SAMPLE_PATH=root / "data/tokenizer_sample.jsonl",
                DATASET_JSONL_PATH=root / "data/train.jsonl", VAL_DATASET_JSONL_PATH=root / "data/val.jsonl",
                PREPARED_CACHE_DIR=cache_dir, CHECKPOINT_DIR=root / "checkpoints", FINAL_MODEL_DIR=root / "models",
            ), patch.object(prepare_data, "get_dataset_split_names", return_value=["fr"]), patch.object(
                prepare_data, "stream_documents", return_value=iter(rows),
            ) as stream, patch.object(prepare_data, "is_validation", side_effect=lambda doc, _: doc == "val"), patch(
                "builtins.input", return_value="2",
            ):
                self.assertEqual(main.main(), 0)
                stream.assert_called_once_with("fr", main.SEED, main.PRETRAIN_HF_REVISION)
                self.assertEqual(main._base_data_counts(), dict.fromkeys(("train", "val"), len(expected)))
                for split in ("train", "val"):
                    payload = json.loads((cache_dir / f"{split}_tokens.json").read_text(encoding="utf-8"))
                    self.assertEqual(payload["dtype"], "uint16")
                    self.assertEqual((cache_dir / f"{split}_tokens.bin").stat().st_size, 2 * len(expected))
                self.assertFalse((root / "data").exists())
                loaders = main._build_dataloaders(Tokenizer.load(tokenizer_path), torch.device("cpu"))
                x, y = next(iter(loaders[1]))
                self.assertEqual(x.dtype, torch.long)
                self.assertEqual(x.tolist(), [expected[:4]])
                self.assertEqual(y.tolist(), [expected[1:5]])
                del loaders

    def test_validation_sample_is_fixed_and_spans_the_split(self):
        full = DataLoader(torch.arange(100), batch_size=2)
        sampled = main._sample_validation_across_corpus(full, 3)
        first = torch.cat(list(sampled)).tolist()
        self.assertEqual(first, [8, 25, 41, 58, 75, 91])
        self.assertEqual(torch.cat(list(sampled)).tolist(), first)
        self.assertIs(main._sample_validation_across_corpus(full, 50), full)

    def test_full_validation_scores_best_model_before_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.manual_seed(19)
            model = main.GPT(8, 4, embedding_dim=8, num_heads=2, num_blocks=1, dropout=0)
            x = torch.randint(0, 8, (6, 4))
            full = DataLoader(TensorDataset(x, x.roll(-1, 1)), batch_size=2)
            sampled = main._sample_validation_across_corpus(full, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            config = training.TrainConfig(
                use_amp=False, eval_interval=1, checkpoint_every_steps=1, eval_max_batches=1,
                save_best_model_state=True, checkpoint_dir=str(root), final_model_dir=str(root),
                benchmark_path=str(root / "metrics.csv"), device="cpu",
            )
            losses = iter([1.0, 2.0, 3.0])
            states = []
            checkpoint_path = root / config.checkpoint_name
            weight_key = "embedding.token_emb.weight"

            def evaluate(candidate, loader, loss_fn, device, use_amp, amp_dtype, max_batches=None):
                weights = candidate.state_dict()[weight_key]
                if loader is full:
                    self.assertIsNone(max_batches)
                    torch.testing.assert_close(weights, states[0], rtol=0, atol=0)
                    checkpoint = torch.load(checkpoint_path, weights_only=True)
                    self.assertEqual((checkpoint["epoch"], checkpoint["step"]), (0, 2))
                    return 4.0
                self.assertIs(loader, sampled)
                self.assertEqual(max_batches, 1)
                states.append(weights.clone())
                return next(losses)

            def loss_fn(logits, targets):
                return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

            with patch.object(training, "evaluate", side_effect=evaluate):
                history = training.train_model(
                    model, full, optimizer, loss_fn, config, val_dataloader=sampled, full_val_dataloader=full,
                )
            best = torch.load(history["final_model_path"], weights_only=True)
            latest = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(history["val_losses"], [1.0, 2.0, 3.0])
            self.assertEqual(best["selection"]["step"], 1)
            self.assertEqual(best["selection"]["full_val_loss"], 4.0)
            self.assertEqual((latest["epoch"], latest["step"]), (1, 3))
            torch.testing.assert_close(latest["model_state_dict"][weight_key], states[-1], rtol=0, atol=0)
            torch.testing.assert_close(model.state_dict()[weight_key], states[0], rtol=0, atol=0)

    def test_strict_corpus_only_publishes_complete_cache(self):
        text = "Un petit corpus français. C'est un exemple."
        tokenizer = Tokenizer()
        tokenizer.train([text] * 3, target_vocab_size=50)
        encode = tokenizer.cached_encoder(max_words=10)
        self.assertEqual(encode(text), tokenizer.encode(text))
        self.assertEqual(encode("  VARIANTE\navec émoji 🙂 <EOS>"), tokenizer.encode("  VARIANTE\navec émoji 🙂 <EOS>"))
        expected = tokenizer.encode(text) + [tokenizer.get_token_to_id()["<EOS>"]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = dict(revision="test-snapshot", min_split_tokens=3, encode=encode)
            args = ("fr", 42, root / "data", root / "cache", len(expected) * 2, tokenizer, 1)
            with patch.object(prepare_data, "is_validation", side_effect=lambda doc, _: doc == "val"):
                with patch.object(prepare_data, "stream_documents", return_value=iter([("train", text)])):
                    with self.assertRaisesRegex(ValueError, "Corpus incomplet"):
                        prepare_data.write_jsonl_and_count(*args, **options)
                self.assertTrue((root / "cache" / prepare_data.PREPARATION_PENDING_NAME).exists())
                self.assertFalse((root / "cache/train_tokens.json").exists())

                rows = iter([("train", text), ("val", text)])
                with patch.object(prepare_data, "stream_documents", return_value=rows) as stream:
                    self.assertEqual(
                        prepare_data.write_jsonl_and_count(*args, **options), (2, len(expected), len(expected)),
                    )
                    stream.assert_called_once_with("fr", 42, "test-snapshot")
            for name in ("train", "val"):
                manifest = root / "cache" / f"{name}_tokens.json"
                self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["source"]["revision"], "test-snapshot")
                with patch("data.artifacts.MAX_TORCH_MMAP_BYTES", 1):
                    tokens = load_token_cache(manifest, tokenizer)
                    self.assertEqual(tokens.tolist(), expected)
                    self.assertFalse(tokens.flags.writeable)
                    dataset = main.TextDataset(tokens, 2)
                    self.assertEqual(dataset[0][1].tolist(), expected[1:3])
                    del dataset, tokens

    def test_bpe_extension_preserves_ids_and_merges(self):
        texts = ["chats chassent les chiens chez ces gens"] * 5
        tokenizer = Tokenizer()
        tokenizer.train(texts, target_vocab_size=24)
        original_ids = tokenizer.get_token_to_id().copy()
        original_merges = tokenizer.merges.copy()

        tokenizer.train(texts, target_vocab_size=32, extend_vocab=True)

        self.assertEqual(set(tokenizer.get_token_to_id().values()), set(range(32)))
        self.assertEqual(tokenizer.merges[:len(original_merges)], original_merges)
        for token, token_id in original_ids.items():
            self.assertEqual(tokenizer.get_token_to_id()[token], token_id)
        self.assertTrue(any(token_id >= 24 for token_id in tokenizer.encode(texts[0])))

    def test_french_normalization_is_applied_by_both_encoders(self):
        raw = "Le cafe\u0301中文 coûte 12 €。 α × π​😀"
        plain = "Le café  coûte 12 €  α × π 😀"
        self.assertEqual(normalize_text(raw, FRENCH_NORMALIZATION), plain)
        self.assertEqual(normalize_text("un中文字texte", FRENCH_NORMALIZATION), "un texte")
        self.assertEqual(normalize_text("中文。日本語、한국어 пример مثال �", FRENCH_NORMALIZATION), "")
        self.assertEqual(normalize_text("c\u00adœur", FRENCH_NORMALIZATION), "cœur")

        tokenizer = Tokenizer(normalization=FRENCH_NORMALIZATION)
        tokenizer.train([raw] * 4, target_vocab_size=32)
        self.assertEqual(tokenizer.encode(raw), tokenizer.encode(plain))
        self.assertEqual(tokenizer.cached_encoder()(raw), tokenizer.encode(raw))
        self.assertEqual(tokenizer.encode("中文。"), [])
        self.assertTrue(all(normalize_text(token, FRENCH_NORMALIZATION) == token for token in tokenizer.get_vocab()))

    def test_legacy_tokenizer_compatibility_and_filtered_seed(self):
        legacy = Tokenizer()
        legacy.train(["français 中文 العربية α"] * 4, target_vocab_size=40)
        original_fingerprint = legacy.fingerprint()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            legacy.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            del payload["normalization"]
            path.write_text(json.dumps(payload), encoding="utf-8")
            reloaded = Tokenizer.load(path)
            self.assertEqual(reloaded.normalization, LEGACY_NORMALIZATION)
            self.assertEqual(reloaded.fingerprint(), original_fingerprint)

            filtered = prepare_data._filter_tokenizer_seed(reloaded, FRENCH_NORMALIZATION)
            self.assertEqual(set(filtered.get_token_to_id().values()), set(range(filtered.vocab_size())))
            self.assertTrue(all(normalize_text(token, FRENCH_NORMALIZATION) == token for token in filtered.get_vocab()))
            self.assertTrue(all(left + right in filtered.get_vocab() for left, right in filtered.merges))
            filtered.save(path)
            rebuilt = Tokenizer.load(path)
            self.assertEqual(rebuilt.normalization, FRENCH_NORMALIZATION)
            self.assertEqual(rebuilt.fingerprint(), filtered.fingerprint())
            self.assertNotEqual(rebuilt.fingerprint(), original_fingerprint)

    def test_local_menu_prepares_cache_and_checks_source_file(self):
        text = "Un corpus francais. Deux textes differents pour le test. " * 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path, val_path = root / "train.jsonl", root / "val.jsonl"
            train_path.write_text(
                json.dumps({"id": "train", "text": text + " 中文。"}) + "\n"
                + json.dumps({"id": "foreign", "text": "日本語。"}) + "\n",
                encoding="utf-8",
            )
            val_path.write_text(json.dumps({"id": "val", "text": "Deux autres textes."}) + "\n", encoding="utf-8")
            cache_dir, bpe_path = root / "cache", root / "bpe_model.json"
            with patch.multiple(
                main, VOCAB_SIZE=36, SEQ_LENGTH=2, DATASET_JSONL_PATH=str(train_path),
                VAL_DATASET_JSONL_PATH=str(val_path), PREPARED_CACHE_DIR=cache_dir,
                TOKENIZER_MODEL_PATH=str(bpe_path), PRETRAIN_TOKENIZER_SAMPLE_PATH=root / "missing_sample",
                PRETRAIN_TOKENIZER_SEED_PATH=root / "missing_seed", CHECKPOINT_DIR=str(root / "checkpoints"),
                FINAL_MODEL_DIR=str(root / "models"), PRETRAIN_ADDITIONS_DIR=None, BASE_PREPARED_CACHE_DIR=None,
            ), patch("builtins.input", return_value="2"):
                self.assertEqual(main.main(), 0)
                tokenizer = Tokenizer.load(bpe_path)
                self.assertEqual(tokenizer.normalization, FRENCH_NORMALIZATION)
                tokens = load_token_cache(cache_dir / "train_tokens.json", tokenizer)
                self.assertEqual(tokens.tolist(), tokenizer.encode(text) + [tokenizer.get_token_to_id()["<EOS>"]])
                del tokens
                self.assertTrue(main._base_data_ready())
                with val_path.open("a", encoding="utf-8") as source:
                    source.write("\n")
                self.assertFalse(main._base_data_ready())

    def test_imported_run_reads_transferred_cache_without_raw_corpus(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val = root / "train.jsonl", root / "val.jsonl"
            for path, text in ((train, "Un texte français pour le corpus."), (val, "Une autre phrase française.")):
                path.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
            tokenizer = Tokenizer(normalization=FRENCH_NORMALIZATION)
            tokenizer.train(["Un texte français pour le corpus. Une autre phrase française."] * 4, 36)
            bpe_path = root / "bpe_model.json"
            tokenizer.save(bpe_path)
            old_cache = root / "old_cache"
            prepare_data.prepare_local_dataset(
                train, val, old_cache, bpe_path, tokenizer.vocab_size(), 2,
                sample_path=train, sample_bytes=1000, seed_tokenizer_path=root / "missing",
                normalization=FRENCH_NORMALIZATION,
            )
            for split in ("train", "val"):
                manifest = old_cache / f"{split}_tokens.json"
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                payload["bin_path"] = f"J:/remote/cache/{split}_tokens.bin"
                payload["source_file"]["path"] = f"J:/remote/data/{split}.jsonl"
                manifest.write_text(json.dumps(payload), encoding="utf-8")
            cache_dir = root / "cache"
            shutil.copytree(old_cache, cache_dir)
            train.unlink()
            val.unlink()

            model_dir = root / "models"
            model_dir.mkdir()
            with patch.multiple(
                main, VOCAB_SIZE=tokenizer.vocab_size(), SEQ_LENGTH=2, DATASET_JSONL_PATH=train,
                VAL_DATASET_JSONL_PATH=val, PREPARED_CACHE_DIR=cache_dir, TOKENIZER_MODEL_PATH=bpe_path,
                CHECKPOINT_DIR=root / "checkpoints", FINAL_MODEL_DIR=model_dir, PRETRAIN_ADDITIONS_DIR=None,
            ):
                self.assertFalse(main._base_data_ready())
                main._base_model_path().touch()
                self.assertTrue(main._base_data_ready())
                (cache_dir / "val_tokens.bin").write_bytes(b"\0")
                self.assertFalse(main._base_data_ready())


if __name__ == "__main__":
    unittest.main()
