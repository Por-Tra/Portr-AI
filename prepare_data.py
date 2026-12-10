# -*- coding: utf-8 -*-
"""
████████████   ██ ██████              ██                            ████      ██
██        ██ ████     ████            ███                          ██ ███     ██
██        ██████        ███ ██████████████████ ████████           ███  ███    ██
███████████████         ███ ██        ███      ██                ██     ███   ██
██          ███         ███ ██        ███      ██     █████████ ████████████  ██
██           █████   █████  ██        ████     ██              ███        ███ ██
██             █████████    ██         ███████ ██             ███          ██ ██

auteur : @Lucas Contreras Hodapp

File name : main.py

description du script:
    
    Ce script prépare les données pour l'entraînement d'un modèle de langage. Il effectue les étapes suivantes :
    1. Télécharge et charge le dataset "OpenLLM-France/Luciole-Training-Dataset" avec la configuration "Fineweb2-HQ".
    2. Nettoie le texte en supprimant les caractères de contrôle et en normalisant les espaces.
    3. Génère un échantillon de texte pour entraîner le tokenizer.
    4. Entraîne un tokenizer BPE sur l'échantillon de texte et le sauvegarde.
    5. Divise les documents en ensembles d'entraînement et de validation selon un pourcentage spécifié.
    6. Encode les documents en tokens à l'aide du tokenizer entraîné et sauvegarde les résultats dans des fichiers binaires.

MEMO : python prepare_data.py --split fr --token-budget 500000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from array import array
from contextlib import ExitStack
from pathlib import Path
from typing import Iterable, Iterator

from datasets import get_dataset_split_names, load_dataset
from tqdm import tqdm

from tokenizer.tokenizer import Tokenizer
from tokenizer.normalization import LEGACY_NORMALIZATION, normalize_text
from data.artifacts import TOKEN_CACHE_DTYPES, atomic_json, file_identity, load_token_cache


DATASET_NAME = "OpenLLM-France/Luciole-Training-Dataset"
DATASET_CONFIG = "Fineweb2-HQ"
DEFAULT_SPLIT = "fr"
DEFAULT_TOKENIZER_SAMPLE_BYTES = 300 * 1024 * 1024
DEFAULT_TOKEN_BUDGET = 500_000_000
DEFAULT_VAL_PERCENT = 1
DEFAULT_SEED = 42
ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data/datasets"
DEFAULT_CACHE_DIR = ROOT_DIR / "artifacts/cache"
DEFAULT_TOKENIZER_PATH = ROOT_DIR / "tokenizer/token/bpe_model.json"
PREPARATION_PENDING_NAME = ".preparation_in_progress"
EOS_TOKEN = "<EOS>"

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(value):
    if not isinstance(value, str):
        return ""
    
    text = CONTROL_CHARS.sub(" ", value).replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def document_id(doc, text):
    value = doc.get("id")
    
    if value is not None and str(value).strip():
        return str(value)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_validation(doc_id, percent):
    bucket = int.from_bytes(hashlib.sha256(doc_id.encode("utf-8")).digest()[:8], "big") % 100
    return bucket < percent


def stream_documents(split, seed, revision=None):
    """ Itère sur les documents d'un split du dataset, en nettoyant le texte et en ignorant les documents trop courts.

    Args:
        split (str): Nom du split du dataset à utiliser (ex: "fr")
        seed (int): Graine pour le mélange aléatoire des documents

    Yields:
        tuple[str, str]: Un tuple contenant l'ID du document et son texte nettoyé.
    """
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=split,
        streaming=True,
        revision=revision,
        columns=["id", "text"],
    ).shuffle(seed=seed, buffer_size=10_000)

    for doc in dataset:
        text = clean_text(doc.get("text"))
        if len(text) < 40:
            continue
        yield document_id(doc, text), text


def write_tokenizer_sample(split, seed, output_path, sample_bytes, val_percent, revision=None):
    """ Ecrit un échantillon de texte pour entraîner le tokenizer, en respectant la taille maximale spécifiée.

    Args:
        split (str): nom du split du dataset à utiliser (ex: "fr")
        seed (int): graine pour le mélange aléatoire des documents
        output_path (Path): chemin du fichier de sortie pour l'échantillon JSONL
        sample_bytes (int): taille maximale de l'échantillon en octets
        val_percent (int): pourcentage de documents à utiliser pour la validation

    Returns:
        int: taille totale de l'échantillon écrit en octets
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with (output_path.open("w", encoding="utf-8") as output,
          tqdm(total=sample_bytes, desc="Tokenizer sample", unit="B", unit_scale=True, unit_divisor=1024) as progress):
        for doc_id, text in stream_documents(split, seed, revision):
            if is_validation(doc_id, val_percent):
                continue
            output.write(json.dumps({"id": doc_id, "text": text}, ensure_ascii=False) + "\n")
            size = len(text.encode("utf-8"))
            total += size
            progress.update(size)
            if total >= sample_bytes:
                break
    return total


def iter_jsonl(path):
    """ Itère sur les documents d'un fichier JSONL, en nettoyant le texte et en ignorant les lignes vides.

    Args:
        path (Path): Chemin vers le fichier JSONL

    Yields:
        tuple[str, str]: Un tuple contenant l'ID du document et son texte nettoyé.
    """

    with path.open("r", encoding="utf-8") as source:

        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            text = item.get("text", "")

            if text:
                yield str(item.get("id", "")), text


def write_jsonl_and_count(split, seed, output_dir, cache_dir, token_budget, tokenizer, val_percent,
                          *, revision=None, min_split_tokens=None, encode=None, token_dtype="int32"):
    """ Ecrit les documents dans des fichiers JSONL séparés pour l'entraînement et la validation, en respectant le budget de tokens.

    Args:
        split (str): nom du split
        seed (int): graine pour génération aléatoire
        output_dir (Path): chemin de sortie
        token_budget (int): nombre de token de génération
        tokenizer (Tokenizer): Instance de génération de tokens
        val_percent (int): pourcentage de documents à utiliser pour la validation

    Returns:
        tuple[int, int, int]: nombre total de documents, nombre de tokens pour l'entraînement, nombre de tokens pour la validation
    """
    vocab_size = max(tokenizer.get_token_to_id().values()) + 1
    if token_dtype == "uint16" and vocab_size > 65_536:
        raise ValueError("Le cache uint16 accepte au maximum 65 536 IDs.")
    typecode = {"int32": "i", "uint16": "H"}[token_dtype]
    cache_dir.mkdir(parents=True, exist_ok=True)
    pending_path = cache_dir / PREPARATION_PENDING_NAME
    pending_path.write_text("Preparation incomplete: ne pas utiliser les caches.\n", encoding="utf-8")
    splits = ("train", "val")
    buffers = {split_name: array(typecode) for split_name in splits}
    counts = {"train": 0, "val": 0}
    documents = 0
    encode = encode or tokenizer.encode
    eos_id = tokenizer.get_token_to_id()[EOS_TOKEN]
    with ExitStack() as stack:
        handles = {}
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            handles = {
                name: stack.enter_context((output_dir / f"{name}.jsonl").open("w", encoding="utf-8"))
                for name in splits
            }
        binary_handles = {
            name: stack.enter_context((cache_dir / f"{name}_tokens.bin").open("wb"))
            for name in splits
        }
        progress = stack.enter_context(tqdm(total=token_budget, desc="Collecting and encoding", unit="tok"))
        for doc_id, text in stream_documents(split, seed, revision):
            encoded = encode(text)
            if not encoded:
                continue
            encoded.append(eos_id)
            encoded_count = len(encoded)

            target = "val" if is_validation(doc_id, val_percent) else "train"
            if handles:
                handles[target].write(json.dumps({"id": doc_id, "text": text}, ensure_ascii=False) + "\n")
            buffers[target].extend(encoded)
            counts[target] += encoded_count
            documents += 1
            progress.update(encoded_count)

            if len(buffers[target]) >= 1_000_000:
                buffers[target].tofile(binary_handles[target])
                buffers[target] = array(typecode)
            if counts["train"] + counts["val"] >= token_budget:
                break

        for name in splits:
            buffers[name].tofile(binary_handles[name])

    if min_split_tokens is not None and (
        sum(counts.values()) < token_budget or min(counts.values()) < min_split_tokens
    ):
        raise ValueError(
            f"Corpus incomplet : train={counts['train']:,}, val={counts['val']:,}, "
            f"budget={token_budget:,}, minimum par split={min_split_tokens:,}."
        )

    # Publish manifests only after the entire stream and file closing succeeded.
    # On error the pending marker remains, even if older manifests still exist.
    fingerprint = tokenizer.fingerprint()
    for split_name in splits:
        atomic_json(cache_dir / f"{split_name}_tokens.json", {
                    "split": split_name,
                    "token_count": counts[split_name],
                    "dtype": token_dtype,
                    "bin_path": f"{split_name}_tokens.bin",
                    "tokenizer_fingerprint": fingerprint,
                    "tokenizer_vocab_size": vocab_size,
                    "source": {"dataset": DATASET_NAME, "config": DATASET_CONFIG, "split": split,
                               "revision": revision, "seed": seed, "val_percent": val_percent}
                })
    pending_path.unlink()
    return documents, counts["train"], counts["val"]


def _encode_jsonl_split(path, bin_path, encode, eos_id, split, *, append=False):
    token_count = 0
    buffer = array("i")
    with bin_path.open("ab" if append else "wb") as output:
        for _, text in tqdm(iter_jsonl(path), desc=f"Encoding {split}"):
            encoded = encode(text)
            if not encoded:
                continue
            buffer.extend(encoded)
            buffer.append(eos_id)
            if len(buffer) >= 1_000_000:
                buffer.tofile(output)
                token_count += len(buffer)
                buffer = array("i")
        buffer.tofile(output)
    return token_count + len(buffer)


def encode_jsonl(path, cache_dir, tokenizer, split):
    """ Encode les documents d'un fichier JSONL en tokens et les écrit dans un fichier binaire, en respectant le split spécifié.

    Args:
        path (Path): chemin du fichier JSONL à encoder
        cache_dir (Path): répertoire de cache pour les fichiers binaires et manifestes
        tokenizer (Tokenizer): Instance de génération de tokens
        split (str): nom du split (ex: "train" ou "val")

    Raises:
        RuntimeError: Si une préparation précédente est incomplète (fichier .preparation_in_progress présent)

    Returns:
        int: nombre total de tokens encodés et écrits dans le fichier binaire
    """

    cache_dir.mkdir(parents=True, exist_ok=True)
    pending_path = cache_dir / PREPARATION_PENDING_NAME

    if pending_path.exists():
        raise RuntimeError("Preparation precedente incomplete: relancer la preparation complete")
    
    pending_path.write_text("Encodage incomplet.\n", encoding="utf-8")
    bin_path = cache_dir / f"{split}_tokens.bin"
    manifest_path = cache_dir / f"{split}_tokens.json"
    token_count = _encode_jsonl_split(path, bin_path, tokenizer.cached_encoder(), tokenizer.get_token_to_id()[EOS_TOKEN], split)

    atomic_json(manifest_path, {"split": split, "token_count": token_count, "dtype": "int32", "bin_path": str(bin_path.resolve()),
                               "tokenizer_fingerprint": tokenizer.fingerprint(),
                               "tokenizer_vocab_size": max(tokenizer.get_token_to_id().values()) + 1})
    pending_path.unlink()
    return token_count


def _filter_tokenizer_seed(seed, normalization):
    """Reuse BPE merges compatible with the new normalization."""
    filtered = Tokenizer(seed.end_of_word, normalization=normalization)
    tokens = [token for _, token in sorted(seed.get_id_to_token().items())
              if normalize_text(token, normalization) == token]
    filtered.token_to_id = {token: idx for idx, token in enumerate(tokens)}
    filtered.id_to_token = dict(enumerate(tokens))
    filtered.vocab = set(tokens)
    filtered.merges = [(left, right) for left, right in seed.merges
                       if all(token in filtered.vocab for token in (left, right, left + right))]
    filtered.merge_ranks = {pair: rank for rank, pair in enumerate(filtered.merges)}
    return filtered


def _reuse_local_cache(cache_dir, split, source, tokenizer, destination):
    if cache_dir is None or cache_dir.resolve() == destination.parent.resolve():
        return 0
    manifest = cache_dir / f"{split}_tokens.json"
    try:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        if (metadata.get("source_file") != source or metadata.get("additional_source") is not None
                or metadata.get("bin_path") != destination.name):
            return 0
        count = len(load_token_cache(manifest, tokenizer))
    except (OSError, ValueError, RuntimeError):
        return 0
    shutil.copyfile(cache_dir / destination.name, destination)
    return count


def prepare_local_dataset(train_path, val_path, cache_dir, tokenizer_path, vocab_size, seq_length,
                          *, sample_path, sample_bytes, seed_tokenizer_path,
                          normalization=LEGACY_NORMALIZATION, additions=None, reuse_cache_dir=None):
    """Encode les deux jeux JSONL locaux avec le BPE configure pour l'entrainement."""
    if sample_bytes <= 0 or seq_length <= 0:
        raise ValueError("La taille de l'echantillon BPE et le contexte doivent etre positifs.")
    
    sources = {"train": train_path, "val": val_path}
    identities = {split: file_identity(path) for split, path in sources.items()}
    additions = additions or {}
    added_identities = {split: file_identity(path) for split, path in additions.items()}
    
    if train_path.resolve() == val_path.resolve():
        raise ValueError("L'entrainement et la validation exigent deux fichiers sources distincts.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    pending = cache_dir / PREPARATION_PENDING_NAME
    pending.write_text("Preparation des caches locaux incomplete.\n", encoding="utf-8")
    
    tokenizer = Tokenizer.load(tokenizer_path) if tokenizer_path.is_file() else None
    if (tokenizer is None or tokenizer.normalization != normalization
            or set(tokenizer.get_token_to_id().values()) != set(range(vocab_size))):
        tokenizer = Tokenizer(normalization=normalization)
        extend_vocab = False
        if seed_tokenizer_path.is_file():
            seed = Tokenizer.load(seed_tokenizer_path)
            if seed.normalization != normalization:
                seed = _filter_tokenizer_seed(seed, normalization)
            seed_ids = seed.get_token_to_id()
            if len(seed_ids) <= vocab_size and set(seed_ids.values()) == set(range(len(seed_ids))):
                tokenizer = seed
                extend_vocab = len(seed_ids) < vocab_size

        sample_source = sample_path if sample_path.is_file() else train_path

        def sample_texts():
            total = 0
            for _, text in iter_jsonl(sample_source):
                yield text
                total += len(text.encode("utf-8"))
                if total >= sample_bytes:
                    break

        if tokenizer.vocab_size() < vocab_size:
            tokenizer.train(sample_texts(), target_vocab_size=vocab_size, verbose=True, extend_vocab=extend_vocab)
        if set(tokenizer.get_token_to_id().values()) != set(range(vocab_size)):
            raise ValueError(f"Le BPE n'a pas atteint {vocab_size:,} IDs consecutifs.")
        temporary = tokenizer_path.with_suffix(".json.tmp")
        tokenizer.save(temporary)
        temporary.replace(tokenizer_path)

    encode = tokenizer.cached_encoder()
    eos_id = tokenizer.get_token_to_id()[EOS_TOKEN]
    counts = {}
    for split, path in sources.items():
        bin_path = cache_dir / f"{split}_tokens.bin"
        base_count = _reuse_local_cache(reuse_cache_dir, split, identities[split], tokenizer, bin_path)
        if base_count == 0:
            base_count = _encode_jsonl_split(path, bin_path, encode, eos_id, split)
        added_count = (
            _encode_jsonl_split(additions[split], bin_path, encode, eos_id, f"{split} ajoute", append=True)
            if split in additions else 0
        )
        counts[split] = base_count + added_count
        if split in additions:
            print(f"[corpus] {split} | base={base_count:,} | ajouts={added_count:,} tokens")
        if counts[split] <= seq_length:
            raise ValueError(f"Le jeu {split} ne contient pas assez de tokens pour un contexte de {seq_length}.")

    if (identities != {split: file_identity(path) for split, path in sources.items()}
            or added_identities != {split: file_identity(path) for split, path in additions.items()}):
        raise RuntimeError("Un fichier source a change pendant l'encodage. Relancer la preparation.")
    fingerprint = tokenizer.fingerprint()
    for split, count in counts.items():
        atomic_json(cache_dir / f"{split}_tokens.json", {
            "split": split, "token_count": count, "dtype": "int32", "bin_path": f"{split}_tokens.bin",
            "tokenizer_fingerprint": fingerprint, "tokenizer_vocab_size": vocab_size,
            "source_file": identities[split],
            "additional_source": added_identities.get(split),
        })
    pending.unlink()
    return counts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=DEFAULT_TOKENIZER_SAMPLE_BYTES)
    parser.add_argument("--val-percent", type=int, default=DEFAULT_VAL_PERCENT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--vocab-size", type=int, default=16_000)
    parser.add_argument("--revision", help="Revision Hugging Face du corpus")
    return parser.parse_args()


def prepare_dataset(split=DEFAULT_SPLIT, token_budget=DEFAULT_TOKEN_BUDGET, 
                    tokenizer_sample_bytes=DEFAULT_TOKENIZER_SAMPLE_BYTES, val_percent=DEFAULT_VAL_PERCENT, 
                    seed=DEFAULT_SEED, output_dir=DEFAULT_OUTPUT_DIR, cache_dir=DEFAULT_CACHE_DIR, 
                    tokenizer_path=DEFAULT_TOKENIZER_PATH, vocab_size=16_000,
                    *, revision=None, min_split_tokens=None, tokenizer_seed_path=None,
                    normalization=LEGACY_NORMALIZATION, write_documents=True, token_dtype="int32"):
    """ Prépare le dataset pour l'entraînement d'un modèle de langage.

    Args:
        split (str, optional): Nom du split à préparer. Defaults to DEFAULT_SPLIT.
        token_budget (int, optional): Budget de tokens. Defaults to DEFAULT_TOKEN_BUDGET.
        tokenizer_sample_bytes (int, optional): Nombre d'octets à utiliser pour l'échantillon du tokenizer. Defaults to DEFAULT_TOKENIZER_SAMPLE_BYTES.
        val_percent (int, optional): Pourcentage de données à utiliser pour la validation. Defaults to DEFAULT_VAL_PERCENT.
        seed (int, optional): Graine pour la génération aléatoire. Defaults to DEFAULT_SEED.
        output_dir (Path, optional): Répertoire de sortie. Defaults to DEFAULT_OUTPUT_DIR.
        cache_dir (Path, optional): Répertoire de cache. Defaults to DEFAULT_CACHE_DIR.
        tokenizer_path (Path, optional): Chemin vers le tokenizer. Defaults to DEFAULT_TOKENIZER_PATH.
        vocab_size (int, optional): Taille du vocabulaire. Defaults to 16_000.

    Raises:
        ValueError: val_percent doit être compris entre 0 et 99
        ValueError: Le split spécifié n'est pas disponible dans le dataset
    """
    if not 0 <= val_percent < 100:
        raise ValueError("--val-percent doit etre compris entre 0 et 99")
    if token_budget <= 0 or tokenizer_sample_bytes <= 0 or vocab_size < len(Tokenizer().special_tokens):
        raise ValueError("Budgets et taille de vocabulaire invalides")

    cache_dir.mkdir(parents=True, exist_ok=True)
    if not write_documents:
        required_bytes = token_budget * TOKEN_CACHE_DTYPES[token_dtype].itemsize
        existing_bytes = sum((cache_dir / f"{name}_tokens.bin").stat().st_size
                             for name in ("train", "val") if (cache_dir / f"{name}_tokens.bin").is_file())
        available_bytes = shutil.disk_usage(cache_dir).free + existing_bytes
        if available_bytes < required_bytes + tokenizer_sample_bytes:
            raise RuntimeError(
                f"Espace insuffisant pour {cache_dir}: {required_bytes / 10**9:.1f} Go pour les tokens "
                f"et de la marge pour le tokenizer, {available_bytes / 10**9:.1f} Go disponibles."
            )

    print(f"[prepare:1/6] verification des splits: {DATASET_NAME} / {DATASET_CONFIG}")
    try:
        available_splits = get_dataset_split_names(DATASET_NAME, DATASET_CONFIG, revision=revision)
    except Exception as exc:
        raise RuntimeError(f"Source Hugging Face inaccessible : {DATASET_NAME} ({revision or 'main'}). {exc}") from exc
    print(f"Splits disponibles pour {DATASET_CONFIG}: {available_splits}")
    if split not in available_splits:
        raise ValueError(f"Split '{split}' absent. Choisir parmi: {available_splits}")

    (cache_dir / PREPARATION_PENDING_NAME).write_text(
        "Preparation incomplete: tokenizer et caches en cours de remplacement.\n", encoding="utf-8"
    )
    if tokenizer_seed_path is not None and tokenizer_seed_path.is_file():
        tokenizer = Tokenizer.load(tokenizer_seed_path)
        if tokenizer.normalization != normalization:
            raise ValueError(f"Normalisation incompatible pour {tokenizer_seed_path}.")
        print(f"[prepare] reutilisation du tokenizer {tokenizer_seed_path}")
    else:
        sample_path = output_dir / "tokenizer_sample.jsonl"
        print(f"[prepare:2/6] echantillonnage du split '{split}' ({tokenizer_sample_bytes / 1024**2:.0f} MiB maximum)")
        sample_bytes = write_tokenizer_sample(split, seed, sample_path, tokenizer_sample_bytes, val_percent, revision)
        if sample_bytes == 0:
            raise ValueError("Echantillon tokenizer vide: aucune donnee exploitable")

        print(f"[prepare:3/6] echantillon termine: {sample_bytes / 1024**2:.1f} MiB dans {sample_path}")
        print(f"[prepare:4/6] entrainement BPE (vocabulaire cible: {vocab_size})")
        tokenizer = Tokenizer(normalization=normalization)
        tokenizer.train(
            (text for _, text in iter_jsonl(sample_path)),
            target_vocab_size=vocab_size,
            min_pair_freq=2,
            verbose=True,
        )

    if min_split_tokens is not None and set(tokenizer.get_token_to_id().values()) != set(range(vocab_size)):
        raise ValueError(f"Le tokenizer BPE n'a pas atteint les {vocab_size:,} tokens demandes.")
    tokenizer.save(tokenizer_path)
    print(f"[prepare:5/6] tokenizer sauvegarde: {tokenizer_path}")

    print(f"[prepare:6/6] collecte + encodage jusqu'a {token_budget:,} tokens")
    documents, train_tokens, val_tokens = write_jsonl_and_count(
        split, seed, output_dir if write_documents else None, cache_dir, token_budget, tokenizer, val_percent,
        revision=revision, min_split_tokens=min_split_tokens, encode=tokenizer.cached_encoder(), token_dtype=token_dtype,
    )
    print(f"Prepared {documents:,} documents; train={train_tokens:,} tokens, val={val_tokens:,} tokens.")


def main():
    args = parse_args()

    prepare_dataset(
        split=args.split,
        token_budget=args.token_budget,
        tokenizer_sample_bytes=args.tokenizer_sample_bytes,
        val_percent=args.val_percent,
        seed=args.seed,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        tokenizer_path=args.tokenizer_path,
        vocab_size=args.vocab_size,
        revision=args.revision
    )


if __name__ == "__main__":
    main()
