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

File name : tokenizer.py

description du script:
    Implémentation optimisée de Byte Pair Encoding (BPE) pour la tokenisation.
    Complexité :
    Naïve   : O(V x N)          N = nb total tokens dans corpus
    Optimisée: O(V x W x log P) W = nb mots uniques (W << N en général)

    Et oui une complexité en log ça c'est beau (⌐■_■)

    Usage :
        python tokenizer.py
        from tokenizer.tokenizer import Tokenizer
        tok = Tokenizer.load("tokenizer/token/bpe_model.json")
        tokens = tok.tokenize_text("votre texte à tokeniser ici")
"""

from __future__ import annotations

import heapq
import json
import hashlib
import os
import re
from array import array
from collections import defaultdict
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm

if __package__:
    from .normalization import LEGACY_NORMALIZATION, NORMALIZATIONS, normalize_text
else:
    from normalization import LEGACY_NORMALIZATION, NORMALIZATIONS, normalize_text

DEFAULT_MODEL_PATH = "tokenizer/token/bpe_model.json"
SPACE_TOKEN = "_"

DEFAULT_CORPUS_LIMIT = 1_000    #? défault value - ignore


class Tokenizer:
    """Tokeniseur BPE caractère -> sous-mots (implémentation optimisée)."""

    def __init__(self, end_of_word: str = "", *, normalization: str = LEGACY_NORMALIZATION):
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"Normalisation BPE inconnue : {normalization}")
        self.end_of_word = end_of_word
        self.normalization = normalization
        self.vocab: set[str] = set()
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}

        self.special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<|user|>", "<|assistant|>", "<|end|>"]
        self.vocab.update(self.special_tokens)

        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

    #* ------------------------------------------------------------------
    #*                  Découpage et normalisation
    #* ------------------------------------------------------------------

    def split_text(self, text: str) -> List[str]:
        """Découpe texte en mots + ponctuation, l'espace précédent restant
        collé au mot (" bonjour" -> un seul morceau).

        Args:
            text (str): Texte à découper.

        Returns:
            List[str]: Liste de morceaux (tokens bruts) avec espaces collés.
        """
        return re.findall(r"\s*\w+|\s*[^\w\s]|\s+", normalize_text(text, self.normalization), re.UNICODE)

    def normalize_token(self, token: str):
        """Remplace l'espace de tête par ▁ (style SentencePiece).

        Args:
            token (str): Morceau de texte brut (avec ou sans espace de tête).

        Returns:
            str: Morceau de texte normalisé.
        """
        if token.isspace():
            return SPACE_TOKEN
        if token[0].isspace():
            return SPACE_TOKEN + token.lstrip()
        return token

    #* ------------------------------------------------------------------
    #* Préparation corpus
    #* ------------------------------------------------------------------

    def prepare_word(self, word: str):
        """Convertit un mot en symboles caractères

        Args:
            word (str): Mot à convertir.

        Returns:
            List[str]: Liste des symboles caractères.
        """
        symbols = list(word)
        if self.end_of_word:
            symbols.append(self.end_of_word)
        return symbols

    def _build_word_freq(self, texts: Iterable[str], limit: int = 0, *, apply_merges: bool = False):
        """Construit un dictionnaire { séquence_symboles -> fréquence }.

        Au lieu de stocker chaque occurrence du mot "the" 10 000 fois, on stocke  ('t','h','e','</w>') -> 10000.

        Args:
            texts (Iterable[str]): Générateur ou liste de textes à traiter.
            limit (int, optional): Limite sur le nombre de textes à traiter. Defaults to 0.

        Returns:
            Dict[Tuple[str, ...], int]: Dictionnaire de fréquences des mots uniques.
        """
        word_freq: Dict[Tuple[str, ...], int] = defaultdict(int)
        split_word = lru_cache(maxsize=120_000)(self.tokenize_word) if apply_merges else self.prepare_word
        for i, text in enumerate(tqdm(texts, desc="Preparing corpus"), start=1):

            if limit and i > limit:
                break

            for token in self.split_text(text):
                token = self.normalize_token(token)
                key = tuple(split_word(token))
                word_freq[key] += 1
        return word_freq

    #* ------------------------------------------------------------------
    #*              Comptage de paires (helpers internes)
    #* ------------------------------------------------------------------

    @staticmethod
    def _pairs_in_word(word: Tuple[str, ...]):
        """Trouve toutes les paires de symboles adjacents dans un mot donné.

        Args:
            word (Tuple[str, ...]): Mot représenté comme une séquence de symboles.

        Returns:
            List[Tuple[str, str]]: Liste de paires de symboles adjacents.
        """
        return [(word[i], word[i + 1]) for i in range(len(word) - 1)]

    def _count_all_pairs(self, word_freq: Dict[Tuple[str, ...], int]):
        """Comptage initial complet.
        Comptage initial de toutes les paires de symboles dans le dictionnaire de fréquences des mots.

        Args:
            word_freq (Dict[Tuple[str, ...], int]): Dictionnaire de fréquences des mots uniques.

        Returns:
            Tuple[Dict[Tuple[str, str], int], Dict[Tuple[str, str], set]]: Dictionnaire des fréquences 
            des paires de symboles et dictionnaire des mots contenant chaque paire.
        """
        pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[str, str], set] = defaultdict(set)

        for word, freq in word_freq.items():
            for pair in self._pairs_in_word(word):
                pair_counts[pair] += freq
                pair_to_words[pair].add(word)

        return pair_counts, pair_to_words

    #* ------------------------------------------------------------------
    #*              Training (version optimisée)
    #* ------------------------------------------------------------------

    def train(self, texts: Iterable[str], target_vocab_size: int = 5000, min_pair_freq: int = 2, verbose: bool = False,
              corpus_limit: int = 0, *, extend_vocab: bool = False):
        """Apprend les fusions BPE.

        Args:
            texts (Iterable[str]): Générateur ou liste de textes à traiter.
            target_vocab_size (int, optional): Taille cible du vocabulaire. Defaults to 5000.
            min_pair_freq (int, optional): Fréquence minimale requise pour qu'une paire soit fusionnée. Defaults to 2.
            verbose (bool, optional): Activer les messages de débogage. Defaults to False.
            corpus_limit (int, optional): Limite sur le nombre de textes à utiliser. Defaults to 0.
        """
        previous_ids = dict(self.token_to_id) if extend_vocab else {}
        if extend_vocab and (not previous_ids or len(previous_ids) > target_vocab_size):
            raise ValueError("Extension BPE : charger un vocabulaire de taille inferieure ou egale a la cible.")
        # * 1. Construction du dictionnaire de fréquences *
        word_freq = self._build_word_freq(texts, limit=corpus_limit, apply_merges=extend_vocab)

        # * 2. Vocabulaire initial (caractères uniques) *
        self.vocab = set(self.special_tokens) | previous_ids.keys()
        for word in word_freq:
            self.vocab.update(word)
        if not extend_vocab:
            self.merges = []
            self.merge_ranks = {}

        # * 3. Comptage initial de toutes les paires *
        pair_counts, pair_to_words = self._count_all_pairs(word_freq)

        # * 4. Heap max (on stocke des tuples (-fréquence, paire)) *
        heap: List[Tuple[int, Tuple[str, str]]] = [(-cnt, pair) for pair, cnt in pair_counts.items()]
        heapq.heapify(heap)

        pbar = tqdm(total=target_vocab_size, initial=len(self.vocab), desc="Training BPE")

        while len(self.vocab) < target_vocab_size:

            # * Trouver la meilleure paire via le heap *
            best_pair: Optional[Tuple[str, str]] = None
            best_freq = 0

            while heap:
                neg_cnt, candidate = heapq.heappop(heap)
                if pair_counts.get(candidate, 0) == -neg_cnt and (not extend_vocab or candidate not in self.merge_ranks):
                    best_pair = candidate
                    best_freq = -neg_cnt
                    break

            if best_pair is None or best_freq < min_pair_freq:
                if verbose:
                    reason = (
                        "plus de paires"
                        if best_pair is None
                        else f"fréquence trop faible ({best_freq})"
                    )
                    print(f"\n[BPE] Arrêt : {reason}")
                break

            #* Fusionner 
            a, b = best_pair
            merged = a + b
            is_new_token = merged not in self.vocab
            self.vocab.add(merged)
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1
            if is_new_token:
                pbar.update(1)

            affected_words = list(pair_to_words.pop(best_pair, set()))

            for old_word in affected_words:
                freq = word_freq.get(old_word)
                if freq is None:
                    continue

                for pair in self._pairs_in_word(old_word):
                    cnt = pair_counts.get(pair, 0) - freq
                    if cnt <= 0:
                        pair_counts.pop(pair, None)
                        pair_to_words.pop(pair, None)
                    else:
                        pair_counts[pair] = cnt
                        pair_to_words[pair].discard(old_word)
                        #& Re-push avec le nouveau compte : l'ancienne entrée du
                        #& heap sera rejetée par la lazy deletion, sans ce push
                        #& la paire disparaissait définitivement du heap.
                        heapq.heappush(heap, (-cnt, pair))

                new_word_list: List[str] = []
                i = 0
                while i < len(old_word):
                    if (
                        i < len(old_word) - 1
                        and old_word[i] == a
                        and old_word[i + 1] == b
                    ):
                        new_word_list.append(merged)
                        i += 2
                    else:
                        new_word_list.append(old_word[i])
                        i += 1
                new_word = tuple(new_word_list)

                del word_freq[old_word]
                word_freq[new_word] = word_freq.get(new_word, 0) + freq

                for pair in self._pairs_in_word(new_word):
                    new_cnt = pair_counts.get(pair, 0) + freq
                    pair_counts[pair] = new_cnt
                    pair_to_words[pair].add(new_word)
                    heapq.heappush(heap, (-new_cnt, pair))

        pbar.close()

        # * Finalisation *
        self.token_to_id = previous_ids
        next_id = max(previous_ids.values(), default=-1) + 1
        for i, token in enumerate(sorted(self.vocab - previous_ids.keys()), start=next_id):
            self.token_to_id[token] = i
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}

    #* ------------------------------------------------------------------
    #* Tokenisation
    #* ------------------------------------------------------------------

    def _apply_merges(self, symbols: List[str]):
        """Applique les fusions BPE sur une séquence de symboles.

        Args:
            symbols (List[str]): Liste de symboles à fusionner. => ["t", "h", "e", "</w>"]

        Returns:
            List[str]: Liste de tokens fusionnés. => ["the", "</w>"]
        """
        merge_ranks = self.merge_ranks  #& référence locale (évite self. lookup)

        while len(symbols) >= 2:
            best_rank = -1  #& -1 = "rien trouvé"
            best_idx  = -1

            #& Scan unique : on cherche la paire de plus bas rang (= priorité max)
            for i in range(len(symbols) - 1):
                rank = merge_ranks.get((symbols[i], symbols[i + 1]))
                if rank is not None and (best_rank == -1 or rank < best_rank):
                    best_rank = rank
                    best_idx  = i

            if best_idx == -1:  #& plus aucune paire connue
                break

            #& Fusion : on reconstruit symbols autour de best_idx
            #& (une seule nouvelle liste, pas de liste 'pairs' intermédiaire)
            merged = symbols[best_idx] + symbols[best_idx + 1]
            symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2:]

        return symbols

    def tokenize_word(self, word: str, strip_eow: bool = False) -> List[str]:
        """
        Tokenise un mot donné en appliquant les merges appris.

        Args:
            word     : Le mot à tokeniser.
            strip_eow: Si True, retire le marqueur de fin de mot des tokens.
                       (!) uniquement pour l'affichage : les tokens obtenus
                       ne sont plus dans le vocabulaire (-> <UNK> à l'encodage).

        Returns:
            Liste de tokens.
        """
        symbols = self.prepare_word(word)
        tokens = self._apply_merges(symbols)
        if strip_eow:
            if self.end_of_word:
                tokens = [
                    t.replace(self.end_of_word, "")
                    for t in tokens
                    if t != self.end_of_word
                ]
        return tokens

    def tokenize_text(self, text: str, strip_eow: bool = False):
        """ Tokenise un texte complet en appliquant les merges appris.

        Args:
            text (str): Texte à tokeniser.
            strip_eow (bool, optional): Si True, retire le marqueur de fin de mot des tokens. Defaults to False.

        Returns:
            List[str]: Liste de tokens BPE.
        """
        output: List[str] = []
        for token in self.split_text(text):
            token = self.normalize_token(token)
            output.extend(self.tokenize_word(token, strip_eow=strip_eow))
        return output

    #* ------------------------------------------------------------------
    #*                          Sérialisation
    #* ------------------------------------------------------------------

    def save(self, path = DEFAULT_MODEL_PATH):
        """Sauve le modèle BPE dans un fichier JSON.

        Args:
            path (str, optional): Chemin du fichier JSON dans lequel sauvegarder le modèle. Defaults to DEFAULT_MODEL_PATH.
        """
        os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
        data = {
            "end_of_word": self.end_of_word,
            "normalization": self.normalization,
            "vocab": sorted(self.vocab),
            "merges": [[a, b] for a, b in self.merges],
            "token_to_id": self.token_to_id
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path = DEFAULT_MODEL_PATH):
        """ Charge un modèle BPE depuis un fichier JSON.

        Args:
            path (str, optional): Chemin du fichier JSON à partir duquel charger le modèle. Defaults to DEFAULT_MODEL_PATH.

        Raises:
            ValueError: Si le fichier JSON est mal formé ou ne contient pas les clés attendues.
            ValueError: Si le tokenizer chargé ne contient pas de token <UNK> ou a des IDs dupliqués/négatifs.

        Returns:
            Tokenizer: Instance du tokenizer BPE chargé depuis le fichier JSON.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tok = cls(end_of_word=data.get("end_of_word", "</w>"),
                  normalization=data.get("normalization", LEGACY_NORMALIZATION))
        tok.vocab = set(data.get("vocab", []))
        tok.vocab.update(tok.special_tokens)
        tok.merges = [tuple(x) for x in data.get("merges", [])]
        tok.merge_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        loaded = data.get("token_to_id")

        if loaded:
            tok.token_to_id = {str(t): int(i) for t, i in loaded.items()}
        else:
            tok.token_to_id = {t: i for i, t in enumerate(sorted(tok.vocab))}

        tok.id_to_token = {i: t for t, i in tok.token_to_id.items()}
        if len(tok.id_to_token) != len(tok.token_to_id) or any(i < 0 for i in tok.id_to_token):
            raise ValueError("IDs du tokenizer dupliques ou negatifs")
        if "<UNK>" not in tok.token_to_id:
            raise ValueError("Tokenizer sans token <UNK>")
        
        tok.vocab = set(tok.token_to_id)    #& Reconstruction du vocab
        return tok

    def fingerprint(self, vocab_size = None):
        """ Calcule un hash SHA256 du tokenizer, incluant le vocabulaire et les merges.

        Args:
            vocab_size (int, optional): Taille du vocabulaire à inclure dans le hash. Defaults to None.

        Returns:
            str: Hash SHA256 du tokenizer.
        """
        mapping = {t: i for t, i in self.token_to_id.items() if vocab_size is None or i < vocab_size}
        payload = {"normalization": self.normalization, "space_token": SPACE_TOKEN,
                   "end_of_word": self.end_of_word, "merges": self.merges, "token_to_id": mapping}
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    #* ------------------------------------------------------------------
    #*                          Encoding
    #* ------------------------------------------------------------------

    def encode(self, text: str) -> List[int]:
        tokens = self.tokenize_text(text)
        unk_id = self.token_to_id["<UNK>"]
        return [self.token_to_id.get(t, unk_id) for t in tokens]

    def cached_encoder(self, max_words = 120_000):
        """Retourne le même encodeur avec un cache de mots pour les corpus en streaming."""
        token_to_id = self.token_to_id
        unk_id = token_to_id["<UNK>"]

        @lru_cache(maxsize=max_words)
        def encode_word(raw):
            return tuple(token_to_id.get(token, unk_id) for token in self.tokenize_word(self.normalize_token(raw)))

        def encode(text):
            ids = []
            for raw in self.split_text(text):
                ids.extend(encode_word(raw))
            return ids

        return encode

    def encode_corpus(self, corpus_path: str, limit: int = 0) -> array:
        """ Encode un corpus complet en une séquence d'ids de tokens.

        Args:
            corpus_path (str): Chemin vers le fichier JSONL contenant le corpus.
            limit (int, optional): Limite de lignes JSONL à encoder (0 = illimitée).

        Returns:
            array: Tableau d'ids de tokens encodés.
        """
        json_loads = json.loads
        encode = self.cached_encoder()
        buf = array("i")

        with open(corpus_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(tqdm(f, desc="Encoding corpus"), start=1):
                if limit and i > limit:
                    break
                line = line.strip()
                if not line:
                    continue
                text = json_loads(line).get("text", "")
                if not text:
                    continue
                buf.extend(encode(text))

        return buf

    #* ------------------------------------------------------------------
    #*                          Accesseurs
    #* ------------------------------------------------------------------

    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> set[str]:
        return self.vocab

    def get_token_to_id(self) -> Dict[str, int]:
        return self.token_to_id

    def get_id_to_token(self) -> Dict[int, str]:
        return self.id_to_token
