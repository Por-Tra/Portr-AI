"""Génération locale avec les poids d'inférence de Portr-AI 200M."""

import argparse
import os
from pathlib import Path
import sys

import torch

from inference.generate import generate_from_prompt, load_model_from_final_state
from tokenizer.tokenizer import Tokenizer


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def choose_model() -> str:
    print("1. Modèle de base (continuer un texte)")
    print("2. Modèle SFT (répondre à une consigne)")
    while True:
        choice = input("Modèle [1/2, Entrée = SFT] > ").strip()
        if choice in {"", "2"}:
            return "sft"
        if choice == "1":
            return "base"
        print("Choisis 1 ou 2.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "sft"), help="SFT par défaut avec --prompt.")
    parser.add_argument("--prompt", help="Texte à continuer ou question à poser.")
    parser.add_argument("--max-tokens", type=int, default=128, help="Nombre maximal de nouveaux tokens.")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens doit être positif")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt doit contenir du texte")

    try:
        choice = args.model or ("sft" if args.prompt is not None else choose_model())
        checkpoint = WEIGHTS_DIR / f"{choice}.pt"
        tokenizer_path = WEIGHTS_DIR / "bpe_model.json"
        for path in (checkpoint, tokenizer_path):
            if not path.is_file():
                raise FileNotFoundError(f"Fichier absent : {path}. Extrais l'archive complète avant de lancer.")

        print(f"Chargement du modèle {choice} sur CPU…", flush=True)
        torch.set_num_threads(min(os.cpu_count() or 1, 8))
        tokenizer = Tokenizer.load(tokenizer_path)
        model = load_model_from_final_state(checkpoint, tokenizer)[0]

        use_sft = choice == "sft"
        label = "Consigne" if use_sft else "Début du texte"
        if args.prompt is None:
            print("Tape :quit pour quitter.")
        while True:
            prompt = args.prompt if args.prompt is not None else input(f"{label} > ").strip()
            if args.prompt is None and prompt == ":quit":
                return 0
            if not prompt:
                continue
            _, text = generate_from_prompt(
                model, tokenizer, prompt, max_new_tokens=args.max_tokens,
                temperature=0.0 if use_sft else 0.9, top_k=20,
                use_sft_template=use_sft, no_repeat_ngram_size=4,
            )
            print(text or "[Fin de génération]", flush=True)
            if args.prompt is not None:
                return 0
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
