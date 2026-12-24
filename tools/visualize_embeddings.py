"""
████████████   ██ ██████              ██                            ████      ██
██        ██ ████     ████            ███                          ██ ███     ██
██        ██████        ███ ██████████████████ ████████           ███  ███    ██
███████████████         ███ ██        ███      ██                ██     ███   ██
██          ███         ███ ██        ███      ██     █████████ ████████████  ██
██           █████   █████  ██        ████     ██              ███        ███ ██
██             █████████    ██         ███████ ██             ███          ██ ██

auteur : @ChatGPT (LLM)

File name : visualize_embeddings.py

Visualisation des embeddings de la base avec son tokenizer BPE.

Exemples :
    python visualize_embeddings.py
    python visualize_embeddings.py --method umap --dims 2
    python visualize_embeddings.py --method pca --dims 3

Dépendances :
    pip install torch numpy scikit-learn plotly
Pour UMAP :
    pip install umap-learn
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import plotly.graph_objects as go
from sklearn.decomposition import PCA


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRETRAINING_ROOT = PROJECT_ROOT / "artifacts/pretraining_fr"


def parse_args():
    parser = argparse.ArgumentParser(description="Visualise les embeddings des tokens.")
    parser.add_argument(
        "--checkpoint",
        default=str(PRETRAINING_ROOT / "models/gpt_final_state.pt"),
                        help="Chemin du checkpoint PyTorch.")
    parser.add_argument(
        "--tokenizer",
                        help="Chemin du tokenizer BPE JSON.")
    parser.add_argument("--method", choices=["pca", "umap"], default="pca",
                        help="Méthode de réduction de dimension (défaut : PCA).")
    parser.add_argument("--dims", type=int, choices=[2, 3], default=2,
                        help="Projection en 2D ou en 3D.")
    parser.add_argument("--max-points", type=int,
                        help="Limite d'affichage (défaut : 2000 en 2D, 1000 en 3D ; 0 = tous).")
    parser.add_argument("--output", default=None,
                        help="Fichier HTML de sortie.")
    args = parser.parse_args()
    if args.max_points is None:
        args.max_points = 2000 if args.dims == 2 else 1000
    if args.max_points < 0:
        parser.error("--max-points doit être positif ou nul")
    return args


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).resolve()
    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
    elif checkpoint_path.is_relative_to(PRETRAINING_ROOT.resolve()):
        tokenizer_path = PRETRAINING_ROOT / "tokenizer/bpe_model.json"
    else:
        tokenizer_path = PROJECT_ROOT / "tokenizer/token/bpe_model.json"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer introuvable : {tokenizer_path}")

    print(f"Chargement du checkpoint : {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    key = "embedding.token_emb.weight"
    if key not in state:
        raise KeyError(
            f"Clé '{key}' absente. Clés disponibles : {list(state.keys())[:15]}"
        )

    embeddings = state[key].detach().float().cpu().numpy()
    if checkpoint.get("tokenizer_fingerprint"):
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from tokenizer.tokenizer import Tokenizer
        if Tokenizer.load(tokenizer_path).fingerprint(vocab_size=embeddings.shape[0]) != checkpoint["tokenizer_fingerprint"]:
            raise ValueError("Tokenizer incompatible avec les embeddings sauvegardes")

    print(f"Chargement du tokenizer : {tokenizer_path}")
    with tokenizer_path.open("r", encoding="utf-8") as f:
        tokenizer = json.load(f)

    token_to_id = tokenizer.get("token_to_id")
    if isinstance(token_to_id, dict):
        tokens = [""] * embeddings.shape[0]
        for token, token_id in token_to_id.items():
            if isinstance(token_id, int) and 0 <= token_id < len(tokens):
                tokens[token_id] = token
        for i, token in enumerate(tokens):
            if not token:
                tokens[i] = f"<token_id_{i}>"
    else:
        vocab = tokenizer.get("vocab", [])
        if len(vocab) != embeddings.shape[0]:
            raise ValueError(
                "Le tokenizer ne contient pas de token_to_id exploitable "
                "et la taille de vocab ne correspond pas aux embeddings."
            )
        tokens = vocab

    if len(tokens) != embeddings.shape[0]:
        raise ValueError(
            f"Incompatibilité : {len(tokens)} tokens pour "
            f"{embeddings.shape[0]} vecteurs."
        )

    n = min(args.max_points or len(tokens), len(tokens))
    if n < args.dims:
        raise ValueError("Nombre de points insuffisant pour la dimension de projection demandee")

    X = embeddings[:n]
    labels = tokens[:n]

    print(f"Embeddings : {embeddings.shape}; tokens visualisés : {n}")
    print(f"Réduction en {args.dims}D avec {args.method.upper()}...")

    if args.method == "pca":
        reducer = PCA(n_components=args.dims, random_state=42)
        coords = reducer.fit_transform(X)
        explained = float(reducer.explained_variance_ratio_.sum() * 100)
        print(f"Variance expliquée par les {args.dims} axes : {explained:.2f}%")
        title = f"Embeddings des tokens — PCA {args.dims}D ({n} tokens)"
    else:
        try:
            import umap
        except ImportError as exc:
            raise SystemExit(
                "UMAP n'est pas installé. Lance : pip install umap-learn"
            ) from exc
        reducer = umap.UMAP(
            n_components=args.dims,
            n_neighbors=15,
            min_dist=0.1,
            metric="cosine",
            random_state=42,
        )
        coords = reducer.fit_transform(X)
        title = f"Embeddings des tokens — UMAP {args.dims}D ({n} tokens)"

    output = args.output or f"embeddings_{args.method}_{args.dims}d.html"

    if args.dims == 2:
        trace_class = go.Scatter if n <= 2000 else go.Scattergl
        fig = go.Figure(
            data=trace_class(
                x=coords[:, 0],
                y=coords[:, 1],
                mode="markers",
                text=labels,
                customdata=np.arange(n),
                marker=dict(size=5, opacity=0.7),
                hovertemplate=(
                    "<b>Token :</b> %{text}<br>"
                    "<b>ID :</b> %{customdata}<br>"
                    "X : %{x:.3f}<br>Y : %{y:.3f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(xaxis_title="Dimension 1", yaxis_title="Dimension 2")
    else:
        fig = go.Figure(
            data=go.Scatter3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                mode="markers",
                text=labels,
                customdata=np.arange(n),
                marker=dict(size=3, opacity=0.75),
                hovertemplate=(
                    "<b>Token :</b> %{text}<br>"
                    "<b>ID :</b> %{customdata}<br>"
                    "X : %{x:.3f}<br>Y : %{y:.3f}<br>Z : %{z:.3f}"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            scene=dict(
                xaxis_title="Dimension 1",
                yaxis_title="Dimension 2",
                zaxis_title="Dimension 3",
            )
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        hovermode="closest",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    interaction = (PROJECT_ROOT / "docs/embedding-interaction.js").read_text(encoding="utf-8")
    selection = """
const embeddingChart = document.getElementById('{plot_id}');
const selectionStatus = document.createElement('p');
selectionStatus.setAttribute('role', 'status');
selectionStatus.textContent = 'Clique sur un point pour afficher son token.';
embeddingChart.before(selectionStatus);
bindEmbeddingSelection(embeddingChart, DIMENSIONS, (index, token) => {
  selectionStatus.textContent = 'Token sélectionné : ' + token + ' (#' + index + ')';
});
""".replace("DIMENSIONS", str(args.dims))
    fig.write_html(output, include_plotlyjs=True, post_script=interaction + selection)
    print(f"Terminé ! Ouvre ce fichier dans ton navigateur : {Path(output).resolve()}")


if __name__ == "__main__":
    main()
