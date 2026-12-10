<div align="center">

![Portr-AI logo](asset/logo.png)

# Portr-AI

**A French GPT-style language model, built from scratch**

Every component implemented by hand, from raw corpus to text generation.

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-GPT_Transformer-7952B3?style=flat-square)
![Corpus](https://img.shields.io/badge/Corpus-French-blue?style=flat-square)
![Status](https://img.shields.io/badge/Status-In_development-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

[English](#english) | [Français](#francais)

</div>

---

<a id="english"></a>

## Overview

**Portr-AI** is an autoregressive, GPT-style language model for French, written from scratch in Python and PyTorch. It uses no pretrained weights and no high-level model library.

The goal is educational and technical: implement every building block of a Transformer language model, from BPE tokenization to GPU training and text generation.

- Complete pipeline: data collection, cleaning, tokenization, training, inference
- Custom BPE tokenizer, optimized with a max-heap
- Decoder-only Transformer with Flash Attention and KV cache
- Resumable training with mixed precision and asynchronous checkpoints

The data sources, tokenizer and quality filters are configured for French. The pipeline can be adapted to another language by changing the data sources and the tokenizer settings.



**Contents:** [Pipeline](#pipeline) · [Model architecture](#model-architecture) · [Installation](#installation) · [Usage](#usage) · [Configuration](#configuration) · [Technical optimizations](#technical-optimizations) · [Project structure](#project-structure) · [Roadmap](#roadmap) · [References](#references)

---

## Pipeline

```mermaid
flowchart LR
    A["Hugging Face<br/>Fineweb2-HQ, novels, Wikipedia"] --> B["Cleaning<br/>document split, EOS"]
    B --> C["Tokenization<br/>BPE from scratch"]
    C --> D["Training<br/>AdamW, AMP, checkpoints"]
    D --> E["Inference<br/>KV cache, top-k sampling"]
```

| Stage | What it does | Output |
|---|---|---|
| Data preparation | Combines the French base and deduplicated supplements, then encodes with the BPE and document EOS | `train.jsonl`, `val.jsonl`, `*.bin` |
| Tokenization | BPE model trained only on the tokenizer sample | `bpe_model.json` |
| Training | Next-token prediction on sliding windows | checkpoints, final model |
| Inference | Autoregressive generation with KV cache | generated text |

---

## Model architecture

```mermaid
flowchart TB
    T["Input tokens<br/>[batch, seq_length]"] --> E["Token + position embedding<br/>dropout"]
    E --> B
    subgraph B["Transformer block, repeated N times"]
        direction TB
        N1["Pre-LayerNorm"] --> A["Causal multi-head attention<br/>Flash Attention, KV cache<br/>+ residual"]
        A --> N2["Pre-LayerNorm"] --> M["MLP with GELU<br/>+ residual"]
    end
    B --> F["Final LayerNorm"]
    F --> O["Output projection<br/>tied with token embedding"]
    O --> L["Logits<br/>[batch, seq_length, vocab_size]"]
```

- Decoder-only GPT with causal self-attention and pre-LayerNorm blocks
- Output head weight-tied to the token embedding
- Flash Attention through `scaled_dot_product_attention`, and a KV cache at decode time
- GPT-2 style scaled initialization

Model sizes are listed in [Configuration](#configuration).

---

## Installation

**Requirements:** Python 3.10+, CUDA (optional but strongly recommended for training), about 6 GB of RAM at minimum and 16 GB or more recommended.

```bash
git clone https://github.com/Por-tra/Portr-AI.git
cd Portr-AI
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

For GPU training, install PyTorch with the official command matching your CUDA version, for example CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

The current pipeline reads the Hugging Face datasets. It does not invoke a PDF,
Wikipedia ZIM or legacy web crawler.

---

## Usage

### 1. Data preparation

```bash
python main.py
```

Menu option **2** builds the BPE vocabulary and encodes the French training
and validation JSONL files configured in `main.py`. Each document ends with
`<EOS>`. The tokenizer normalizes text to NFC and keeps Latin, Greek, and
shared characters such as punctuation, digits and mathematical symbols.
It applies the same normalization when encoding prompts. The tokenizer,
caches, checkpoints, and model outputs are stored under `artifacts/pretraining_fr/`.

The base is Luciole Fineweb2-HQ. Option **2** adds French novels from Project
Gutenberg and French Wikipedia articles from pinned Hugging Face revisions.
See [data licenses and credits](#licences-et-attributions-des-donnees). The standalone
`prepare_data.py` command can collect another French corpus from Hugging Face.
Use its output, cache, and tokenizer path arguments when writing a separate corpus.

### 2. Training

```bash
python main.py
```

The manager exposes preparation, training and inference as separate actions:
`1` status, `2` prepare pretraining, `3` resume base training, `4` fresh base,
`5` prepare SFT, `6` resume SFT, `7` base inference, `8` SFT inference,
`9` full base pipeline, `10` fresh SFT in an isolated run directory.
Choose **4** when the data are prepared and you want to start a new run.

The local 200M base and selected SFT share `artifacts/pretraining_fr/`.
Copy that directory to transfer the weights, tokenizer, prepared data and training
reports. Option **5** reads `sft/source.jsonl` in that directory. Set
`PORTR_SFT_SOURCE` to select another JSONL. The previous location under
`artifacts/sft/hf_training/20261117/ctx512/` is still recognized.
[Model files and SHA-256 checksums](docs/model-200m.json).

The [Windows release](https://github.com/Por-Tra/Portr-AI/releases/tag/v1.1.1)
includes both models, the tokenizer and a double-click launcher for offline inference.
See the [training data licenses and credits](LICENCES-DONNEES.md).

A compatible checkpoint is required to resume. Completed or incompatible runs
are rejected explicitly. New checkpoints record the training contract, tokenizer
fingerprint and CPU/CUDA RNG state. Training gradients and logged loss are weighted
by supervised token counts across accumulated micro-batches. Metrics are CSV files
under `artifacts/`; `tools/analyze_benchmark.py` creates the plots and report.
Train loss includes regularization and mandatory UL; perplexity comes from validation CE.
Pretraining saves a resume checkpoint every 200 optimizer steps. A fixed set of
windows spread across validation selects the best model. The complete validation
split is evaluated once at the end on that model.

<p align="center">
  <img src="asset/grad_norm.png" width="48%" alt="Norme des gradients"/>
  <img src="asset/loss.png" width="48%" alt="Courbes d'entraînement, graphique 2"/>
  <img src="asset/LR.png" width="48%" alt="Learning Rate"/>
</p>

### 3. Inference

Use menu action `7` or `8` for inference. In action `9`, setting
`INFERENCE_ONLY_FROM_FINAL_MODEL = True` skips data preparation and training.
Inference loads trained embeddings without adding random vocabulary rows.
An interactive reprompt mode lets you test independent prompts; it does not retain conversation history:

```
[main] reprompt mode active
prompt> Tell me a story
[reprompt] tokens: 52
[reprompt] text: Tell me a story about an old castle...

prompt> :quit
```

---

## Configuration

The training and data settings are defined as global variables in `main.py`. Warmup is computed at runtime as `WARMUP_RATIO` of the total number of optimizer steps.

**Model**

| Parameter | Default | Description |
|---|---|---|
| `VOCAB_SIZE` | 32 000 | BPE vocabulary size |
| `EMBEDDING_DIM` | 896 | Embedding dimension |
| `NUM_HEADS` | 14 | Attention heads |
| `NUM_BLOCKS` | 18 | Transformer blocks |
| `SEQ_LENGTH` | 1 024 | Context length |
| `dropout` | 0.1 | Dropout rate |
| Total parameters | 203,064,064 | Current tied-embedding configuration |

**Training**

| Parameter | Default | Description |
|---|---|---|
| `BATCH_SIZE_CUDA` / `BATCH_SIZE_CPU` | 2 / 1 | Batch size per micro-step |
| `GRAD_ACCUM_STEPS_CUDA` / `GRAD_ACCUM_STEPS_CPU` | 16 / 32 | 32 sequences per full optimizer step |
| `LEARNING_RATE` | 3e-4 | Peak learning rate (cosine decay) |
| `WEIGHT_DECAY` | 0.1 | AdamW, applied to 2D weights only |
| `EPOCHS` | 1 | Number of epochs |
| `WARMUP_RATIO` | 0.02 | Linear warmup, 2% of optimizer steps |
| `LABEL_SMOOTHING` | 0.1 | Reduces overconfidence |
| `Z_LOSS_WEIGHT` | 1e-4 | Logit stabilization |
| `USE_AMP` | True | BF16 on supported CUDA GPUs, FP16 fallback |
| `CHECKPOINT_EVERY_STEPS` | 200 | Asynchronous checkpoint frequency, in optimizer steps |
| `RESUME_FROM_CHECKPOINT` | True | Resume from the last checkpoint |

**Mandatory repetition unlikelihood during training**

The training objective adds `alpha * -log(1 - p(negative_token))` for tokens
that would complete a previously seen n-gram in the supervised history. This is
a selective token-level adaptation of [Welleck et al., 2019](https://arxiv.org/abs/1908.04319),
not an inference repetition penalty or sampled sequence-level training.
The correct next token is always excluded from negatives, including valid repeats.
Masked prompts, padding and special tokens reset the history; document and answer
boundaries are therefore respected by the standard pipeline.

In `main.py`, `UNLIKELIHOOD_WEIGHT` for pretraining and
`SFT_UNLIKELIHOOD_WEIGHT` for SFT both default to `0.1`. The penalty is always
enabled: zero, negative, nonnumeric and nonfinite weights are rejected. Its
strength remains adjustable, strictly above zero. `0.1` is a modest initial
experimental coefficient, not a validated optimum on Portr-AI. Shared settings are
`UNLIKELIHOOD_NGRAM_SIZE=4` **BPE tokens**, and `UNLIKELIHOOD_WINDOW=64`
previous completion positions. Direct training API callers use the corresponding
`TrainConfig`/`SFTConfig` fields and must supply special/boundary IDs through
`unlikelihood_exclude_token_ids`; labels use `-100` for ignored positions.

Validation uses pure cross-entropy, without this penalty. New checkpoints record
the settings and reject a resume with a different objective. Legacy checkpoints
without those settings, and checkpoints with zero weight, cannot resume training
silently; their weights can still initialize a new SFT run (menu option 10).
Use separate configured output directories for
a new pretraining run. No actual Portr-AI model has been retrained with this feature.
It adds compute, does not detect semantic filler, and cannot guarantee removal of
repetition or preservation of every legitimate alternative. Compare generations
and validation CE on otherwise matched runs. Details: [pipeline review](docs/REVUE_PIPELINE.md).
Run the feature tests with `python -B -m unittest discover -s training/tests -v`.
Synthetic microbenchmark on an RTX 4060 Laptop, bf16, batch 8: about 15–16% extra
forward/loss/backward time for pretraining and 22–26% for SFT in the tested cases.
These are not full training-run estimates; setup and limitations are in the linked details.

**Inference**

| Parameter | Default | Description |
|---|---|---|
| `INFERENCE_ONLY_FROM_FINAL_MODEL` | False | Skip training and load the final model |
| `INFER_PROMPT` | custom | Starting prompt |
| `INFER_MAX_NEW_TOKENS` | 512 | Maximum generated tokens |
| `INFER_TEMPERATURE` | 0.9 | Sampling temperature |
| `INFER_TOP_K` | 20 | Top-k sampling |
| `INFER_NO_REPEAT_NGRAM_SIZE` | 4 | Block repeated token n-grams and runs of more than three identical `.`, `!` or `?` tokens in base and SFT decoding |

**Corpus collection** (`prepare_data.py`)

| Option | Value | Description |
|---|---|---|
| `--split` | `fr` | Split checked against the configuration's available splits |
| `--token-budget` | 500M | Approximate maximum number of encoded tokens |
| `--tokenizer-sample-bytes` | 300 MiB | Raw sample used to train the BPE |
| `--val-percent` | 1 | Hash bucket percentage reserved for validation |

---

## Technical optimizations

| Area | Technique | Benefit |
|---|---|---|
| BPE tokenizer | Incremental pair counting, max-heap with lazy deletion, word-to-ids cache | Fast training and encoding without the naive O(N x V) pair count |
| Attention | Flash Attention (`sdpa`), KV cache, `is_causal` disabled during decode | 2-4x less VRAM, no recomputation of past tokens |
| Training | Mixed precision with `GradScaler`, gradient accumulation, fused AdamW with decay/no-decay groups, cosine schedule with warmup | Stable training and a large effective batch on limited VRAM |
| I/O | Asynchronous checkpoints in a joined thread, explicit write errors | CPU snapshots plus background disk writes |
| Data | Lightweight filtering, document-hash validation split, EOS-separated streaming encoding, memory-mapped binary cache (`int32`) | Corpus never fully loaded in RAM |

The `is_causal` flag must be `False` during decode (when `past_kv is not None`), otherwise the whole KV cache is masked out and ignored.

---

## Project structure

```
Portr-AI/
├── main.py                  # Pipeline entry point and configuration
├── data/                    # JSONL samples and PyTorch dataset windows
├── tokenizer/               # BPE from scratch and saved model
├── model/                   # Embedding, attention, transformer block, GPT model
├── training/                # Training loop, loss, optimizer
├── inference/               # Text generation with KV cache
├── artifacts/               # Checkpoints, final model, binary token cache
├── asset/                   # README images
└── prepare_data.py          # Fineweb2-HQ streaming, tokenizer, and encoding
```

---

## Roadmap

- [x] BPE tokenizer from scratch (heap-optimized)
- [x] Data pipeline: Hugging Face streaming, cleaning, document splits and EOS
- [ ] Local near-deduplication and semantic contamination audit
- [x] GPT model: embeddings, attention with KV cache, Transformer blocks
- [x] Training loop: mixed precision, gradient accumulation, async checkpoints
- [x] Text generation: top-k, temperature, reprompt mode
- [ ] Evaluation: perplexity curves, BLEU, human evaluation
- [ ] Complete pretraining of the 203M-parameter model
- [ ] Advanced optimizations: Flash Attention v2, gradient checkpointing, extended KV cache

---

## References

**Foundational papers**

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al.
- [Language Models are Unsupervised Multitask Learners](https://openai.com/research/better-language-models) — GPT-2 paper
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar

**BPE tokenization**

- [BPE from Scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) — Sebastian Raschka
- [BPE explained (video)](https://youtu.be/VrZTHO1E76w)

---

## Author and license

**Lucas** — personal project to learn and implement a French-language LLM from scratch. Released under the MIT License.

<br/>

---

<a id="francais"></a>

<div align="center">

<h1>Version française</h1>

**Un modèle de langage de type GPT en français, construit from scratch**

Chaque composant est implémenté à la main, du corpus brut à la génération de texte.

[English](#english) | [Français](#francais)

</div>

---

## Présentation

**Portr-AI** est un modèle de langage auto-régressif de type GPT pour le français, écrit from scratch en Python et PyTorch. Il n'utilise ni poids pré-entraînés, ni bibliothèque de modèles de haut niveau.

L'objectif est pédagogique et technique : implémenter chaque brique d'un modèle de langage Transformer, de la tokenisation BPE à l'entraînement sur GPU et à la génération de texte.

- Pipeline complet : collecte, nettoyage, tokenisation, entraînement, inférence
- Tokenizer BPE maison, optimisé avec un max-heap
- Transformer decoder-only avec Flash Attention et KV cache
- Entraînement reprenable, en précision mixte, avec checkpoints asynchrones

Les sources de données, le tokenizer et les filtres de qualité sont configurés pour le français. Le pipeline peut être adapté à une autre langue en modifiant les sources de données et les paramètres du tokenizer.



**Sommaire :** [Chaîne de traitement](#chaîne-de-traitement) · [Architecture du modèle](#architecture-du-modèle) · [Prérequis et installation](#prérequis-et-installation) · [Utilisation](#utilisation) · [Paramètres](#paramètres) · [Optimisations techniques](#optimisations-techniques) · [Structure du projet](#structure-du-projet) · [Feuille de route](#feuille-de-route) · [Références](#références)

---

## Chaîne de traitement

```mermaid
flowchart LR
    A["Préparation<br/>Fineweb2-HQ, romans, Wikipédia"] --> B["Tokenisation<br/>BPE sur échantillon"]
    B --> C["Encodage<br/>EOS + cache int32"]
    C --> D["Entraînement<br/>AdamW, AMP, checkpoints"]
    D --> E["Inférence<br/>KV cache, échantillonnage top-k"]
```

| Étape | Rôle | Sortie |
|---|---|---|
| Préparation | Filtre légèrement et sépare train/validation par hash de `id` | `train.jsonl`, `val.jsonl` |
| Tokenisation | Entraîne le modèle BPE sur un échantillon limité | `bpe_model.json` |
| Encodage | Encode en streaming avec `<EOS>` entre les documents | `train_tokens.bin`, `val_tokens.bin` |
| Entraînement | Prédiction du token suivant sur fenêtres glissantes | checkpoints, modèle final |
| Inférence | Génération auto-régressive avec KV cache | texte généré |

---

## Architecture du modèle

```mermaid
flowchart TB
    T["Tokens en entrée<br/>[batch, seq_length]"] --> E["Embedding de tokens + positions<br/>dropout"]
    E --> B
    subgraph B["Bloc Transformer, répété N fois"]
        direction TB
        N1["Pre-LayerNorm"] --> A["Attention multi-têtes causale<br/>Flash Attention, KV cache<br/>+ résiduel"]
        A --> N2["Pre-LayerNorm"] --> M["MLP avec GELU<br/>+ résiduel"]
    end
    B --> F["LayerNorm finale"]
    F --> O["Projection de sortie<br/>liée à l'embedding de tokens"]
    O --> L["Logits<br/>[batch, seq_length, vocab_size]"]
```

- GPT decoder-only avec auto-attention causale et blocs en pre-LayerNorm
- Tête de sortie partageant ses poids avec l'embedding de tokens
- Flash Attention via `scaled_dot_product_attention`, et KV cache au décodage
- Initialisation mise à l'échelle, comme GPT-2

Les tailles du modèle sont indiquées dans [Paramètres](#paramètres).

---

## Prérequis et installation

**Prérequis :** Python 3.10+, CUDA (optionnel mais fortement recommandé pour l'entraînement), environ 6 Go de RAM au minimum et 16 Go ou plus recommandés.

```bash
git clone https://github.com/Por-tra/Portr-AI.git
cd Portr-AI
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Linux/macOS
pip install -r requirements.txt
```

Pour l'entraînement sur GPU, installer PyTorch avec la commande officielle correspondant à votre version de CUDA, par exemple CUDA 12.1 :

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## Utilisation

### 1. Préparation des données

```bash
python main.py
```

L'option **2** encode les fichiers français `data/datasets/train.jsonl` et
`data/datasets/val.jsonl` avec le BPE de **32 000 IDs** et ajoute un `<EOS>`
à chaque document encodé. Le tokenizer applique une normalisation NFC et
conserve les écritures latine et grecque ainsi que les caractères partagés,
comme la ponctuation, les chiffres et les symboles mathématiques. Les suites
de caractères filtrés séparent les mots de part et d'autre. La même règle
s'applique à l'apprentissage du vocabulaire, aux caches et aux prompts.
Les sorties couvertes par cette configuration sont dans `artifacts/pretraining_fr/`.

Le corpus de base provient de [Luciole / Fineweb2-HQ, split français](https://huggingface.co/datasets/OpenLLM-France/Luciole-Training-Dataset).
L’option **2** ajoute des romans français et des articles de Wikipédia en
français à partir de révisions Hugging Face fixées. Les deux jeux de base
servent à exclure les doublons exacts après normalisation. Les romans
conservent le découpage par livre de leur source. Wikipédia réserve environ
1 % des articles à la validation, selon un hash de leur identifiant.
Les fichiers d’ajouts gardent le titre, l’URL et la licence de chaque texte.
Voir les [licences et attributions](#licences-et-attributions-des-donnees).
Le script autonome `prepare_data.py` permet de collecter un autre corpus depuis
Hugging Face avec des chemins de sortie configurables.

### 2. Entraînement

```bash
python main.py
```

Le manager propose des actions distinctes : `1` état, `2` préparation de la base,
`3` reprise de base, `4` base neuve, `5` préparation SFT, `6` reprise SFT,
`7` inférence de base, `8` inférence SFT, `9` pipeline de base complet,
`10` nouveau SFT depuis la base dans un dossier isolé.
Lorsque les données sont prêtes, choisir **4** pour démarrer le pré-entraînement.

Pour transférer la base 200M et son SFT sélectionné, copier le dossier
`artifacts/pretraining_fr/` avec ses poids, son tokenizer, ses données préparées
et ses rapports. Les poids restent sur disque et Git suit leur
[inventaire avec les empreintes SHA-256](docs/model-200m.json).

Pour tester les deux modèles sous Windows, extraire le kit de la
[release 1.1.1](https://github.com/Por-Tra/Portr-AI/releases/tag/v1.1.1)
puis ouvrir `Lancer-Portr-AI.cmd`. Le kit comprend Python, PyTorch CPU et le tokenizer.
Voir les [licences et attributions des données](LICENCES-DONNEES.md).

| Dans `artifacts/pretraining_fr/` | Utilisation |
| --- | --- |
| `models/gpt_final_state.pt` | Poids de base chargés par l'option **7** |
| `sft/active_run.json` | Run dont l'option **8** charge les poids |
| `sft/source.jsonl` et `sft/data/` | Corpus choisi et données préparées pour le SFT |
| `benchmark_200m/benchmark_report.md` | Analyse du pré-entraînement et graphiques dans le même dossier |
| `sft/evaluation/` | Évaluations, 100 questions de validation et régressions sur 10 questions ouvertes et 98 consignes courtes |

L'option **2** réutilise les caches transférés si les JSONL d'origine sont restés
sur la machine d'entraînement. L'option **5** lit `sft/source.jsonl`. Pour changer
de corpus, renseigner `PORTR_SFT_SOURCE`. L'ancien emplacement
`artifacts/sft/hf_training/20261117/ctx512/source.jsonl` reste reconnu.

Une reprise exige un checkpoint compatible. Les nouveaux checkpoints conservent
le contrat du run, l'empreinte du tokenizer et les états aléatoires CPU/CUDA.
L'accumulation des gradients et les moyennes de loss sont pondérées par le nombre
de tokens supervisés. Les métriques sont des CSV dans `artifacts/` ;
`tools/analyze_benchmark.py` produit les graphiques et le rapport.
La loss train inclut les régularisations et UL ; la perplexité vient de la CE de validation.

En pré-entraînement, un checkpoint de reprise est écrit tous les **200 pas**
d’optimisation. Le meilleur modèle est choisi selon la cross-entropy calculée
sur des fenêtres fixes, réparties sur l’ensemble du jeu de validation. À la
fin, le modèle retenu est évalué sur le jeu complet. Le CSV enregistre cette
mesure sous `validation_full`, et les poids retenus enregistrent le pas et
les scores dans `selection`. Le checkpoint de reprise contient les derniers
poids et l’état de leur optimiseur. Le SFT sélectionne aussi son meilleur modèle
de validation pour l’inférence.

Les réponses d'un seul token sont acceptées. La préparation déduplique les paires
et sépare train/validation par groupes de questions tokenisées : une question
ayant plusieurs réponses reste entièrement dans un seul split. Une préparation
ancienne doit être refaite avec l'option 5, puis un nouveau SFT démarré avec 10.
La préparation échoue si le jeu ne contient qu'un seul groupe de questions.

`PORTR_SFT_SOURCE` permet de choisir des paires locales `prompt`/`answer`,
avec un champ `group` optionnel pour garder les paraphrases d'une tâche ensemble.
Un champ `split` explicite (`train`, `dev` ou `val`) conserve les partitions lors
d'une nouvelle préparation ; les groupes traversant plusieurs partitions sont refusés.
Le SFT utilise un contexte de 1 024 tokens, avec des micro-batches CUDA de
2 séquences et une accumulation sur 32 micro-batches. Sa loss donne le même
poids à chaque exemple.

L'expérience précédente sur **50 800 exemples** combinait des instructions
françaises de [Luth](https://huggingface.co/datasets/sammybow/luth-sft) et des
exercices vérifiés. Son rapport et ses résultats concernent les modèles
entraînés avec la configuration de cette expérience.

Les données Parquet épinglées sont conservées dans le dossier de l'expérience.
Les outils de la première réparation restent disponibles :

```powershell
python tools/repair_sft.py build
python tools/repair_sft.py baseline
python tools/repair_sft.py train --name mixed2 --epochs 8 --lr 0.00003 --mix-old 4000
python tools/repair_sft.py test --name mixed2
```

Choisir un nouveau nom si le run existe déjà. Les données et modèles précédents
restent conservés. Le jeu de test est fixé avant les essais et les résultats de
génération sont dans `artifacts/sft/repairs/20261116/`. Ces tests portent sur des
consignes simples ; ils ne valident pas un assistant généraliste ni le calcul.
L'option 8 ouvre directement la saisie d'une question. Le décodage SFT utilise
une température de 0 et une limite de 128 nouveaux tokens, configurables par
`SFT_INFER_TEMPERATURE` et `SFT_INFER_MAX_NEW_TOKENS`. Les options 7 et 8
utilisent le même filtre anti-répétition, réglé par `INFER_NO_REPEAT_NGRAM_SIZE`.

### Visualiser les embeddings du modèle

`tools/visualize_model_embeddings.py` crée une carte HTML interactive autonome,
avec recherche, sélection d'un point et voisins par similarité cosinus. Il charge
par défaut le **SFT actuellement sélectionné** dans `artifacts/pretraining_fr/sft/active_run.json`,
sans lancer d'entraînement. `--model base` choisit la base ; un chemin `.pt`
permet de sélectionner un autre artefact. L'ancien `tools/visualize_embeddings.py`
reste disponible.

```powershell
python tools/visualize_model_embeddings.py
python tools/visualize_model_embeddings.py --model base --dims 3
python tools/visualize_model_embeddings.py --kind positions
python tools/visualize_model_embeddings.py --kind contextual --text "Le chat dort." --text "Le chat mange."
```

Les sorties sont dans `artifacts/visualizations/embeddings/`. Ouvrir le fichier
`.html` dans un navigateur, sans serveur et sans connexion Internet. `--open`
l'ouvre automatiquement. Le fichier `.json` voisin conserve les réglages et
l'empreinte de la version lue du modèle. L'outil calcule l'empreinte et lit les
poids depuis le même fichier ouvert. Un remplacement ultérieur des poids ne
modifie pas la carte.
Relancer l'outil pour visualiser de nouveaux poids. `--export-vectors` ajoute un fichier `.npz` contenant
les vecteurs affichés, leurs indices et les coordonnées projetées.

Les modes sont `tokens` (table apprise), `positions` (positions apprises) et
`contextual` (sorties du dernier bloc, après normalisation finale, pour chaque
occurrence de token dans les textes fournis). Le mode contextual accepte aussi
`--text-file chemin.txt`, un texte par ligne ; les textes trop longs sont refusés.
Il encode le texte brut, sans ajouter les marqueurs de conversation SFT.
Le même token peut donc avoir plusieurs représentations selon sa position et
son contexte gauche. Ces vecteurs ne sont pas des embeddings de phrases.

La projection PCA 2D est le défaut ; `--dims 3` active la 3D et `--method umap`
utilise UMAP si le paquet optionnel `umap-learn` est installé. Les vecteurs sont
normalisés L2 pour la projection (`--no-normalize` désactive ce choix). Les
voisins sont calculés exactement dans les dimensions originales, parmi tous
les vecteurs du mode choisi. L'affichage utilise par défaut un échantillon
reproductible de 2 000 points en 2D et de 1 000 en 3D. `--max-points` ajuste
la limite et `--max-points 0` affiche tous les points. Les vecteurs nuls sont
exclus des similarités.
La proximité sur une carte réduite ne garantit pas une proximité sémantique ;
les tokens BPE peuvent être des fragments et les cartes séparées ne sont pas
alignées pour comparer directement leurs coordonnées.

Tests : `python -B -m unittest discover -s tools/tests -p test_visualize_model_embeddings.py -v`.

<p align="center">
  <img src="asset/grad_norm.png" width="48%" alt="Norme des gradients"/>
  <img src="asset/loss.png" width="48%" alt="Courbes d'entraînement, graphique 2"/>
  <img src="asset/LR.png" width="48%" alt="Learning Rate"/>
</p>

### 3. Inférence

Choisir `7` ou `8` pour l'inférence. Avec l'action `9`,
`INFERENCE_ONLY_FROM_FINAL_MODEL = True` évite aussi la préparation des données.
L'inférence conserve le vocabulaire entraîné sans ajouter de lignes aléatoires.
Le mode interactif teste plusieurs prompts indépendants, sans historique de dialogue :

```
[main] reprompt mode active
prompt> Raconte-moi une histoire
[reprompt] tokens: 52
[reprompt] text: Raconte-moi une histoire sur un vieux château...

prompt> :quit
```

---

## Paramètres

Les variables globales de `main.py` définissent l'architecture, les données et l'entraînement. Le warmup est calculé à l'exécution comme `WARMUP_RATIO` du nombre total de pas d'optimisation.

**Modèle**

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `VOCAB_SIZE` | 32 000 | Taille du vocabulaire BPE |
| `EMBEDDING_DIM` | 896 | Dimension des embeddings |
| `NUM_HEADS` | 14 | Têtes d'attention |
| `NUM_BLOCKS` | 18 | Blocs Transformer |
| `SEQ_LENGTH` | 1 024 | Longueur du contexte |
| `dropout` | 0.1 | Taux de dropout |
| Paramètres totaux | 203 064 064 | Configuration actuelle avec poids d'embedding partagés |

**Entraînement**

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `BATCH_SIZE_CUDA` / `BATCH_SIZE_CPU` | 2 / 1 | Taille de batch par micro-pas |
| `GRAD_ACCUM_STEPS_CUDA` / `GRAD_ACCUM_STEPS_CPU` | 16 / 32 | 32 séquences par pas complet |
| `LEARNING_RATE` | 3e-4 | Learning rate maximal (décroissance cosinus) |
| `WEIGHT_DECAY` | 0.1 | AdamW, appliqué aux poids 2D uniquement |
| `EPOCHS` | 1 | Nombre d'epochs |
| `WARMUP_RATIO` | 0.02 | Warmup linéaire, 2 % des pas d'optimisation |
| `LABEL_SMOOTHING` | 0.1 | Réduit la sur-confiance |
| `Z_LOSS_WEIGHT` | 1e-4 | Stabilisation des logits |
| `USE_AMP` | True | BF16 si le GPU CUDA le permet, sinon FP16 |
| `CHECKPOINT_EVERY_STEPS` | 200 | Fréquence des checkpoints asynchrones, en pas d’optimisation |
| `RESUME_FROM_CHECKPOINT` | True | Reprise depuis le dernier checkpoint |

**Anti-répétition obligatoire pendant l'entraînement : unlikelihood**

L'objectif ajoute `alpha * -log(1 - p(token_negatif))` aux tokens qui termineraient
un n-gramme déjà vu dans le passé supervisé. C'est une adaptation sélective de
l'[unlikelihood de Welleck et al.](https://arxiv.org/abs/1908.04319), appliquée aux
prédictions de tokens pendant l'entraînement. La cible correcte est toujours
retirée des négatifs, même si elle répète une séquence légitime. Prompts masqués,
padding et tokens spéciaux coupent l'historique ; les limites de documents et de
réponses sont respectées par le pipeline standard.

Réglages dans `main.py` :

| Réglage | Défaut | Effet |
|---|---|---|
| `UNLIKELIHOOD_WEIGHT` | `0.1` | Poids alpha strictement positif pour le pré-entraînement |
| `SFT_UNLIKELIHOOD_WEIGHT` | `0.1` | Poids alpha strictement positif pour le SFT, indépendant du précédent |
| `UNLIKELIHOOD_NGRAM_SIZE` | `4` | Taille des n-grammes en **tokens BPE**, minimum 2 |
| `UNLIKELIHOOD_WINDOW` | `64` | Distance maximale des complétions antérieures, au moins la taille du n-gramme |

La pénalité est toujours active en pré-entraînement et SFT. Sa force reste
réglable, mais zéro, les valeurs négatives, non numériques ou non finies sont
refusés. Le coefficient initial `0.1` est volontairement modéré et expérimental,
sans validation sur Portr-AI. Choisir **10** pour un nouveau SFT depuis la base.
Pour un nouveau pré-entraînement, utiliser des répertoires de sortie distincts.
Les API exposent les champs `unlikelihood_*` dans `TrainConfig` et `SFTConfig` ;
les appelants directs doivent fournir les IDs spéciaux/frontières dans
`unlikelihood_exclude_token_ids` et masquer les positions ignorées avec `-100`.

La validation reste en cross-entropy pure : sa perplexité n'inclut pas la pénalité.
Les nouveaux checkpoints enregistrent les réglages et refusent une reprise avec
un objectif différent. Les checkpoints historiques sans ces métadonnées, ou avec
un poids nul, ne peuvent plus reprendre l'entraînement silencieusement. Leurs
poids restent utilisables comme base d'un nouveau SFT ; aucun ancien fichier
n'est migré ou écrasé automatiquement.
Aucun modèle Portr-AI n'a été réentraîné avec cet ajout. Cette méthode ajoute du
calcul, ne reconnaît pas les « mots inutiles » au sens sémantique et ne garantit
pas la disparition des répétitions. Elle ne pénalise pas les répétitions qui
constituent la cible correcte du corpus. Comparer CE et générations sur des runs
comparables reste nécessaire. Voir [la portée et les tests](docs/REVUE_PIPELINE.md).
Tests de cette fonctionnalité : `python -B -m unittest discover -s training/tests -v`.
Sur un microbenchmark synthétique RTX 4060 Laptop, bf16, batch 8, le surcoût
forward/loss/backward mesuré est d'environ 15–16 % en pré-entraînement et
22–26 % en SFT selon les motifs testés. Ce ne sont pas des estimations du temps
d'un run complet ; protocole et limites figurent dans la documentation liée.

**Inférence**

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `INFERENCE_ONLY_FROM_FINAL_MODEL` | False | Saute l'entraînement et charge le modèle final |
| `INFER_PROMPT` | personnalisé | Prompt de départ |
| `INFER_MAX_NEW_TOKENS` | 512 | Nombre maximal de tokens générés |
| `INFER_TEMPERATURE` | 0.9 | Température d'échantillonnage |
| `INFER_TOP_K` | 20 | Échantillonnage top-k |
| `INFER_NO_REPEAT_NGRAM_SIZE` | 4 | Bloque les n-grammes répétés et les suites de plus de trois `.`, `!` ou `?` identiques pour la base et le SFT |

**Collecte d'un corpus** (`prepare_data.py`)

| Option | Valeur | Description |
|---|---|---|
| `--split` | `fr` | Split vérifié parmi ceux disponibles pour la configuration |
| `--token-budget` | 500M | Budget approximatif de tokens encodés |
| `--tokenizer-sample-bytes` | 300 MiB | Échantillon brut utilisé pour entraîner le BPE |
| `--val-percent` | 1 | Pourcentage de buckets hash réservé à la validation |

---

## Optimisations techniques

| Domaine | Technique | Bénéfice |
|---|---|---|
| Tokenizer BPE | Comptage incrémental des paires, max-heap avec suppression paresseuse, cache mot vers ids | Entraînement et encodage rapides, sans le comptage naïf en O(N x V) |
| Attention | Flash Attention (`sdpa`), KV cache, `is_causal` désactivé au décodage | 2 à 4 fois moins de VRAM, aucun recalcul du passé |
| Entraînement | Précision mixte avec `GradScaler`, accumulation de gradients, AdamW fusionné avec groupes decay/no-decay, schedule cosinus avec warmup | Entraînement stable et grand batch effectif malgré une VRAM limitée |
| E/S | Checkpoints asynchrones, attente finale et erreurs remontées | Snapshot CPU et écriture disque en arrière-plan |
| Données | Filtre léger, split validation par hash de document, EOS entre documents, encodage en streaming, cache binaire mémoire-mappé (`int32`) | Corpus jamais chargé entièrement en RAM |

Le flag `is_causal` doit être à `False` au décodage (quand `past_kv is not None`), sinon tout le KV cache est masqué et ignoré.

---

## Structure du projet

```
Portr-AI/
├── main.py                  # Point d'entrée du pipeline et configuration
├── data/                    # JSONL et fenêtres glissantes PyTorch
├── tokenizer/               # BPE from scratch et modèle sauvegardé
├── model/                   # Embedding, attention, bloc Transformer, modèle GPT
├── training/                # Boucle d'entraînement, loss, optimiseur
├── inference/               # Génération de texte avec KV cache
├── artifacts/               # Checkpoints, modèle final, cache binaire de tokens
├── asset/                   # Images du README
└── prepare_data.py          # Fineweb2-HQ, tokenizer et encodage
```

---

## Feuille de route

- [x] Tokenizer BPE from scratch (optimisé avec un heap)
- [x] Pipeline de données : collecte, nettoyage, quasi-dédoublonnage
- [x] Modèle GPT : embeddings, attention avec KV cache, blocs Transformer
- [x] Boucle d'entraînement : précision mixte, accumulation de gradients, checkpoints asynchrones
- [x] Génération de texte : top-k, température, mode reprompt
- [ ] Évaluation : courbes de perplexité, BLEU, évaluation humaine
- [ ] Terminer le pré-entraînement du modèle de 203 M de paramètres
- [ ] Optimisations avancées : Flash Attention v2, gradient checkpointing, KV cache étendu

---

## Références

**Articles fondateurs**

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al.
- [Language Models are Unsupervised Multitask Learners](https://openai.com/research/better-language-models) — article GPT-2
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar

**Tokenisation BPE**

- [BPE from Scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) — Sebastian Raschka
- [BPE expliqué (vidéo)](https://youtu.be/VrZTHO1E76w)

---

<a id="licences-et-attributions-des-donnees"></a>

## Licences et attributions des données

Le [fichier de licences de la release 1.1.1](LICENCES-DONNEES.md) détaille les
sources du pré-entraînement et des données SFT.

| Source | Données utilisées | Licence et crédit |
|---|---|---|
| [Luciole Training Dataset](https://huggingface.co/datasets/OpenLLM-France/Luciole-Training-Dataset) | Configuration `Fineweb2-HQ`, split `fr`, collecté et tokenisé pour Portr-AI | [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) pour [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ). La compilation Luciole indique [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Crédit à OpenLLM France et à l’EPFL. |
| [Romans français du XIXᵉ siècle, phuvey](https://huggingface.co/datasets/phuvey/romans-francais-19e/tree/fc371b434691f35e0dc4084ee032aa9b3c3f60fb) | Jeux `train` et `validation`, dédupliqués avant tokenisation | Œuvres dans le domaine public en France selon la fiche. Sélection et mise en forme sous [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Crédit à phuvey, aux auteurs des œuvres et aux bénévoles du Project Gutenberg. |
| [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.fr) | Fichier `train-00011-of-00017.parquet` du dump français du 1er novembre 2023, articles sélectionnés, dédupliqués et tokenisés | Crédit aux contributeurs de chaque article via l’URL d’origine. La fiche indique [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) et, selon le texte, [GFDL](https://www.gnu.org/licenses/fdl-1.3.html). Voir les [conditions de réutilisation de Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content). |

Les JSONL dans `artifacts/pretraining_fr/corpus_additions/` conservent les titres,
les URL d’origine et les licences. Leur `sources.json` enregistre les révisions et
les jeux utilisés. Le pipeline d’entraînement enregistre ces crédits dans
`data_sources`. Le kit d’inférence inclut `LICENCES-DONNEES.md`.

- Bettina Messmer, Vinko Sabolčec et Martin Jaggi (2025), [Enhancing Multilingual LLM Pretraining with Model-Based Data Selection](https://arxiv.org/abs/2502.10361).
- Wikimedia Foundation, [Wikimedia Downloads](https://dumps.wikimedia.org/), dump français du 1er novembre 2023.

## Auteur et licence

**Lucas** — projet personnel d'apprentissage et d'implémentation from scratch d'un LLM en français. Publié sous licence MIT.

---
Dataset instruction/réponse
> https://huggingface.co/datasets/angeluriot/french_instruct
Angel Uriot : Creator of the project.
---
