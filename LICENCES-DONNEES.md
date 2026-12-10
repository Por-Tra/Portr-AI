# Licences des données de Portr-AI 200M v1.1.1

Ces attributions couvrent les corpus du modèle de base et du modèle SFT publié. Le téléchargement contient les poids d’inférence, le tokenizer et le code de génération. Le code Portr-AI est sous [licence MIT](LICENSE).

## Pré-entraînement du modèle de base

| Source | Données utilisées et licence annoncée |
| --- | --- |
| [Luciole Training Dataset](https://huggingface.co/datasets/OpenLLM-France/Luciole-Training-Dataset) et [EPFL FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | Configuration `Fineweb2-HQ`, split `fr` de Luciole. FineWeb2-HQ est sous [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) et soumis aux [conditions de Common Crawl](https://commoncrawl.org/terms-of-use). La compilation Luciole (LINAGORA SAS, OpenLLM France) est sous [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Crédit FineWeb2-HQ à Bettina Messmer, Vinko Sabolčec et Martin Jaggi (EPFL). |
| [Romans français du XIXᵉ siècle](https://huggingface.co/datasets/phuvey/romans-francais-19e/tree/fc371b434691f35e0dc4084ee032aa9b3c3f60fb) | Sélection et mise en forme par phuvey sous [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). La fiche indique que les textes sont dans le domaine public en France. Crédit aux auteurs et aux bénévoles de Project Gutenberg. |
| [Wikipédia en français](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.fr) | Sous-ensemble du dump du 1ᵉʳ novembre 2023 (`train-00011-of-00017.parquet`). Crédit aux contributeurs de Wikipédia. La fiche du jeu indique [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) et [GFDL](https://www.gnu.org/licenses/fdl-1.3.html) selon le texte. Les [conditions Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content) détaillent la réutilisation et l’attribution par article. |

## Entraînement supervisé du modèle SFT

Le SFT part du modèle de base. Cinq sous-ensembles de [Luth-SFT](https://huggingface.co/datasets/sammybow/luth-sft) ont été utilisés à la révision `07229214c6ceba25575775efeab12675d7722aaf`. Le manifeste d’entraînement enregistre [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) pour cette compilation. Crédit à Maxence Lasbordes, Sinoué Gad et Kurakura AI. [Publication Luth-SFT](https://arxiv.org/abs/2510.05846).

| Sous-ensemble Luth-SFT | Source amont et licence annoncée |
| --- | --- |
| `luth_openhermes` | [OpenHermes-fr, leGML](https://huggingface.co/datasets/legmlai/openhermes-fr), [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/). |
| `luth_smoltalk2` | [SmolTalk2, HuggingFaceTB](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2#license). [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) pour les sous-ensembles créés par SmolTalk2. Les données reprises conservent leurs licences amont. Le manifeste Portr-AI identifie le sous-ensemble Luth sans préciser les licences ligne par ligne. |
| `luth_tulu3_persona_instruct` | [Tülu 3 SFT Personas Instruction Following, Allen Institute for AI](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following), [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/). Luth-SFT a traduit les consignes et généré de nouvelles réponses avec Qwen3-32B. |
| `luth_croissantllm` | [CroissantLLM-2201-sft, Manuel Faysse et l’équipe CroissantLLM](https://huggingface.co/datasets/croissantllm/CroissantLLM-2201-sft). La fiche de la source amont ne précise pas de licence. |
| `luth_aya_dataset` | [Aya Dataset, Cohere Labs et ses contributeurs](https://huggingface.co/datasets/CohereLabs/aya_dataset), [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). |

Le mélange comprend aussi des exemples créés pour Portr-AI. Le manifeste les identifie sous `verified_curriculum`, `verified_long_context` et `portr-ai-authored-open-fr-v2`, sans licence de corpus distincte indiquée.
