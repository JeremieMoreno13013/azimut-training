# AZIMUT — Entraînement du modèle de maturité IA

Pipeline d'entraînement Deep Learning pour prédire, sur chaque chunk de texte, la présence et le statut de 12 dimensions d'audit de maturité IA (secteur Finance).

## Problème métier

À partir de documents d'audit (rapport, dossier entreprise), le modèle prédit pour chaque chunk :

1. **Présence** — le critère est-il mentionné ? (absent / présent)
2. **Statut** — quel est son état ? (ex. validee, manquante, favorable, defavorable…)

6 dimensions **MUST** et 6 dimensions **SHOULD**, définies dans `configs/labels.json`.

## Architecture du modèle

- **Backbone** : `cmarkea/distilcamembert-base`
- **Approche** : two-stage multi-head (12 têtes présence + 12 têtes statut)
- **Méthodes comparées** : frozen encoder, LoRA, full fine-tune
- **Modèle retenu (ADR)** : `light_full` — full fine-tune
- **Checkpoint produit** : `artifacts/light_full_v2/checkpoint-990`

## Structure du repo

```
training/
├── configs/labels.json       # Dimensions et statuts
├── notebooks/
│   ├── modele_DL.ipynb       # Entraînement et benchmark (principal)
│   ├── pipeline.ipynb        # Pipeline de données
│   ├── topic_modelisation.ipynb
│   └── nuage_mots.ipynb
├── adr/                      # Architecture Decision Records
├── artifacts/                # Checkpoints (non versionnés, ~51 Go)
└── data/                     # Données brutes (non versionnées)
```

## Prérequis

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/)
- GPU recommandé pour l'entraînement (CPU possible mais lent)

## Installation

```bash
git clone https://github.com/JeremieMoreno13013/azimut-training.git
cd azimut-training
uv sync
```

## Entraînement

Ouvrir et exécuter le notebook principal :

```bash
uv run jupyter notebook notebooks/modele_DL.ipynb
```

Le notebook compare les variantes (frozen, LoRA, full), trace les courbes de loss/F1 et sauvegarde les checkpoints dans `artifacts/`.

À la fin de l'entraînement, récupérer le checkpoint retenu :

```
artifacts/light_full_v2/checkpoint-990/
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

## Utiliser le modèle dans l'application

Le modèle produit ici doit être copié manuellement dans le repo [azimut-app](https://github.com/JeremieMoreno13013/azimut-app) :

```bash
mkdir -p ../azimut-app/models/checkpoint-990
cp artifacts/light_full_v2/checkpoint-990/model.safetensors ../azimut-app/models/checkpoint-990/
cp artifacts/light_full_v2/checkpoint-990/tokenizer.json ../azimut-app/models/checkpoint-990/
cp artifacts/light_full_v2/checkpoint-990/tokenizer_config.json ../azimut-app/models/checkpoint-990/
```

L'application charge ensuite ce checkpoint via `inference/predictor.py` et le sert via l'API FastAPI (`POST /predict`).

## Artifacts

Le dossier `artifacts/` est exclu du versioning Git (taille ~51 Go, multiples checkpoints intermédiaires). Seuls les trois fichiers listés ci-dessus sont nécessaires pour l'inférence.

## Notebooks complémentaires

| Notebook | Objectif |
|----------|----------|
| `pipeline.ipynb` | Chaîne de préparation des données |
| `topic_modelisation.ipynb` | Exploration thématique du corpus |
| `nuage_mots.ipynb` | Visualisation lexicale |

## Repo associé

Application et API d'inférence : [azimut-app](https://github.com/JeremieMoreno13013/azimut-app)
