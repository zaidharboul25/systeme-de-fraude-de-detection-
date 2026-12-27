# Benchmarks de performance & empreinte (Phase 3)

Mesures exécutées localement (Windows, Python 3.12.10, CPU uniquement) sur `models/champion.joblib` (v7). Source : `reports/phase3_experiment_metrics.json`.

## 1. Latences d'inférence

| Scénario | Mesure |
|---|---:|
| Chargement à froid (`joblib.load`) | **11 280,4 ms** (~11,3 s) |
| Inférence unitaire (médiane, 50 appels) | **195,99 ms** |
| Inférence unitaire (p95, 50 appels) | **263,99 ms** |
| Lot de 100 transactions | **198,5 ms** (1,985 ms/tx) |
| Lot de 1 000 transactions | **252,8 ms** (0,253 ms/tx) |
| Lot de 8 297 transactions (juin complet) | **566,7 ms** (0,068 ms/tx) |

*Note* : l'API FastAPI exécute déjà `preload()` dans un thread d'arrière-plan au démarrage, masquant le temps de chargement à froid pour la première requête.

## 2. Empreinte disque des dépendances (`.venv`)

| Paquet | Taille (MB) | Remarque |
|---|---:|---|
| `tensorflow` | **1 480,3** | Build CPU (`tensorflow-cpu==2.22.1`), **aucun paquet NVIDIA/CUDA** |
| `xgboost` | 138,7 | Utilisé par le champion (40 %) |
| `llvmlite` | 116,2 | Dépendance transitive de `shap`/`numba` |
| `scipy` | 109,2 | Calcul scientifique |
| `pyarrow` | 85,6 | Lecture/écriture Parquet |
| `clang` | 80,4 | Outil inclus dans l'environnement |
| `pandas` | 62,4 | Manipulation tabulaire |
| `mlflow` | 58,7 | Suivi & registre |

## 3. Pistes d'optimisation (différées)

- **Inférence unitaire** : le coût fixe (~196 ms/appel) est dominé par l'appel TensorFlow/Keras + overhead `ColumnTransformer`. Le traitement par lot est **~2 900× plus efficace par transaction** (0,068 ms/tx vs 196 ms/tx).
- **Taille d'image Docker** : `tensorflow-cpu` représente l'essentiel de l'image ; un export ONNX du réseau Keras `(96, 48)` permettrait de remplacer `tensorflow-cpu` par `onnxruntime` (~15 MB) sans perte de précision (à valider dans une future phase).
