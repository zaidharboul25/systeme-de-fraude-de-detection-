# Optimisation Docker (Phase 4)

## 1. Constat actuel

- Image Docker rapportée : **~4,86 GB**.
- Cause principale vérifiée dans `.venv` : `tensorflow` CPU (`tensorflow-cpu==2.22.1`) occupe **1 480,3 MB** à lui seul (aucun paquet NVIDIA/CUDA n'est installé).
- Autres dépendances majeures : `xgboost` (`138,7 MB`), `llvmlite` (`116,2 MB`), `scipy` (`109,2 MB`), `pyarrow` (`85,6 MB`), `clang` (`80,4 MB`).
- Le `Dockerfile` utilise déjà `python:3.12-slim`, `pip install --no-cache-dir`, un `.dockerignore` propre et un utilisateur non-root `USER app`.

## 2. Évaluation ONNX (différée)

Le membre `reseau_keras` représente **20 %** du vote (`Dense 96 -> Dense 48 -> Sigmoid`). Un export ONNX permettrait de remplacer `tensorflow-cpu` par `onnxruntime` (~15 MB) en inférence, réduisant drastiquement l'image Docker et la latence de chargement à froid (~11–13 s).

Conformément aux règles de sécurité Phase 4, **aucun remplacement Keras → ONNX n'a été activé** car cela exige un protocole d'équivalence numérique complet et la régénération d'un artefact validé (hors périmètre sans réentraînement/dvc repro).

## 3. Autres optimisations recommandées (différées)

- **Build multi-stage** : séparer la phase de compilation/installation de l'image runtime.
- **Images séparées API vs UI** : `app` (Streamlit) n'a pas besoin de `tensorflow-cpu`, `xgboost` ni `shap` ; un `requirements-ui.txt` réduirait massivement l'image du frontend.
