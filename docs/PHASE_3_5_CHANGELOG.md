# Vigie Fraude — Phase 3.5 Changelog

Date : 26/12/2026

## Modifications appliquées

- **Élimination des inférences redondantes** ([pipeline.py](../src/fraud_detection/services/pipeline.py)) :
  - Warmup exécuté une seule fois par version de modèle (`_warmed_versions`).
  - Réutilisation directe des probabilités calibrées, du score brut/normalisé d'anomalie et du vecteur prétraité `z` à l'étape `fusion`.
  - Latence médiane totale ramenée de **`756,86 ms` à `395,12 ms` (−47,8 %)** ; `fusion` de **`173,49 ms` à `0,03 ms`**.
- **Alertes hors distribution (lecture seule)** ([pipeline.py](../src/fraud_detection/services/pipeline.py)) :
  - Ajout de `detect_extreme_values()` (`|z| >= 6,0` ou bornes `200`/`100` atteintes), exposé de manière rétrocompatible via `alertes_hors_distribution`.
- **Tests ajoutés** : [test_pipeline_optimization.py](../tests/test_pipeline_optimization.py) (4 tests).
- **Documentation** : `docs/PIPELINE_OPTIMIZATION.md`, `docs/CUSTOMER_HISTORY_CONSISTENCY.md`, `docs/OUT_OF_DISTRIBUTION_HANDLING.md`, `docs/PHASE_3_5_CHANGELOG.md`.

## Invariants préservés
- Champion MLflow : **v7** (`1.0.0+c1b2c91d`).
- Poids de l'ensemble : **40 / 40 / 20**.
- Anomalie : **5 %** (`α = 0,95`, `β = 0,05`).
- Seuils : **7,6 / 12,6 / 67,9**.
- Aucun réentraînement, aucun `dvc repro`, aucune écriture en base historique.
