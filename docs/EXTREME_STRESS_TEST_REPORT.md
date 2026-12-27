# Rapport global d'audit sous stress extrême — Vigie Fraude

**Date :** 26/12/2026  
**Mode :** Audit indépendant en lecture seule (aucun réentraînement, aucune écriture en base de production, aucun artefact modifié).  
**Champion audité :** MLflow **v7** (`1.0.0+c1b2c91d`), poids **40 / 40 / 20**, anomalie **5 %**, seuils **7,6 / 12,6 / 67,9**.

## 1. Grille d'évaluation de fiabilité

| Domaine | Évaluation | Preuve vérifiée |
|---|---|---|
| Intégrité des modèles | **Verified** | SHA-256 identiques, 0 NaN en sortie `preprocessor`, déterminisme exact sur 3 exécutions (200 tx) |
| Fiabilité XGBoost | **Verified** | PR-AUC 0,7440, ROC-AUC 0,9733, Brier 0,00587, ECE 0,00133, 0 saturation brute à 0/1 |
| Fiabilité Random Forest | **Verified** | PR-AUC 0,7549, ROC-AUC 0,9705, Brier 0,00583, ECE 0,00198, mais 3 458 probabilités brutes égales à 0 |
| Fiabilité Keras | **Warning** | PR-AUC 0,7324, 23 saturations brutes à `1,0` sur juin et **100 % saturé (≥ 0,999)** sur 200 tx à montant extrême |
| Fiabilité Isolation Forest | **Warning** | PR-AUC 0,1481 seule, 135 alertes déclenchées uniquement par anomalie en juin (127 FP, précision 5,93 %) |
| Fiabilité de l'ensemble | **Verified** | Meilleur Brier (`0,00572`), ROC-AUC (`0,9748` proba seule), PR-AUC (`0,7550`) |
| Calibration | **Verified** | Platt OOF bien aligné en agrégé ; isotonique dégrade PR-AUC (`0,7550 → 0,7289`) |
| Généralisation | **Warning** | **Insuffisamment validée** : 99,916 % des clients de juin sont déjà vus ; aucune période post-juin réelle |
| Qualité des données | **Verified** | 68/100 lignes invalides rejetées, 32/100 valides avec avertissements, `007` préservé en chaîne |
| Fiabilité du pipeline | **Verified** | Latence médiane 395,12 ms (−47,8 % après Phase 3.5), 0 inférence redondante `bundle.score()` |
| Fiabilité API | **Verified** | 0 erreur sur 1 600 requêtes séquentielles et 700 requêtes concurrentes (5/10/20 utilisateurs) |
| Performance | **Warning** | Inférence unitaire plafonne à ~5,5 RPS/processus ; image Docker ~4,86 GB (`tensorflow-cpu` 1,48 GB) |
| Comportement sécurité | **Verified** | 401 sur JWT invalide/expiré sans fuite de secret, 503 sur `/ready` sans modèle, `JWT_SECRET` obligatoire en prod |
| Explicabilité | **Verified** | Décomposition exacte fraude/anomalie ; Shapley strictement reproductible sur exécutions répétées |

## 2. Rapports détaillés

- [MODEL_RELIABILITY_REPORT.md](MODEL_RELIABILITY_REPORT.md)
- [ROBUSTNESS_ANALYSIS.md](ROBUSTNESS_ANALYSIS.md)
- [ENSEMBLE_DISAGREEMENT_ANALYSIS.md](ENSEMBLE_DISAGREEMENT_ANALYSIS.md)
- [DATA_QUALITY_STRESS_TEST.md](DATA_QUALITY_STRESS_TEST.md)
- [SYSTEM_FAILURE_TESTS.md](SYSTEM_FAILURE_TESTS.md)
- [STRESS_TEST_RECOMMENDATIONS.md](STRESS_TEST_RECOMMENDATIONS.md)

## 3. Sources machine-readable

- `reports/stress_model_integrity.json`
- `reports/model_reliability_metrics.json`
- `reports/robustness_metrics.json`
- `reports/stress_test_metrics.json`
- `reports/system_stress_metrics.json`
