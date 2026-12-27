# Rapport de fiabilité individuelle des modèles

Source : `reports/model_reliability_metrics.json` et `reports/stress_model_integrity.json` (juin 2026 : **8 297 transactions, 122 fraudes** — jeu déjà inspecté, non indépendant).

## 1. Intégrité et déterminisme

- `models/bundle.joblib` et `models/champion.joblib` : `F44EFC5021156CB43601FE1DF0140310CFFCA38ACF65B530B3DD98E8324F9FBF`.
- `models/reference/bundle_v1.joblib` : `FCBC8EA1486C3C7080D7B4B91E67C94BB1C5BD2088A3682A3F6B1274592EB7CF`.
- Sortie `preprocessor` : 0 valeur `NaN`.
- Déterminisme sur 3 passes (200 tx) : différence maximale `0,0`, niveaux identiques.

## 2. Comparaison individuelle (juin 2026)

| Modèle | Poids | PR-AUC | ROC-AUC | Brier | ECE (10 bins) | Temps lot 8 297 tx |
|---|---:|---:|---:|---:|---:|---:|
| `xgboost_sans_ponderation` | 40 % | 0,7440 | **0,9733** | 0,00587 | **0,00133** | **16,78 ms** |
| `random_forest` | 40 % | **0,7549** | 0,9705 | 0,00583 | 0,00198 | 152,44 ms |
| `reseau_keras` | 20 % | 0,7324 | 0,9686 | 0,00611 | 0,00153 | 27,53 ms |
| Isolation Forest | 5 % (score) | 0,1481 | 0,8830 | — | — | 223,54 ms |
| **Vote (proba seule)** | 100 % | **0,7550** | **0,9748** | **0,00572** | 0,00210 | — |

## 3. Saturation et granularité des probabilités

| Modèle | Brutes = 0 | Brutes = 1 | Calibrées ≥ 0,999 | Valeurs brutes uniques |
|---|---:|---:|---:|---:|
| XGBoost | 0 | 0 | 9 | 2 327 |
| Random Forest | **3 458** | 1 | 12 | **3 376** |
| Keras | 0 | **23** | **35** | 1 795 |

- **Keras** est le modèle le moins stable sur valeurs hors distribution : **70 %** du groupe `extreme` (200 tx) et **100 %** de 200 tx de juin forcées à `333 355,82 MAD` saturent à ≥ `0,999`.
- **Isolation Forest** écrit `38,24 %` de ses scores à la borne `0,0` et `0,11 %` à la borne `1,0`.
