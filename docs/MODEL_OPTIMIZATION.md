# Optimisation des modèles et seuils (Phase 3)

Toutes les mesures ci-dessous sont reproduites en lecture seule sur le champion actuel **MLflow v7 (`1.0.0+c1b2c91d`)** sans réentraînement ni modification de la production. Source : `reports/phase3_experiment_metrics.json`.

## 1. Architecture actuelle (inchangée)

- **XGBoost** (`xgboost_sans_ponderation`) : poids **40 %** — `n_estimators=400`, `max_depth=8`, `learning_rate=0.03`, `subsample=0.85`, `colsample_bytree=0.6`, `reg_lambda=2.0`.
- **Forêt aléatoire** (`random_forest`) : poids **40 %** — `n_estimators=300`, `min_samples_leaf=4`, `class_weight=balanced_subsample`.
- **Réseau Keras** (`reseau_keras`) : poids **20 %** — couches `(96, 48)`, `dropout=0.25`, `l2=1e-4`, `learning_rate=0.002`, `epochs=25`.
- **Isolation Forest** : `n_estimators=300`, `max_samples=1024`, `α=0,95`, `β=0,05`.

## 2. Comparaison des membres individuels (juin 2026, 8 297 tx, 122 fraudes)

| Modèle | Poids | PR-AUC | ROC-AUC | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|---:|
| `xgboost_sans_ponderation` | 40 % | 0,7440 | **0,9733** | 0,00587 | **0,00133** |
| `random_forest` | 40 % | **0,7549** | 0,9705 | 0,00583 | 0,00198 |
| `reseau_keras` | 20 % | 0,7324 | 0,9686 | 0,00611 | 0,00153 |
| **Vote (probabilité seule)** | 100 % | **0,7550** | **0,9748** | **0,00572** | 0,00210 |

## 3. Matrice analytique des seuils (juin 2026, expérimental)

### Champion actuel (`α = 0,95`, `β = 0,05`)

| Seuil | Alertes | VP | FP | FN | Précision | Rappel | F1 | FP / 1 000 tx |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,0 | 467 | 104 | 363 | 18 | 22,3 % | 85,2 % | 0,354 | 43,75 |
| **7,6 (moyen)** | **322** | **97** | **225** | **25** | **30,1 %** | **79,5 %** | **0,437** | **27,12** |
| 10,0 | 201 | 90 | 111 | 32 | 44,8 % | 73,8 % | 0,557 | 13,38 |
| **12,6 (élevé)** | **154** | **88** | **66** | **34** | **57,1 %** | **72,1 %** | **0,638** | **7,95** |
| 15,0 | 127 | 87 | 40 | 35 | 68,5 % | 71,3 % | 0,699 | 4,82 |
| 20,0 | 107 | 84 | 23 | 38 | 78,5 % | 68,9 % | 0,734 | 2,77 |
| 30,0 | 89 | 79 | 10 | 43 | 88,8 % | 64,8 % | 0,749 | 1,21 |
| **67,9 (critique)** | **74** | **71** | **3** | **51** | **96,0 %** | **58,2 %** | **0,725** | **0,36** |

### Expérimental fraude seule (`α = 1,00`, `β = 0,00`)

| Seuil | Alertes | VP | FP | FN | Précision | Rappel | F1 | FP / 1 000 tx |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,0 | 313 | 96 | 217 | 26 | 30,7 % | 78,7 % | 0,441 | 26,15 |
| 7,6 | 194 | 90 | 104 | 32 | 46,4 % | 73,8 % | 0,570 | 12,53 |
| 10,0 | 159 | 88 | 71 | 34 | 55,4 % | 72,1 % | 0,626 | 8,56 |
| 15,0 | 119 | 86 | 33 | 36 | 72,3 % | 70,5 % | 0,714 | 3,98 |
| 20,0 | 102 | 83 | 19 | 39 | 81,4 % | 68,0 % | 0,741 | 2,29 |
| 67,9 | 74 | 71 | 3 | 51 | 96,0 % | 58,2 % | 0,725 | 0,36 |

## 4. Faiblesses & améliorations reportées (nécessitent réentraînement)

- **Pondération des classes** : XGBoost et Keras sont actuellement entraînés sans pondération de classe ; un test isolé sur `scale_pos_weight` / `class_weight` est reporté à une future phase disposant d'un jeu de test indépendant.
- **Voyages déclarés** : la variable manquante la plus discriminante reste le voyage légitime à l'étranger (`hors_pays = 1`).
- **Aucun changement de poids ou de seuil n'est activé en production** dans cette phase.
