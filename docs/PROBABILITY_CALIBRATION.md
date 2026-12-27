# Audit de calibration des probabilités (Phase 3)

Source vérifiée : `reports/phase3_experiment_metrics.json`. Les calibrateurs expérimentaux (Platt et Isotonique) sont ajustés **strictement sur `valid` (mai 2026)** et évalués sur `test` (juin 2026).

## 1. Calibration par modèle (juin 2026)

| Modèle | Probabilité moyenne prédite | Taux observé | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `xgboost_sans_ponderation` | 0,01393 | 0,01470 | 0,00587 | 0,00133 |
| `random_forest` | 0,01343 | 0,01470 | 0,00583 | 0,00198 |
| `reseau_keras` | 0,01339 | 0,01470 | 0,00611 | 0,00153 |
| **Vote (champion v7)** | — | 0,01470 | **0,00572** | 0,00210 |

Le vote pondéré obtient un **meilleur score de Brier** que chacun des trois modèles individuellement.

## 2. Comparaison des méthodes de calibration (ajustées sur mai → testées sur juin)

| Méthode | Brier (juin) | ECE 10 bins (juin) | PR-AUC (juin) |
|---|---:|---:|---:|
| Champion v7 actuel (Platt OOF) | **0,00572** | 0,00210 | **0,7550** |
| Platt supplémentaire (mai) | 0,00578 | 0,00179 | **0,7550** |
| Régression isotonique (mai) | **0,00572** | **0,00125** | **0,7289 (−0,0261)** |

**Recommandation** : conserver la calibration Platt OOF actuelle. La régression isotonique crée des paliers (ex aequo) qui **dégradent fortement la PR-AUC** sur un jeu à 122 fraudes.

## 3. Calibration par segment (juin 2026)

| Segment | N | Fraudes | Moy. prédite | Taux observé | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Domestique (`MA`) | 7 686 | 90 | 0,01060 | 0,01171 | 0,00251 | 0,00182 |
| Étranger (non `MA`) | 611 | 32 | 0,05168 | 0,05237 | **0,04610** | **0,01109** |
| Nuit (`est_nuit = 1`) | 251 | 29 | 0,11829 | 0,11554 | **0,02392** | **0,01372** |
| Jour (`est_nuit = 0`) | 8 046 | 93 | 0,01036 | 0,01156 | 0,00515 | 0,00204 |

Les probabilités moyennes sont bien alignées sur le taux observé dans chaque segment, y compris à l'étranger et la nuit, mais la dispersion (Brier) est nettement plus élevée sur les achats étrangers.
