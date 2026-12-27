# Analyse des désaccords entre les trois modèles

Source : `reports/stress_test_metrics.json` (juin 2026 : 8 297 transactions, 122 fraudes, seuil d'alerte individuel `0,20`).

## 1. Corrélations de Pearson (probabilités calibrées)

| | XGBoost | Random Forest | Keras |
|---|---:|---:|---:|
| **XGBoost** | 1,0000 | **0,9841** | 0,9654 |
| **Random Forest** | 0,9841 | 1,0000 | 0,9601 |
| **Keras** | 0,9654 | 0,9601 | 1,0000 |

Écart (`max − min`) entre modèles : médiane `0,0003`, p95 `0,0302`, p99 `0,1026`, **maximum `0,6975`**.

## 2. Catégories de consensus et de désaccord

| Catégorie | Transactions | Fraudes réelles | Légitimes | Précision | Écart moyen |
|---|---:|---:|---:|---:|---:|
| Accord unanime haut (`≥ 0,20`) | 84 | **76** | 8 | **90,48 %** | 0,1276 |
| Accord unanime bas (`< 0,20`) | 8 176 | 36 | 8 140 | 0,44 % | 0,0037 |
| **Seul XGBoost haut** | 12 | 3 | 9 | 25,00 % | 0,1535 |
| **Seule Random Forest haute** | 6 | 2 | 4 | 33,33 % | 0,2189 |
| **Seul Keras haut** | 5 | **0** | 5 | **0,00 %** | 0,1439 |
| Désaccord fort (`spread ≥ 0,30`) | 19 | 11 | 8 | 57,89 % | 0,4437 |

**Enseignement** : le consensus unanime est extrêmement fiable (**90,5 %** de précision). À l'inverse, lorsque **seul Keras** s'alarme sur juin, **0 sur 5** transactions sont des fraudes. Afficher l'indicateur de désaccord (`max − min`) à l'analyste apporte une vraie valeur opérationnelle.
