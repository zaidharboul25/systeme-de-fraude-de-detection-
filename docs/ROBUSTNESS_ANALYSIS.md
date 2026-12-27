# Analyse de robustesse et sensibilité aux perturbations

Source : `reports/robustness_metrics.json` et `reports/stress_test_metrics.json` (champion v7, juin 2026 : 8 297 tx).

## 1. Perturbations contrôlées en mémoire

| Perturbation | `|Δscore|` moyen | `|Δscore|` p95 | `|Δscore|` max | Changements de niveau |
|---|---:|---:|---:|---:|
| Montant `+1 %` | 0,0142 | 0,0498 | 4,8988 | 7 (0,08 %) |
| Montant `+5 %` | 0,0569 | 0,1976 | 26,3877 | 30 (0,36 %) |
| Montant `+10 %` | 0,1130 | 0,3467 | 34,0463 | 57 (0,69 %) |
| Pays `MA → FR` (sur toutes les tx `MA`) | 3,4928 | 5,9788 | 89,5113 | 284 (3,42 %) |
| Forcer `est_nuit = 1` | 2,1239 | 7,7110 | 72,8522 | 590 (7,11 %) |
| **Inverser `hors_ville_client`** | **73,6602** | **89,7010** | **95,1461** | **7 873 (94,89 %)** |

**Constat critique :** Le modèle est **très stable** sous de faibles variations de montant (`+1 %` : 0,08 % de flips), mais **extrêmement sensible** à `hors_ville_client` (94,89 % de changements de niveau), ce qui révèle une forte dépendance à un signal synthétique.

## 2. Saturation extrême (`333 355,82 MAD`, 200 tx de juin)

- XGBoost moyenne : **`0,6626`**
- Random Forest moyenne : **`0,3002`**
- Keras moyenne : **`1,0000`** (**100,0 % ≥ 0,999**)

## 3. Sensibilité autour des seuils

| Seuil | Valeur | Tx à ±0,5 pt | Tx à ±1,0 pt (fraudes) | Alertes `T−1` / `T` / `T+1` |
|---|---:|---:|---:|---:|
| `moyen` | **7,6** | 66 | 152 (7) | 414 / **322** / 262 |
| `eleve` | **12,6** | 13 | 23 (1) | 168 / **154** / 145 |
| `critique` | **67,9** | 0 | 0 (0) | 74 / **74** / 74 |

Le seuil `moyen` se trouve dans une zone dense (152 transactions à ±1 pt), tandis que `critique` est parfaitement isolé.
