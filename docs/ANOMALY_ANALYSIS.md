# Analyse d'Isolation Forest (Phase 3)

Source vérifiée : `reports/phase3_experiment_metrics.json` (champion v7, `1.0.0+c1b2c91d`).

## 1. Implémentation & normalisation

- Algorithme : `IsolationForest(n_estimators=300, max_samples=1024, random_state=2026)` entraîné sans labels sur les données `train` d'origine transformées par `preprocessor` (variables numériques standardisées + catégorielles One-Hot).
- Score brut : `-score_samples(z)`.
- Bornes : `low = 0,4231` (quantile 50 %), `high = 0,6133` (quantile 99,9 %).
- Normalisation : `A_norm = clip((brut - low) / (high - low), 0, 1)`.

## 2. Profil des 127 faux positifs déclenchés uniquement par l'anomalie (juin 2026)

| Indicateur | Valeur mesurée |
|---|---:|
| Nombre de FP déclenchés par l'anomalie seule | **127** (8 VP seulement, précision **5,93 %**) |
| Part hors Maroc (`hors_pays = 1`) | **96,1 %** |
| Part hors ville client (`hors_ville_client = 1`) | **94,5 %** |
| Part nocturne (`est_nuit = 1`) | **3,1 %** |
| Montant médian | **122,88 MAD** (vs **140,39 MAD** pour les transactions légitimes) |
| Répartition pays | `FR`: 39, `AE`: 29, `TR`: 23, `ES`: 23, `US`: 8, `MA`: 5 |
| Répartition canaux | `carte_presente`: 54, `mobile`: 26, `en_ligne`: 25, `distributeur`: 22 |

**Diagnostic** : Isolation Forest pénalise massivement des **achats de jour normaux à l'étranger** (montants inférieurs à la médiane légitime).

## 3. Expériences isolées sur la pondération `β`

| Config | `valid` PR-AUC | `valid` ROC-AUC | `test` PR-AUC | `test` ROC-AUC | `test` Top-322 (VP/FP) | `test` R=80 % (alertes/FP) | `test` seuil 7,6 (alertes/VP/FP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `β = 0 %` (`α = 1,00`) | **0,8367** | **0,9871** | **0,7550** | **0,9748** | 96 / 226 | 357 / 259 | 194 / 90 / 104 |
| `β = 2 %` (`α = 0,98`) | 0,8350 | 0,9806 | 0,7541 | 0,9679 | 96 / 226 | 359 / 261 | 233 / 92 / 141 |
| `β = 3 %` (`α = 0,97`) | 0,8345 | 0,9797 | 0,7544 | 0,9669 | 96 / 226 | 353 / 255 | 255 / 94 / 161 |
| `β = 5 %` (`α = 0,95`, prod.) | 0,8336 | 0,9786 | 0,7548 | 0,9659 | **97 / 225** | **341 / 243** | 322 / 97 / 225 |

## 4. Conclusion

- Sur ce jeu de données, Isolation Forest **dégrade systématiquement la ROC-AUC** sur mai (`0,9871 → 0,9786`) et juin (`0,9748 → 0,9659`), sans gain net en PR-AUC (`0,7550` vs `0,7548`).
- Au seuil actuel `7,6`, `β = 5 %` ajoute **121 faux positifs pour 7 fraudes supplémentaires** (précision marginale de 5,5 %).
- **Décision Phase 3** : aucun changement en production (`α = 0,95` conservé). À évaluer en Phase 4 avec `β = 0 %` ou un filtrage conditionnel (ex. plancher de `P_fraude` avant d'appliquer l'anomalie) sur un jeu de test indépendant.
