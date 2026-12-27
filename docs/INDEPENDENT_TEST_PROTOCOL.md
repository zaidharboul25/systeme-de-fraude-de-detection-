# Protocole de test indépendant (E2)

## 1. État des jeux de données disponibles

Audit réalisé le 26/12/2026 (source : `reports/phase2_audit_metrics.json`).

| Fichier | Lignes | Clients uniques | Période | Fraudes (prévalence) | Usage connu |
|---|---:|---:|---|---|---|
| `data/raw/transactions_50000.csv` | 50 000 | 5 000 | 2026-01-01 → 2026-06-30 | 750 (1,50 %) | Source complète |
| `data/processed/train.parquet` | 33 157 | 4 994 | 2026-01-01 → 2026-04-30 | 475 (1,43 %) | Entraînement, CV, calibration |
| `data/processed/valid.parquet` | 8 546 | 4 036 | 2026-05-01 → 2026-05-31 | 153 (1,79 %) | Pondération `alpha/beta` et seuils |
| `data/processed/test.parquet` | 8 297 | 4 072 | 2026-06-01 → 2026-06-30 | 122 (1,47 %) | Comparaisons répétées & promotion |
| `data/processed/train_genere.parquet` | 103 440 | 14 985 | 2026-01-01 → 2026-04-30 | 1 811 (1,75 %) | Ajout synthétique à l'apprentissage |
| `data/processed/test_genere.parquet` | 6 958 | 3 266 | 2026-06-01 → 2026-06-30 | 78 (1,12 %) | Test synthétique (même générateur) |
| `data/samples/transactions_juin_1.csv` | 3 972 | 2 723 | 2026-06-01 → 2026-06-15 | — | Sous-ensemble de juin |
| `data/samples/transactions_juin_2.csv` | 4 325 | 2 912 | 2026-06-16 → 2026-06-30 | — | Sous-ensemble de juin |
| `data/samples/transactions_nouvelles.csv` | 6 958 | 3 266 | 2026-06-01 → 2026-06-30 | — | Copie de `test_genere` |

## 2. Conclusion E2

**Aucune période indépendante inutilisée n'existe actuellement dans le dépôt.**

- Janvier–avril a servi à l'entraînement, à la validation croisée et à la calibration.
- Mai a servi au choix de `alpha/beta` et des seuils opérationnels.
- Juin a servi à plusieurs comparaisons successives et à la promotion du champion.
- `test_genere` est disjoint par client mais issu du même générateur synthétique que `train_genere`.

## 3. Protocole pour obtenir et évaluer un vrai jeu de test indépendant

1. **Collecte gelée** : extraire une période strictement postérieure à `2026-06-30` (ex. juillet–août 2026), idéalement issue de données réelles anonymisées ou de retours d'analystes validés.
2. **Séparation par client (M1)** : rapporter séparément :
   - les transactions de clients déjà observés ;
   - les transactions de clients strictement inédits (`id_client` absent de `train` et `train_genere`).
3. **Gel du pipeline** : n'ajuster ni les hyperparamètres, ni `alpha/beta`, ni les seuils, ni les variables sur ce nouveau jeu.
4. **Métriques obligatoires** :
   - nombre total de transactions, légitimes, fraudes et prévalence ;
   - matrice de confusion (`VP`, `FP`, `FN`, `VN`) ;
   - `Précision`, `Rappel`, `F1`, `PR-AUC`, `ROC-AUC`, `FPR`, `FNR` ;
   - comparaison **à volume d'alertes identique (Top-K)** et **à rappel identique** ;
   - ventilation par achats à l'étranger (`hors_pays = 1`) et par alertes déclenchées par l'anomalie seule.
5. **Traçabilité** : verrouiller l'empreinte SHA-256 du fichier de test avant toute exécution et ne l'utiliser qu'une seule fois pour la décision de mise en production.
