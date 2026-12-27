# Test de stress qualité des données & intégrité temporelle

Source : `reports/stress_test_metrics.json` (`seed = 2026`, 1 050 transactions synthétiques contrôlées).

## 1. Transactions valides mais inhabituelles (950 lignes)

Toutes acceptées (**950 / 950**, 0 rejet) :

| Groupe | N | Score médian | Score P95 | Signalées (`moyen`) | Keras ≥ 99 % | Anomalie = 1,0 |
|---|---:|---:|---:|---:|---:|---:|
| `normal` | 500 | 2,22 | 3,93 | 1,4 % | 0,0 % | 0,0 % |
| `suspicious` | 250 | 20,51 | 32,21 | 100,0 % | 0,0 % | 100,0 % |
| `extreme` | 200 | 60,15 | 70,78 | 95,5 % | **70,0 %** | 0,0 % |

## 2. Lot défectueux (100 lignes, CSV)

- **Acceptées : 32** (dont avertissements tracés : `categorie_inconnue: 10`, `canal_inconnue: 10`, `pays_inconnu: 10`).
- **Rejetées : 68** :
  - `montant_non_positif` : 20 (`0` et `-50.0`)
  - `doublon` : 18
  - `montant_invalide` : 10
  - `date_invalide` : 10
  - `champ_obligatoire_manquant` : 10
- **Préservation B6 vérifiée** : l'identifiant `007` est resté `"007"` (jamais converti en `7.0`).

## 3. Contrôles anti-fuite (Phase E)

- Chevauchement `id_transaction` (`train/valid`, `train/test`, `valid/test`) : **0 / 0 / 0**.
- Ordre temporel strict : **vérifié** (`train < valid < test`).
- Variable artefact commerçant exclue : **vérifié**.
