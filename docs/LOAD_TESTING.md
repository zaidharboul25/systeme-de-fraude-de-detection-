# Tests de charge et latence (Phase 4)

Source vérifiée : `reports/phase4_load_test.json` (champion v7 `1.0.0+c1b2c91d`, Windows Python 3.12.10, CPU uniquement, lecture seule).

## 1. Chargement à froid

- `joblib.load("models/champion.joblib")` : **12 921,3 ms** (~12,9 s).
- Atténué au démarrage de l'API par le thread `preload()` ; la nouvelle sonde `/ready` retourne HTTP `503` tant que le chargement n'est pas terminé, puis HTTP `200`.

## 2. Tests de concurrence (inférence unitaire `bundle.score`)

| Workers | Requêtes | Erreurs | Taux d'erreur | Débit (RPS) | Médiane (ms) | P95 (ms) | P99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 0 | 0,0 % | 4,92 | 189,62 | 245,39 | 286,81 |
| 4 | 40 | 0 | 0,0 % | 5,37 | 743,63 | 831,22 | 923,44 |
| 8 | 40 | 0 | 0,0 % | 5,58 | 1 417,38 | 1 630,22 | 1 673,51 |

## 3. Enseignements

- **Fiabilité** : 0 erreur sur 100 requêtes concurrentes (thread-safe).
- **Goulot d'étranglement** : le débit unitaire plafonne à **~5,5 RPS** par processus (coût fixe d'appel Keras/ColumnTransformer + contention CPU/GIL).
- **Échelle recommandée en production** : privilégier le **scoring par lot** (`0,068 ms/tx` mesuré sur 8 297 transactions en Phase 3), plusieurs workers Uvicorn (`--workers N`), ou un export ONNX pour l'inférence unitaire temps réel.
