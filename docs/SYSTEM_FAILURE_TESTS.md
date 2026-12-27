# Tests de stress système et injection de pannes (Phases I & J)

Source : `reports/system_stress_metrics.json` (SQLite temporaire isolé, aucune écriture sur `var/fraud.db`).

## 1. Charge séquentielle (`/health`)

| Test | Requêtes | Erreurs | Débit (RPS) | Médiane | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `health_100` | 100 | 0 | 117,3 | 7,03 ms | 8,17 ms | 67,32 ms | 87,21 ms |
| `health_500` | 500 | 0 | 133,5 | 7,31 ms | 8,65 ms | 9,73 ms | 16,85 ms |
| `health_1000` | 1 000 | 0 | 130,8 | 7,26 ms | 9,93 ms | 13,21 ms | 65,30 ms |

## 2. Concurrence (`/ready`, 5 / 10 / 20 utilisateurs)

| Workers | Requêtes | Erreurs | Débit (RPS) | Médiane | P95 | P99 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 100 | 0 | 132,3 | 34,13 ms | 51,87 ms | 99,35 ms |
| 10 | 200 | 0 | 145,9 | 67,26 ms | 84,34 ms | 89,38 ms |
| 20 | 400 | 0 | 131,3 | 144,41 ms | 219,63 ms | 249,25 ms |

## 3. Flux d'entrées invalides (100 requêtes)

- `422 Unprocessable Entity` (payload invalide) : **50 / 50**.
- `401 Unauthorized` (sans token) : **50 / 50**.
- Erreurs `500` inattendues : **0**.

## 4. Injection de pannes

- JWT invalide → `401`, **aucune fuite de secret**.
- JWT expiré → `401`, **aucune fuite de secret**.
- Modèle absent (`_model_state.ready = False`) → `/ready` retourne **`503`** (`modele: non_charge`, `detail: FileNotFoundError`).
- Récupération après restauration du modèle → `/ready` retourne **`200`** (`statut: pret`, `version_modele: 1.0.0+c1b2c91d`).
- `APP_ENV=production` sans `JWT_SECRET` → `RuntimeError` immédiat au démarrage (**vérifié**).
