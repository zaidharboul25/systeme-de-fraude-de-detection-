# Architecture de production — Vigie Fraude (Phase 4)

## 1. Architecture conteneurisée

| Service | Rôle | Réseau (prod) | Ports hôte (dev) | Ports hôte (prod) | Utilisateur |
|---|---|---|---|---|---|
| `proxy` (`caddy:2-alpine`) | Terminaison TLS, en-têtes sécurité, routage `/api/*` → API, `/*` → Streamlit | `frontend` | — | `80`, `443` | Caddy |
| `app` (Streamlit) | Interface analyste / superviseur / admin | `frontend` | `127.0.0.1:8501` | Aucun | `app` (non-root) |
| `api` (FastAPI / Uvicorn) | API REST, RBAC, JWT, inférence & explicabilité | `frontend`, `backend` | `127.0.0.1:8000` | Aucun | `app` (non-root) |
| `mlflow` (MLflow server) | Registre & suivi des modèles | `backend` (`internal: true`) | `127.0.0.1:5000` | Aucun | `1000:1000` |
| `db` (`postgres:17-alpine`) | Base relationnelle persistante | `backend` (`internal: true`) | Aucun | Aucun | `postgres` |

## 2. Sondes de santé

- `GET /health` (**vivacité**) : processus actif + `SELECT 1` sur la base (HTTP 200).
- `GET /ready` (**disponibilité**) : vérifie la base **et** que le modèle champion est réellement chargé en mémoire (HTTP 200 si prêt, HTTP 503 sinon).
- `mlflow` : `http://localhost:5000/health` (dans `docker-compose.yml`).
- `app` : `http://localhost:8501/_stcore/health` (dans `docker-compose.yml`).
- `db` : `pg_isready -U fraude`.

## 3. Volumes persistants

- `db` : données PostgreSQL (`/var/lib/postgresql/data`).
- `mlflow` : base SQLite et artefacts MLflow (`/mlflow`).
- `caddy_data`, `caddy_config` : certificats TLS et état Caddy (en surcharge prod).
- Montages hôte en lecture seule sur `api` : `data/processed`, `data/samples`, `models`, `reports`, `dvc.lock`.
