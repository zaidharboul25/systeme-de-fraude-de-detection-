# Vigie Fraude — Phase 4 Changelog

Date : 26/12/2026

## Modifications appliquées

- **Sonde de disponibilité `/ready`** ([main.py](../src/fraud_detection/api/main.py)) :
  - `/health` conservé inchangé (vivacité + DB).
  - `/ready` vérifie la base ET le chargement effectif du modèle champion (`503` avant chargement ou en cas d'erreur, `200` une fois prêt).
  - Tests ajoutés : [test_health.py](../tests/test_health.py) (4 tests).
- **Surcharge production & reverse proxy** :
  - [docker-compose.prod.yml](../docker-compose.prod.yml) : réseau `backend` interne, `mlflow` non-root (`1000:1000`) sans port hôte, `APP_ENV=production`, `JWT_SECRET` obligatoire, sonde `/ready` sur `api`, Caddy en point d'entrée unique `80/443`.
  - [Caddyfile](../deploy/Caddyfile) : en-têtes sécurité, limite `20MB`, routage API (`/api/*`, `/health`, `/ready`) et Streamlit.
  - [docker-compose.yml](../docker-compose.yml) : ajout de `healthcheck` sur `mlflow` et `app` (local inchangé).
- **CI/CD & configuration** :
  - [.github/workflows/ci.yml](../.github/workflows/ci.yml) : ajout des jobs `securite_deps` (`pip-audit`) et `validation_infra` (`docker compose config`).
  - [.env.example](../.env.example) : documentation `SITE_ADDRESS` et `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`.
- **Tests de charge** :
  - `reports/phase4_load_test.json` (1, 4 et 8 workers, 0% d'erreur, ~5,5 RPS unitaire).
- **Documentation** :
  - `docs/PRODUCTION_ARCHITECTURE.md`, `docs/MLFLOW_SECURITY.md`, `docs/DEPLOYMENT_GUIDE.md`, `docs/DOCKER_OPTIMIZATION.md`, `docs/LOAD_TESTING.md`, `docs/CI_CD.md`, `docs/PHASE_4_CHANGELOG.md`.

## Invariants préservés
- Champion MLflow inchangé : **v7** (`1.0.0+c1b2c91d`).
- Poids de l'ensemble inchangés : **40 / 40 / 20**.
- Anomalie inchangée : **5 %** (`α = 0,95`, `β = 0,05`).
- Seuils inchangés : **7,6 / 12,6 / 67,9**.
- Artefacts protégés (`bundle.joblib`, `champion.joblib`, `bundle_v1.joblib`) intacts.
