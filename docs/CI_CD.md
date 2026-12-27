# Pipeline CI/CD et qualité (Phase 4)

Fichier : `.github/workflows/ci.yml`.

## 1. Jobs configurés

1. **`qualite`** :
   - Installation `requirements-dev.txt` + package editable (`--no-deps -e .`).
   - `ruff check .` (linting).
   - `ruff format --check src app tests` (formatage).
   - `pytest` (suite complète de tests unitaires, API, intégration, explicabilité et sondes santé).
   - `dvc dag` (cohérence de `dvc.yaml`).
2. **`securite_deps`** :
   - Scan des vulnérabilités connues avec `pip-audit -r requirements.txt` (en mode informatif `continue-on-error: true`).
3. **`validation_infra`** :
   - Validation de `docker-compose.yml` et `docker-compose.prod.yml` (`docker compose config -q`) avec des variables factices CI (aucun vrai secret).
   - Validation du build `docker build -t vigie-fraude:ci .`.

## 2. Protection des artefacts & secrets

- Aucun déploiement automatique en production.
- Aucun commit de `.env`, `var/`, `mlflow.db`, `mlruns/`, ni des binaires `*.joblib`.
- Les jobs CI sont en `permissions: {contents: read}`.

## 3. Validation manuelle locale

```powershell
.\.venv\Scripts\ruff.exe check src app tests
.\.venv\Scripts\python.exe -m pytest -q
docker compose -f docker-compose.yml -f docker-compose.prod.yml config -q
```
