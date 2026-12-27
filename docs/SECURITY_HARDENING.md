# Durcissement sécurité — Audit & recommandations (Phase 3)

Audit réalisé en lecture seule sur `Dockerfile`, `docker-compose.yml`, `src/fraud_detection/config.py`, `src/fraud_detection/api/main.py` et `requirements.txt`.

## 1. Contrôles déjà en place (vérifiés)

- **API utilisateur non-root** : `Dockerfile` crée l'utilisateur `app` et exécute `USER app`.
- **Gestion JWT stricte** : `Settings.signing_key()` refuse de démarrer en mode `production` sans `JWT_SECRET` (≥ 32 caractères).
- **Erreurs génériques** : les gestionnaires FastAPI ne renvoient ni mots de passe ni traces d'exécution au client.
- **Ports liés au loopback** : `mlflow` (`127.0.0.1:5000`), `api` (`127.0.0.1:8000`) et `app` (`127.0.0.1:8501`) ne sont pas exposés sur `0.0.0.0` côté hôte.
- **RBAC & rate limiting** : vérifiés par la suite `tests/test_api.py` (login rate-limité, matrice de rôles `analyste`/`superviseur`/`administrateur`).
- **Pas de fuite de secrets** : `.env`, `var/jwt.secret`, `mlflow.db` sont ignorés par `.gitignore`.

## 2. Points à durcir avant mise en production réelle (différés)

| Priorité | Composant | Constat | Recommandation |
|---|---|---|---|
| **Haute** | `mlflow` (`docker-compose.yml`) | Service lancé avec `user: root` et sans authentification | Retirer `user: root` (adapter les droits du volume), activer l'auth MLflow ou isoler sur un réseau Docker interne sans port hôte |
| **Haute** | HTTPS / TLS | HTTP en clair entre proxy/client et API/Streamlit | Placer un reverse proxy TLS (Nginx/Caddy/Traefik) en façade |
| **Moyenne** | `APP_ENV` | Valeur par défaut `development` dans `docker-compose.yml` | Forcer `APP_ENV=production` dans le déploiement et fournir `JWT_SECRET` via gestionnaire de secrets |
| **Moyenne** | `healthcheck` | Absent sur `mlflow` et `app` | Ajouter des `healthcheck` sur les deux services |
| **Basse** | Dépendances | Versions pinnées mais sans scan CVE automatisé | Ajouter `pip-audit` en CI |
