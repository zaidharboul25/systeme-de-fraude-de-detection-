# Guide de déploiement (Phase 4)

## 1. Développement local (sans Docker)

```powershell
.\.venv\Scripts\uvicorn.exe fraud_detection.api.main:app --reload --port 8000
.\.venv\Scripts\streamlit.exe run app/main.py --server.port 8501
```

Utilise SQLite (`var/fraud.db`), génère automatiquement une clé JWT locale dans `var/jwt.secret` si `JWT_SECRET` est vide.

## 2. Démonstration locale Docker

```bash
cp .env.example .env
# Renseigner POSTGRES_PASSWORD dans .env
docker compose up --build
```

Accès loopback uniquement :
- Interface Streamlit : `http://127.0.0.1:8501`
- API FastAPI : `http://127.0.0.1:8000` (`/health`, `/ready`)
- MLflow : `http://127.0.0.1:5000`

## 3. Déploiement durci (production avec Caddy TLS)

```bash
# Dans .env :
# APP_ENV=production
# JWT_SECRET=<secret aléatoire >= 32 caractères>
# POSTGRES_PASSWORD=<mot de passe fort>
# SITE_ADDRESS=fraude.votre-domaine.ma
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

En production :
- Seuls les ports `80/443` de **Caddy** (`deploy/Caddyfile`) sont exposés.
- `APP_ENV=production` refuse de démarrer si `JWT_SECRET` est absent ou < 32 caractères.
- `db`, `mlflow`, `api`, `app` ne publient aucun port vers l'hôte.
- La sonde `api` vérifie `/ready` (base + champion chargé).

## 4. Rotation des secrets

1. Générer un nouveau `JWT_SECRET` (≥ 32 caractères) : `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
2. Mettre à jour `.env` (ou le gestionnaire de secrets) et redémarrer `api` (`docker compose up -d api`). Les anciens tokens JWT deviennent immédiatement invalides (reconnexion requise).
3. Ne jamais versionner `.env` ni afficher ses valeurs dans les journaux.
