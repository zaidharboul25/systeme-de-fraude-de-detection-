# Sécurité MLflow (Phase 4)

## 1. Vulnérabilités identifiées dans la configuration initiale

1. `mlflow` tournait avec `user: root` dans `docker-compose.yml`.
2. Aucune authentification configurée sur le serveur MLflow.
3. Port `127.0.0.1:5000:5000` exposé sur l'hôte même en déploiement serveur.

## 2. Mesures appliquées (`docker-compose.prod.yml`)

- **Isolation réseau** : `mlflow` est placé uniquement sur le réseau Docker `backend` (`internal: true`), sans port publié vers l'hôte (`ports: !reset []`).
- **Exécution non-root** : `user: "1000:1000"` dans la surcharge de production (`docker-compose.yml` local est conservé inchangé pour ne pas casser un volume existant créé en `root`).
- **Variables préparées** : `MLFLOW_TRACKING_USERNAME` et `MLFLOW_TRACKING_PASSWORD` documentées dans `.env.example`.
- **Intégrité du registre** : le champion **v7** (`1.0.0+c1b2c91d`) et ses alias (`champion`, `challenger`) n'ont pas été modifiés.

## 3. Procédure avant activation de `user: "1000:1000"` sur un volume existant

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml run --rm --user root mlflow chown -R 1000:1000 /mlflow
```

## 4. Recommandation production réelle (différée)

Activer `mlflow server --app-name basic-auth` (ou placer MLflow derrière un proxy interne authentifié) avec rotation périodique des identifiants stockés dans un gestionnaire de secrets (Vault / AWS Secrets Manager / Azure Key Vault).
