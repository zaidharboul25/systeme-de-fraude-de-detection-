# Sécurité et exploitation

## Mesures en place

| Sujet | Mesure |
|---|---|
| Mots de passe | bcrypt, 10 caractères minimum, jamais renvoyés ni journalisés |
| Sessions | JWT signé, 8 h ; compte et rôle relus en base à chaque requête |
| Droits | Contrôlés par l'API, l'interface ne fait que masquer |
| Débit | 8 connexions par minute et par adresse e-mail, 300 requêtes par minute et par utilisateur |
| Fichiers | Extension, 20 Mo, 100 000 lignes, contrôle ligne par ligne |
| Export | Formules de tableur neutralisées, action journalisée |
| Erreurs | Format unique, sans détail interne ni valeur reçue |
| Données personnelles | Clients masqués pour le superviseur, journal d'audit sans donnée client |
| Assistant | Corpus fixe, question limitée à 500 caractères, aucun identifiant transmis au LLM, consignes contre l'injection |
| Secrets | `.env` hors de Git ; en production, l'API refuse de démarrer sans `JWT_SECRET` |

## Avant une mise en production

1. `APP_ENV=production`, `JWT_SECRET` d'au moins 32 caractères aléatoires, mots de passe propres à l'installation. Ceux qui commencent par `Demo-` sont refusés.
2. **HTTPS** : placer un proxy inverse (Caddy, Nginx, Traefik) devant l'application. Docker Compose n'expose les ports que sur la machine locale.
3. Limitation de débit partagée (Redis) si l'API tourne sur plusieurs processus : le compteur actuel est en mémoire.
4. Migrations de schéma avec Alembic : les tables sont aujourd'hui créées au démarrage.
5. Restreindre l'accès à MLflow et au stockage DVC : charger un modèle joblib ou pickle exécute du code. Ne jamais activer une version d'origine inconnue.

## Conservation

```powershell
fraud purge --jours 365
```

Supprime les lots importés depuis plus de 365 jours, avec leurs transactions, analyses et alertes. L'opération est définitive.

## Dépannage

| Message | Solution |
|---|---|
| Aucun modèle disponible | `dvc repro` ou `dvc pull` |
| L'API est injoignable | Démarrer l'API ; vérifier `API_URL` si elle n'est pas sur le port 8000 |
| Le registre MLflow n'est pas accessible | Vérifier `MLFLOW_TRACKING_URI` ; le modèle local reste utilisé |
| Ce lot a déjà été analysé | Normal : une seule analyse par lot |
