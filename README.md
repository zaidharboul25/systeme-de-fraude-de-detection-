# Vigie Fraude : détection intelligente des fraudes

Projet 04. L'application importe des transactions, estime leur risque de fraude, crée des alertes expliquées et suit les décisions des analystes. Les scores orientent l'examen : ils ne prouvent pas une fraude et ne bloquent aucune transaction.

Le score combine **XGBoost, une forêt aléatoire et un réseau Keras**, complétés par une Isolation Forest.

| Mesure sur juin 2026, période exclue de l'entraînement | Vote des trois modèles | Baseline par règles |
|---|---|---|
| PR-AUC | **0,75** | 0,11 |
| Fraudes détectées au seuil « moyen » | **80 %** (97 sur 122) | |
| Précision des alertes critiques | **96 %** (71 sur 74) | |

Les données sont synthétiques : ces résultats ne valent pas pour des données bancaires réelles. Détails et limites : [docs/EVALUATION.md](docs/EVALUATION.md).

## Démarrage rapide (Windows, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
copy .env.example .env
dvc repro
fraud demo
```

`dvc repro` ne recalcule que ce qui a changé. `fraud demo` crée les comptes de démonstration et analyse la première quinzaine de juin. Lancez ensuite l'API et l'interface dans deux terminaux :

```powershell
uvicorn fraud_detection.api.main:app --port 8000
```
```powershell
streamlit run app/main.py
```

| Service | Adresse |
|---|---|
| Application | http://localhost:8501 |
| Documentation OpenAPI | http://localhost:8000/docs |
| MLflow, après `mlflow ui --backend-store-uri sqlite:///mlflow.db` | http://localhost:5000 |

Les comptes sont `admin@demo.ma`, `analyste@demo.ma` et `superviseur@demo.ma`. Leurs mots de passe sont dans `.env`.

### Démonstration conseillée

1. Se connecter en analyste, puis importer `data/samples/exemple_avec_erreurs.csv` : le contrôle détaille chaque rejet.
2. Importer `data/samples/transactions_juin_2.csv` et lancer l'analyse.
3. Ouvrir une alerte critique, lire ses facteurs, la confirmer avec un commentaire.
4. Interroger l'assistant à propos de cette alerte.
5. Ouvrir **Pipeline**, onglet Démonstration en direct : choisir une transaction, puis « Exécuter le pipeline ».
6. Se connecter en administrateur, changer un seuil ou la version du modèle.

## Démarrage avec Docker et PostgreSQL

Renseignez `POSTGRES_PASSWORD` dans `.env`, produisez le modèle avec `dvc repro`, puis :

```powershell
docker compose up --build
```

Pour y charger la démonstration : `docker compose exec api fraud demo`. Le MLflow de Docker est vide au départ, il est distinct du MLflow local. Pour y enregistrer les modèles, conteneurs démarrés :

```powershell
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
dvc repro --force
Remove-Item Env:MLFLOW_TRACKING_URI
```

Dans MLflow, cliquez sur **Model training** en haut à gauche : le mode GenAI, actif par défaut, masque le menu Models.

## Structure

```
app/                      Interface Streamlit, qui passe uniquement par l'API
  main.py                 Connexion, navigation selon le rôle
  ui/                     Client HTTP, thème, graphiques
  views/                  Tableau de bord, alertes, import, assistant, historique, modèle, administration
src/fraud_detection/
  data/                   Lecture et validation (communes au pipeline et à l'API)
  features/               Variables explicatives, sans fuite temporelle
  models/                 Vote XGBoost + forêt + Keras, entraînement, artefact de scoring, métriques, dérive
  pipeline/               Étapes DVC : prepare, generate, featurize, train, evaluate, compare, register
  db/                     Schéma relationnel et connexion
  services/               Règles métier : comptes, import, analyse, alertes, KPI, modèle, assistant
  api/                    FastAPI : endpoints, schémas, droits
data/raw                  Sources, suivies par DVC
data/synthetic            Données générées pour l'entraînement
data/samples              Fichiers à importer pour la démonstration
knowledge_base/           Documents autorisés de l'assistant
reports/                  Évaluation, métriques et courbes
docs/                     Cahier des charges, diagrammes UML, architecture, évaluation, sécurité
dvc.yaml, params.yaml     Pipeline et paramètres
```

## MLOps

```powershell
dvc dag
dvc metrics show
dvc params diff
dvc push
```

- **DVC** suit les données, les artefacts et les dépendances entre étapes. Le stockage par défaut est le dossier local `.dvc_storage`. Pour travailler en équipe : `dvc remote modify stockage_local url s3://...`.
- **MLflow** enregistre un run par entraînement et un run imbriqué par modèle candidat, puis versionne le modèle `fraud-detector`. L'alias `champion` n'est donné que si la PR-AUC et le gain sur la baseline dépassent les minimums de `params.yaml`, sans régression face au modèle de référence.
- Pour essayer un réglage : modifier `params.yaml`, lancer `dvc repro`, comparer dans MLflow, puis activer la version dans Administration.

`paysim.csv` et `creditcard.csv` ne sont ni utilisés par le modèle ni suivis par DVC, conformément à la note du jeu de données.

### Nouvelles données générées

L'étape `generate` crée de nouveaux clients et de nouvelles transactions (`data/synthetic`), réglés par la section `generation` de `params.yaml`. L'étape `compare` mesure le nouveau modèle face à `models/reference/bundle_v1.joblib`. L'application sert toujours `models/champion.joblib` : un modèle refusé ne remplace pas celui en place. Après une promotion, copiez le champion dans `models/reference/bundle_v1.joblib`, puis lancez `dvc add models/reference/bundle_v1.joblib` pour qu'il devienne la référence suivante.

Pour voir le système sur des données inédites, importez `data/samples/transactions_nouvelles.csv`.

## Tests

```powershell
pytest
ruff check .
```

Les tests génèrent leurs propres données et leur propre modèle. Ils couvrent la validation, l'absence de fuite, les scores, les droits par rôle, le cycle d'une alerte, l'assistant et chaque page de l'interface.

## Documentation

- [Architecture et correspondance avec le cahier des charges](docs/ARCHITECTURE.md)
- [Rapport d'évaluation](docs/EVALUATION.md)
- [Sécurité et exploitation](docs/SECURITE.md)
