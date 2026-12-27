# Architecture

```mermaid
flowchart LR
  U[Utilisateur] --> S[Streamlit]
  S -->|HTTP, JWT| A[FastAPI]
  A --> V[Validation Pandas]
  A --> F[Variables]
  F --> C[Vote : XGBoost, forêt aléatoire, Keras]
  F --> I[Isolation Forest]
  C --> R[Score, seuils, alertes]
  I --> R
  R --> D[(PostgreSQL ou SQLite)]
  A --> G[Assistant documentaire]
  subgraph Entraînement
    P[DVC : prepare, generate, featurize, train, evaluate, compare, register] --> M[(Registre MLflow)]
  end
  P -->|champion.joblib| C
  M -->|version choisie| C
```

L'interface n'accède ni à la base ni aux modèles. L'assistant n'intervient pas dans le score.

## Choix de conception

| Choix | Raison |
|---|---|
| Même code de variables à l'entraînement et dans l'API | Évite les écarts entre les deux ; un test vérifie l'égalité des résultats. |
| Passé du client = historique livré + lots déjà importés | Les fréquences et montants habituels restent corrects d'un lot à l'autre. |
| Un seul artefact `FraudBundle` | Prétraitement, modèles, calibration, poids et seuils changent toujours ensemble. |
| Vote de trois modèles | Trois familles différentes : arbres successifs, arbres indépendants, réseau de neurones. Chaque avis est calibré, enregistré et affiché. |
| Valeurs de Shapley sur le vote complet | L'explication porte sur la décision réelle, pas sur un seul des trois modèles. Calcul par permutations, face à une opération légitime typique. |
| Une analyse par lot | Évite les doublons dans les indicateurs et protège les décisions déjà prises. |
| SQLite par défaut, PostgreSQL avec Docker | Démarrage sans installation, même code SQLAlchemy. |
| Assistant TF-IDF et synthèse extractive | Fonctionne hors ligne, cite ses sources et n'invente pas. Un LLM local Ollama est possible. |

## Correspondance avec le cahier des charges

| ID | Fonction | Réalisation |
|---|---|---|
| F01 | Import | `POST /transactions/import` : CSV, Excel, JSONL |
| F02 | Validation | `data/schema.py` : colonnes, types, manquants, doublons, motif par ligne |
| F03 | Prétraitement | `features/build.py`, `make_preprocessor` |
| F04 | Classification | XGBoost (trois réglages) comparé à huit autres algorithmes et à des règles |
| F05 | Anomalies | Isolation Forest, affichée séparément de la probabilité |
| F06 | Score de risque | `100 × (α·P + β·A)`, poids et seuils fixés sur validation, modifiables |
| F07 | Alertes | Filtres, tri, pagination, détail |
| F08 | Suivi | Quatre statuts, transitions contrôlées, assignation, commentaires |
| F09 | Dashboard | `GET /dashboard/summary` et page Tableau de bord |
| F10 | Explication | Valeurs de Shapley du vote complet, regroupées par variable |
| F11 | Historique | Lots, analyses, décisions, journal d'audit |
| F12 | Export | CSV filtré, identifiants masqués pour le superviseur |

Les endpoints ajoutés aux neuf du cahier suivent les diagrammes de séquence : `auth/login`, `users`, `alerts/export` et `models/config`. S'y ajoutent `transactions/batches`, `models/drift` et `audit`.

## Page Pipeline

| Onglet | Source des informations |
|---|---|
| Schéma du système | Rapports du dernier entraînement et compteurs de la base |
| Démonstration en direct | `POST /pipeline/trace` : exécute lecture, validation, historique, variables, trois modèles, anomalie, score et explication avec le code de production. Durées mesurées, aucune écriture. |
| Traçabilité | `dvc.lock` : commandes, fichiers et empreintes MD5 |

Un test vérifie que rejouer une transaction importée redonne le score enregistré.

## Droits

| Action | Analyste | Superviseur | Administrateur |
|---|---|---|---|
| Consulter indicateurs, alertes et métriques | oui | oui, clients masqués | oui |
| Importer, analyser, décider, interroger l'assistant | oui | non | oui |
| Exécuter la démonstration du pipeline | oui | non | oui |
| Exporter | oui | oui, clients masqués | oui |
| Rouvrir une alerte résolue | non | non | oui |
| Gérer comptes, seuils et version du modèle | non | non | oui |

## Cycle d'une alerte

`À examiner` → `Confirmée` ou `Écartée` (commentaire obligatoire) → `Résolue`. Une alerte confirmée ou écartée peut revenir à l'examen.
