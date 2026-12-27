# Cohérence de l'historique client (Phase 3.5)

## 1. Base de données faisant autorité par environnement

| Environnement | Base configurée (`config.py` / `docker-compose.yml`) |
|---|---|
| API locale (sans Docker) | `sqlite:///var/fraud.db` (sauf si `DATABASE_URL` est défini dans `.env`) |
| Streamlit local | Aucun accès direct : passe exclusivement par l'API HTTP |
| Docker Compose (`api`) | PostgreSQL `postgresql+psycopg://fraude:...@db:5432/fraude` (volume `db`) |
| Démonstration Pipeline (`trace()`) | Lit `data/processed/historique.parquet` + les transactions **antérieures** présentes dans la base active de l'API |

## 2. Explication de l'écart « 16 opérations vs 6 opérations » pour `T003789`

- `data/processed/historique.parquet` contient exactement **6 transactions** pour `T003789` (janvier à mai 2026 : `59,12` à `293,76 MAD`).
- Le `var/fraud.db` local contient **0 transaction** pour `T003789` (et utilise un schéma antérieur sans la colonne `analyses.modeles`, migré automatiquement par `init_db()` au démarrage de l'API).
- Lorsque la démonstration affichait **16 opérations**, elle s'exécutait sur une base contenant **10 transactions supplémentaires déjà importées** pour `T003789` (ex. dans PostgreSQL Docker ou un autre fichier SQLite).

## 3. Garanties vérifiées (`analysis.known_history` et `features/build.py`)

- Filtre temporel strict : `Transaction.ts <= until` en SQL, puis `ts < transaction_courante` dans `_behaviour()`.
- Exclusion de la transaction courante : `id_transaction != clean["id_transaction"].iloc[0]`.
- Déduplication : `.drop_duplicates("id_transaction")`.
- Tri déterministe : `np.argsort(key, kind="stable")`.
- Aucune transaction de démonstration n'est insérée automatiquement en base par `trace()`.
