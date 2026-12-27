# Recommandations issues du stress test extrême

Toutes les recommandations ci-dessous sont **différées** (aucune modification du champion v7, des poids ou des seuils).

## Priorité haute (prérequis mise en production réelle)

1. **Acquérir un jeu de test indépendant post-juin 2026** avec vrais labels confirmés (voir `docs/INDEPENDENT_TEST_PROTOCOL.md`).
2. **Corriger la saturation hors distribution de Keras** : remplacer `StandardScaler` par `RobustScaler` ou borner les z-scores (`[-6, +6]`) / `log1p` sur les ratios lors d'un futur réentraînement.
3. **Auditer et réduire la dépendance extrême à `hors_ville_client`** (94,89 % de changements de niveau lors de l'inversion sur juin).
4. **Réévaluer la pondération d'anomalie (`β = 0 %` vs `5 %`)** ou ajouter un plancher minimal de probabilité fraude avant déclenchement d'alerte (127 faux positifs en juin, 96,1 % hors Maroc).
5. **Valider en conditions réelles** le durcissement Docker `docker-compose.prod.yml` (MLflow non-root isolé + Caddy TLS).

## Priorité moyenne (qualité opérationnelle)

6. **Exposer l'indicateur de désaccord inter-modèles** (`max − min`) dans la vue Alerte (consensus unanime = 90,5 % de précision ; Keras seul haut = 0/5 fraudes).
7. **Corriger les 2 `FutureWarning` pandas** observés dans `src/fraud_detection/data/schema.py` (assignation `bool` sur `duplicated[ok]` et `.fillna(False)`).
8. **Exporter Keras en ONNX** et séparer `requirements-ui.txt` pour réduire l'image Docker (~4,86 GB) et augmenter le débit unitaire (~5,5 RPS/processus).
