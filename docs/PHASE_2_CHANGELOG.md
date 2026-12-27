# Vigie Fraude — Phase 2 Changelog

Date : 26/12/2026

## Changements appliqués

### E1 — Interprétation rigoureuse des performances de l'ensemble
- Audit reproductible généré via `reports/phase2_audit_metrics.json` (lecture seule sur `champion.joblib` et `bundle_v1.joblib`).
- Comparaisons ajoutées à **seuils identiques**, **volumes d'alertes identiques (Top-K)**, **rappels cibles identiques** et **précisions cibles identiques**.
- Mise à jour de `docs/EVALUATION.md` et de la page Streamlit `app/views/model.py` pour distinguer :
  - le choix du seuil opérationnel (`9,0` vs `7,6`) ;
  - la qualité de classement (`PR-AUC` 0,763 vs 0,755) ;
  - la performance sur les données synthétiques (`test_genere`).

### E2 & M1 — Évaluation indépendante et généralisation client
- Inventaire complet des périodes et chevauchements clients dans `reports/phase2_audit_metrics.json`.
- Confirmation qu'**aucune période indépendante inutilisée** n'est disponible aujourd'hui.
- Confirmation que **99,916 %** des transactions de juin (8 290 / 8 297) appartiennent à des clients déjà vus à l'entraînement.
- Création de `docs/INDEPENDENT_TEST_PROTOCOL.md`.

### M2 — Explicabilité de la composante d'anomalie
- Ajout de `explain_decision()` dans `src/fraud_detection/services/alerts.py`.
- Exposition additive de `explication_decision` dans `GET /api/v1/alerts/{id}` (rétrocompatible, sans migration DB).
- Lecture des `bornes_anomalie` depuis le bundle actif lorsque sa version correspond à celle de l'alerte (préserve strictement le contrat JSON `Run.configuration`).
- Affichage de la décomposition fraude vs anomalie, du seuil moyen appliqué et de l'avertissement lorsque l'alerte est déclenchée uniquement par l'anomalie dans `app/views/alerts.py`.
- Création de `docs/ENSEMBLE_EXPLAINABILITY.md`.

## Invariants préservés
- Aucun réentraînement de modèle.
- Aucune exécution de `dvc repro`.
- Poids de l'ensemble inchangés : **40 % / 40 % / 20 %**.
- `α = 0,95`, `β = 0,05` et seuils du champion inchangés.
- Champion MLflow inchangé : **v7** (`1.0.0+c1b2c91d`).
- Artefacts protégés (`bundle.joblib`, `champion.joblib`, `bundle_v1.joblib`) non modifiés.
