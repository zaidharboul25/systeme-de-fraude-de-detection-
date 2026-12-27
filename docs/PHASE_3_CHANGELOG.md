# Vigie Fraude — Phase 3 Changelog

Date : 26/12/2026

## Travaux réalisés (expérimentaux & documentaires — aucune modification des artefacts de production)

- **Expériences isolées (`reports/phase3_experiment_metrics.json`)** :
  - Profilage des **127 faux positifs** déclenchés uniquement par l'anomalie sur juin (96,1 % hors Maroc, 94,5 % hors ville, montant médian 122,88 MAD).
  - Balayage contrôlé du poids d'anomalie `β ∈ {0 %, 2 %, 3 %, 5 %}` sur `valid` (mai) et `test` (juin).
  - Audit de calibration par membre et par segment (`domestic_MA`, `foreign_non_MA`, `night`, `day`), comparaison Platt vs Isotonique ajustés sur mai.
  - Matrice analytique complète des seuils (`α = 0,95` actuel vs `α = 1,00` expérimental).
  - Benchmarks de chargement, latence unitaire/lot et empreinte `.venv`.
- **Audit sécurité** : revue statique de `Dockerfile`, `docker-compose.yml`, `api/main.py`, `config.py` et `requirements.txt`.
- **Documentation créée** :
  - `docs/MODEL_OPTIMIZATION.md`
  - `docs/ANOMALY_ANALYSIS.md`
  - `docs/PROBABILITY_CALIBRATION.md`
  - `docs/SECURITY_HARDENING.md`
  - `docs/PERFORMANCE_BENCHMARKS.md`
  - `docs/PHASE_3_CHANGELOG.md`

## Invariants strictement préservés
- Champion MLflow inchangé : **v7** (`1.0.0+c1b2c91d`).
- Poids de l'ensemble inchangés : **40 / 40 / 20**.
- Pondération anomalie inchangée : **α = 0,95, β = 0,05**.
- Seuils inchangés : **7,6 / 12,6 / 67,9**.
- Aucun réentraînement ni `dvc repro` exécuté.
- Artefacts protégés (`bundle.joblib`, `champion.joblib`, `bundle_v1.joblib`) intacts.
