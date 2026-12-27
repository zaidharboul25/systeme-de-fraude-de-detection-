# Optimisation du pipeline d'inférence en direct (Phase 3.5)

Source vérifiée : `reports/phase3_5_bench_before.json` et `reports/phase3_5_bench_after.json` (15 répétitions, même transaction `T003789` / `333 355,82 MAD`, même modèle champion **v7**, SQLite en mémoire isolé).

## 1. Optimisations appliquées (`src/fraud_detection/services/pipeline.py`)

1. **Warmup exécuté une seule fois par version** (`_warmed_versions`) : auparavant, `trace()` appelait `bundle.score(...)` à chaque requête.
2. **Réutilisation directe des sorties** :
   - Les probabilités calibrées des 3 membres (`XGBoost`, `Random Forest`, `Keras`) sont conservées après l'étape `modele`.
   - Le score brut et normalisé d'Isolation Forest est calculé **une seule fois** à l'étape `anomalie` sur `z` déjà transformé.
   - L'étape `fusion` calcule directement la moyenne pondérée, la calibration externe, le `score_risque` et le `niveau` **sans rappeler `bundle.score(x)` ni `bundle.anomaly_score(x)`**.
3. **Étape `explication` inchangée** : conserve le calcul Shapley exact par permutations (`bundle.explain(x)`), dont le coût (~170 ms) est mesuré séparément.

## 2. Résultats mesurés (avant / après)

| Métrique | Avant | Après | Évolution |
|---|---:|---:|---:|
| **Temps total médian** | **756,86 ms** | **395,12 ms** | **−47,8 % (1,92×)** |
| **Temps total p95** | 816,37 ms | 444,73 ms | −45,5 % |
| **Temps total p99** | 840,79 ms | 447,87 ms | −46,7 % |
| Étape `fusion` (médiane) | **173,49 ms** | **0,03 ms** | **−99,98 %** |
| Étape `anomalie` (médiane) | 35,60 ms | 31,31 ms | −12,1 % |
| Étape `explication` (médiane) | 169,28 ms | 169,72 ms | inchangée (Shapley) |
| Appels `bundle.score()` par `trace()` | **2** | **0** | éliminés |
| Appels `bundle.anomaly_score()` par `trace()` | **3** | **0** (1× `score_samples`) | éliminés |
| `score_risque` produit | `55,26550517` | `55,26550522` | identique (`Δ = 4,5e-8`) |
| `niveau` produit | `eleve` | `eleve` | identique |
