# Gestion des valeurs extrêmes et hors distribution (Phase 3.5)

## 1. Cause identifiée (audit `T003789` / `333 355,82 MAD`)

Avec `StandardScaler` + réseau dense `ReLU` :
- `ratio_montant_categorie = 200,0` (écrêté) → **`z = +89,89 σ`**
- `ratio_montant_client = 100,0` (écrêté) → **`z = +16,45 σ`**
- `log_montant = 12,72` → **`z = +6,71 σ`**

Les modèles d'arbres (XGBoost, Random Forest) sont bornés par leurs seuils de coupure d'apprentissage. Keras extrapole linéairement et sature sa sortie sigmoïde à **`1,0`**.

## 2. Alerte hors distribution ajoutée (lecture seule)

La fonction `detect_extreme_values()` (`src/fraud_detection/services/pipeline.py`) :
- inspecte les 17 variables numériques standardisées **sans modifier aucune entrée ni probabilité** ;
- signale toute variable avec `|z| ≥ 6,0` ou atteignant une borne de clipping (`ratio_montant_categorie ≥ 200`, `ratio_montant_client ≥ 100`) ;
- retourne ces alertes dans les champs additifs `variables.resultat.hors_distribution`, `explication.resultat.hors_distribution` et `alertes_hors_distribution`.

**Note importante** : une valeur hors distribution ou une saturation neuronale **ne constitue pas une preuve de fraude** ; elle indique simplement que la prédiction s'écarte de la zone observée à l'entraînement.

## 3. Pistes nécessitant un futur réentraînement (différées)

- Remplacer `StandardScaler` par `RobustScaler` ou borner les z-scores (ex. `[-6, +6]`) avant Keras.
- Appliquer une transformation `log1p` sur `ratio_montant_categorie` et `ratio_montant_client`.
