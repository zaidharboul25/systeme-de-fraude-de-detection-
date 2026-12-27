# Pipeline Demonstration Audit — `T003789` / `333 355,82 MAD`

**Date :** 26/12/2026  
**Mode :** Lecture seule stricte (aucun réentraînement, aucune écriture en base, aucun artefact modifié).  
**Transaction auditée :**
- Montant : `333 355,82 MAD`
- Horodatage : `2026-06-11T10:22:29`
- Client : `T003789` (ville de référence : **Tétouan**, segment : `standard`, âge : `38 ans`, inscrit le `2022-06-07`)
- Ville : `Tanger` · Catégorie : `restauration` · Canal : `carte_presente` · Pays : `France` (`FR`) · Carte : `inconnue`

---

## 1. Flux d'exécution vérifié (`src/fraud_detection/services/pipeline.py`)

Les **10 étapes** de `trace()` appellent les **vraies fonctions de production** et mesurent chacune leur durée réelle avec `perf_counter()` :

1. `reception` — sérialisation CSV et lecture via `read_file()`
2. `validation` — contrôle schéma/types/pays via `validate()`
3. `historique` — chargement du passé client (`known_history()`)
4. `variables` — `build_features()` + `bundle.preprocessor.transform()`
5. `modele` (×3) — inférence individuelle XGBoost, Random Forest, Keras
6. `anomalie` — `bundle.anomaly_score(x)` (Isolation Forest)
7. `fusion` — `bundle.score(x, alpha, thresholds)`
8. `explication` — `bundle.explain(x)` (Shapley par permutations)

## 2. Cohérence des entrées modèles

**Vérifié : OUI.** Dans `trace()`, `z = bundle.preprocessor.transform(x[FEATURES])` est calculé **une seule fois** sur les 22 variables et transmis **à l'identique** aux trois classifieurs et à Isolation Forest.

### Valeurs numériques extrêmes (cause racine de la saturation Keras)

| Variable | Valeur brute | Moyenne `train` | Écart-type `train` | Z-score |
|---|---:|---:|---:|---:|
| **`ratio_montant_categorie`** | **200,0** (clippé) | 1,4569 | 2,2086 | **`+89,89 σ`** |
| **`ratio_montant_client`** | **100,0** (clippé) | 2,0307 | 5,9545 | **`+16,45 σ`** |
| **`log_montant`** | **12,717** | 5,1346 | 1,1304 | **`+6,71 σ`** |
| `hors_ville_client` | 1,0 (`Tanger` ≠ `Tétouan`) | 0,0683 | 0,2522 | `+3,69 σ` |
| `hors_pays` | 1,0 (`FR`) | 0,0742 | 0,2620 | `+3,53 σ` |
| `nb_historique` | 6,0 | 3,4944 | 2,8751 | `+0,87 σ` |

## 3. Analyse des prédictions individuelles & calibration (champion v7)

Reproduit avec `models/champion.joblib` et l'historique de référence (6 transactions de `T003789` de janvier à mai 2026 : `59,12` à `293,76 MAD`) :

| Modèle | Poids | Probabilité brute | Logit brut (clippé) | Coef. Platt | Intercept Platt | Prob. calibrée (audit) | Prob. calibrée (observée démo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (`xgboost_sans_ponderation`) | 40 % | 0,4013 | −0,4001 | 1,0428 | +0,4406 | **50,6 %** | 46,1 % |
| Random Forest (`random_forest`) | 40 % | 0,3579 | −0,5846 | 1,6572 | −0,5171 | **18,5 %** | 9,6 % |
| Keras (`reseau_keras`) | 20 % | **1,0000** | **+13,8155** | 0,8675 | +0,0685 | **100,0 %** | 100,0 % |

### Pourquoi Keras = 100 % et Random Forest = 9,6 % / 18,5 % ?

- **Ce n'est PAS un bug de prétraitement ni une incohérence de vecteur.**
- Les couches `Dense` / `ReLU` de **Keras extrapolent linéairement** face aux z-scores extrêmes (`+89,9 σ` sur `ratio_montant_categorie`, `+16,5 σ` sur `ratio_montant_client`). La sortie sigmoïde **sature à `1,0`**.
- Les modèles d'arbres (**Random Forest** et **XGBoost**) sont **bornés par leurs seuils de coupure d'apprentissage** : `200,0` tombe dans la même feuille que tout ratio élevé vu à l'entraînement, produisant des probabilités brutes modérées (`0,358` et `0,401`).
- De plus, le calibrateur Platt de Random Forest possède une pente raide (`coef = 1,6572`) et un intercept négatif (`−0,5171`), ce qui abaisse sa probabilité calibrée (`0,358 → 0,185`).

## 4. Analyse de l'anomalie (Isolation Forest)

- Bornes de normalisation : `[0,423118, 0,613343]`.
- Score brut sur la transaction auditée (avec 6 tx d'historique) : **`0,600622`** → ratio normalisé **`0,9331` (93,3 %)**.
- Un écart de contexte historique (ou `0` / moins d'opérations connues en base) pousse le score brut au-delà de `0,613343`, où `np.clip(..., 0, 1)` le sature à **`100,0 %`**.

## 5. Vérification du calcul de l'ensemble et du score final

- Moyenne pondérée (audit) : `0,4 × 0,5058 + 0,4 × 0,1845 + 0,2 × 1,0000 = 0,4761` (**47,6 %**).
- Après calibrateur externe du bundle (`coef = 1,1012`, `intercept = +0,2358`) : **`0,5326` (53,3 %)**.
- Fusion linéaire (`α = 0,95`, `β = 0,05`) : `100 × (0,95 × 0,5326 + 0,05 × 0,9331) = 50,60 + 4,67 = 55,27` → niveau **Élevé** (entre `12,6` et `67,9`).
- Dans la démo observée : `score = 50/100`, ce qui correspond exactement au niveau **Élevé** (`12,6 ≤ 50 < 67,9`).

## 6. Écart entre transaction importée (`Critique`) et pipeline live (`Élevé`)

1. `T003789` / `333 355,82 MAD` n'est pas présent dans `var/fraud.db` local (0 correspondance ; `var/fraud.db` utilise en outre le schéma antérieur sans la colonne `analyses.modeles`, migré automatiquement par `init_db()` au démarrage de l'API).
2. Causes possibles de l'écart `Critique` vs `Élevé` (lors d'un import antérieur en base) :
   - **Différence d'historique client** entre le moment de l'import du lot et le replay en direct (ex. opérations plus nombreuses déjà présentes en base).
   - **Différence de version de modèle ou de seuils** actifs au moment de l'import (ex. `bundle_v1` vs champion `v7`).

## 7. Mesures de performance & inférences redondantes

- `bundle.score(x)` (chaud) : **`183,84 ms`**
- `bundle.explain(x)` (chaud, Shapley 4 rounds par permutations) : **`191,24 ms`**
- **Redondance identifiée dans `pipeline.py` :**
  1. L'étape `modele` exécute les 3 modèles une première fois (`model.predict_proba(z)`).
  2. L'étape `anomalie` rappelle `preprocessor.transform(x)` + Isolation Forest.
  3. L'étape `fusion` appelle `bundle.score(x, ...)` — **réexécutant le prétraitement, les 3 modèles et Isolation Forest une seconde fois**.
  4. L'étape `explication` appelle `bundle.explain(x)` → `shapley()`, qui réévalue `fraud_probability()` sur plusieurs centaines de permutations.
- Cette redondance explique directement la latence totale observée (**~611 ms**).

## 8. Principaux facteurs Shapley (audit)

1. `Montant par rapport à la catégorie` : `+4,21` (log-odds)
2. `Ville différente de celle du client` : `+3,69`
3. `Montant de l'opération` : `+2,31`
4. `Montant par rapport aux habitudes du client` : `+0,41`
5. `Opération hors du Maroc` : `+0,28`
6. `Pays de l'opération` : `+0,13`

*(Ces valeurs expliquent le calcul mathématique du vote, pas la causalité réelle.)*

## 9. Anomalies identifiées & recommandations (non appliquées)

| Priorité | Constat | Recommandation |
|---|---|---|
| **Haute** | Saturation Keras à `100 %` sur z-scores extrêmes (`+89,9 σ`) | Remplacer `StandardScaler` par `RobustScaler` / clipping des z-scores (ex. `[-6, +6]`) ou `log1p` sur les ratios lors d'un futur réentraînement |
| **Moyenne** | Inférence redondante dans `pipeline.trace()` | Réutiliser les sorties déjà calculées à l'étape `modele` / `anomalie` au lieu de rappeler `bundle.score(x)` |
| **Moyenne** | Absence de mise en garde UI en cas de valeur hors distribution | Signaler à l'analyste lorsqu'un ratio atteint sa borne de clipping (`ratio_montant_categorie = 200` ou `ratio_montant_client = 100`) |
| **Basse** | Divergence possible de schéma `var/fraud.db` sans `modeles` | S'assurer qu'un démarrage API (`init_db()`) a migré la base locale avant une requête SQL directe |
