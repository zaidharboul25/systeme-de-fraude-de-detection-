# Explicabilité de l'ensemble et de la composante d'anomalie (M2)

## 1. Formule exacte du score final

Implémentation vérifiée dans `src/fraud_detection/models/bundle.py` :

```text
score_risque = 100 × (α × P_fraude + β × A_normalise)
```

avec `β = 1 − α`.

### Paramètres du champion actuel (MLflow v7, `1.0.0+c1b2c91d`)

| Composante | Valeur |
|---|---|
| XGBoost (`xgboost_sans_ponderation`) | poids **40 %** |
| Forêt aléatoire (`random_forest`) | poids **40 %** |
| Réseau Keras (`reseau_keras`) | poids **20 %** |
| Pondération fraude (`α`) | **0,95** |
| Pondération anomalie (`β`) | **0,05** |
| Seuil `moyen` (alerte) | **7,6** |
| Seuil `eleve` | **12,6** |
| Seuil `critique` | **67,9** |
| Bornes Isolation Forest (`low`, `high`) | **`[0,4231, 0,6133]`** |

## 2. Normalisation du score d'anomalie

Le score brut est `-anomaly.score_samples(z)` (où `z` est la ligne transformée par `preprocessor` : variables numériques standardisées + catégorielles encodées One-Hot). Il est normalisé linéairement et borné dans `[0, 1]` :

```text
A_normalise = clip((brut − low) / (high − low), 0, 1)
```

**Important** : il n'existe **pas** de seuil autonome d'anomalie dans le moteur de score. Une alerte est déclenchée dès que la **somme pondérée** atteint `seuil_moyen`.

## 3. Impact mesuré sur juin 2026 (champion v7)

Source vérifiée : `reports/phase2_audit_metrics.json`.

- **322 alertes** au total (97 fraudes, 225 faux positifs).
- **187 alertes** franchissent le seuil avec la seule composante fraude (`100 × 0,95 × P_fraude ≥ 7,6`) → **89 fraudes**.
- **135 alertes** franchissent le seuil **uniquement grâce à la composante d'anomalie** → **8 fraudes**, **127 faux positifs** (précision : **5,93 %**).
- Dans ces 135 alertes, la composante d'anomalie apporte en médiane **35,6 %** du score final.

## 4. Explicabilité exposée dans l'API et Streamlit

La fonction `explain_decision()` (`src/fraud_detection/services/alerts.py`) ajoute le champ `explication_decision` à `GET /api/v1/alerts/{id}` (contrat API rétrocompatible, aucune migration de base nécessaire) :

- `contribution_fraude` : `100 × α × P_fraude` (points sur 100) ;
- `contribution_anomalie` : `100 × β × A_normalise` (points sur 100) ;
- `part_anomalie` : fraction du score final due à l'anomalie ;
- `seuil_moyen` : seuil effectif de l'analyse ;
- `alerte_sans_anomalie` : `True` si la contribution fraude seule atteint `seuil_moyen` ;
- `declenchee_par_anomalie` : `True` si l'alerte n'existe que grâce à l'anomalie ;
- `bornes_anomalie` & `score_anomalie_brut_estime` : lus depuis le bundle actif lorsque sa version correspond à celle de l'alerte (sans modifier le contrat JSON de `Run.configuration`) ;
- `resume` : explication lisible en français distinguant explicitement la **prédiction supervisée** de la **règle de fusion**.

## 5. Distinction stricte

- Les probabilités XGBoost / Random Forest / Keras sont des **estimations statistiques** de fraude.
- Les valeurs Shapley (`facteurs`) décrivent la **contribution mathématique** de chaque variable au vote (en log-odds), **pas une causalité**.
- `explication_decision` est une **décomposition algébrique exacte** des scores enregistrés.
- Aucune importance de variable n'est inventée pour l'Isolation Forest (qui n'a pas de contributions locales SHAP calculées ici).
