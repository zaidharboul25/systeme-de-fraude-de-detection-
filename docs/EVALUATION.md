# Rapport d'évaluation

Le champion actuel est le **vote XGBoost + forêt aléatoire + Keras**, version `1.0.0+c1b2c91d`, présenté dans la première section. Les sections suivantes détaillent la première version du modèle, `1.0.0+613a282a`, qui sert de référence, puis les essais intermédiaires. Les fichiers `reports/evaluation.json` et `reports/entrainement.json` décrivent toujours le dernier modèle entraîné.

## Champion : vote de trois modèles

Chaque transaction est notée par trois modèles. Leurs probabilités sont calibrées, puis combinées par une moyenne pondérée, elle-même calibrée. Les poids maximisent la PR-AUC moyenne en validation croisée, avec une part minimale de 20 % par modèle. Ils sont choisis sur les mêmes plis que ceux qui servent à la mesure : la PR-AUC croisée du vote est donc légèrement optimiste.

| Modèle | Poids | PR-AUC croisée | PR-AUC sur juin |
|---|---|---|---|
| XGBoost | 40 % | 0,767 | 0,744 |
| Forêt aléatoire | 40 % | 0,768 | **0,755** |
| Réseau Keras (96 et 48 neurones) | 20 % | 0,754 | 0,732 |
| **Score final, avec anomalie** | | 0,776 (vote seul) | **0,755** |

| Test de juin, seuil moyen | Modèle | PR-AUC | Fraudes détectées | Fausses alertes |
|---|---|---|---|---|
| Données d'origine | Référence | **0,763** | **101 sur 122** | 318 |
| Données d'origine | Vote | 0,755 | 97 sur 122 | **225** |
| Nouveaux clients générés | Référence | 0,751 | 66 sur 78 | 290 |
| Nouveaux clients générés | Vote | **0,800** | 65 sur 78 | **129** |

- **Interprétation corrigée (Phase 2 — E1)** : la baisse de 29 % des fausses alertes sur juin (318 → 225) provient de l'utilisation de **seuils moyens différents** (`9,0` pour la référence v1, `7,6` pour le champion v7), correspondant à des rappels différents (82,8 % contre 79,5 %).
- **PR-AUC équivalente** sur les données d'origine : 0,763 (référence) contre 0,755 (vote), écart de −0,008 (IC 95 % : −0,031 à +0,012).
- **ROC-AUC** : 0,9674 (référence) contre 0,9659 (vote). **Score de Brier** : 0,00551 (référence) contre 0,00572 (vote).
- **Voyages légitimes** signalés à tort : 8 %, contre 77 % (142 opérations **synthétiques**, issues du même générateur que les données d'apprentissage ajoutées — ce qui avantage le vote).
- Le vote respecte la règle de promotion fixée avant l'entraînement (perte maximale de 0,01).
- Juin a servi à comparer plusieurs versions successives : **ce n'est plus un test indépendant**. Voir [INDEPENDENT_TEST_PROTOCOL.md](INDEPENDENT_TEST_PROTOCOL.md).

### Comparaison à points de fonctionnement équivalents (juin 2026, 8 297 transactions, 122 fraudes)

Source vérifiée : `reports/phase2_audit_metrics.json`.

| Volume d'alertes identique (Top-K) | Référence v1 (VP / FP / Précision / Rappel) | Champion v7 (VP / FP / Précision / Rappel) |
|---|---:|---:|
| Top 100 | 83 / 17 / 83,0 % / 68,0 % | 83 / 17 / 83,0 % / 68,0 % |
| Top 200 | 92 / 108 / 46,0 % / 75,4 % | 90 / 110 / 45,0 % / 73,8 % |
| Top 300 | 95 / 205 / 31,7 % / 77,9 % | 96 / 204 / 32,0 % / 78,7 % |
| Top 322 | 95 / 227 / 29,5 % / 77,9 % | 97 / 225 / 30,1 % / 79,5 % |
| Top 419 | 101 / 318 / 24,1 % / 82,8 % | 100 / 319 / 23,9 % / 82,0 % |

| Rappel cible | Référence v1 (seuil / alertes / FP) | Champion v7 (seuil / alertes / FP) |
|---|---:|---:|
| 70 % (86 VP) | 23,31 / 113 / 27 | 17,63 / 118 / 32 |
| 75 % (92 VP) | 14,11 / 176 / 84 | 9,22 / 235 / 143 |
| 80 % (98 VP) | 9,70 / 358 / 260 | 7,30 / 341 / 243 |
| 85 % (104 VP) | 8,59 / 456 / 352 | 6,08 / 462 / 358 |

Conclusion E1 : sur juin 2026, le vote **n'est pas globalement supérieur** en classement ni en rappel. Il offre une **gestion opérationnelle équivalente** à volume d'alertes comparable, et une amélioration marquée uniquement sur le jeu **synthétique** `test_genere` (PR-AUC 0,751 → 0,800, achats étrangers FPR 61,2 % → 26,1 %).

### Contribution de l'anomalie (M2 — juin 2026, champion v7)

Avec `α = 0,95`, `β = 0,05` et `seuil_moyen = 7,6` :
- **322 alertes** au total (97 fraudes).
- **187 alertes** atteignent le seuil avec la seule composante fraude (`100 × 0,95 × P_fraude ≥ 7,6`), dont **89 fraudes**.
- **135 alertes** dépassent le seuil **uniquement grâce à la composante d'anomalie**, dont **8 fraudes** et **127 faux positifs** (précision : **5,93 %**).
- Dans ces 135 alertes, la composante d'anomalie représente une part médiane de **35,6 %** du score final.

Voir [ENSEMBLE_EXPLAINABILITY.md](ENSEMBLE_EXPLAINABILITY.md) pour le détail du calcul et l'affichage dans les alertes.

### Généralisation aux nouveaux clients (M1)

| Chevauchement | Valeur mesurée |
|---|---:|
| Clients dans `train` (janv.–avr.) | 4 994 |
| Clients dans `test` (juin) | 4 072 (dont **4 068 déjà vus** dans `train`) |
| Transactions de juin issues de clients vus | **8 290 / 8 297 (99,916 %)** |
| Transactions de juin issues de clients inédits | 7 |
| Clients dans `test_genere` | 3 266 (0 en commun avec `train` et `train_genere`) |

**Achats à l'étranger (`hors_pays = 1`)** :
- Sur juin (611 opérations, 32 fraudes, 579 légitimes) : la référence v1 déclenche 296 alertes (22 VP, 274 FP, FPR 47,3 %, rappel 68,8 %), le champion v7 déclenche 215 alertes (17 VP, 198 FP, FPR 34,2 %, rappel 53,1 %).
- Sur `test_genere` (399 opérations, 20 fraudes, 379 légitimes, **synthétique**) : la référence v1 déclenche 244 alertes (12 VP, 232 FP, FPR 61,2 %, rappel 60,0 %), le champion v7 déclenche 109 alertes (10 VP, 99 FP, FPR 26,1 %, rappel 50,0 %).

> Le jeu `test_genere` est **disjoint par client** mais provient du même générateur synthétique que `train_genere`. Il ne doit pas être présenté comme un test indépendant en conditions réelles.

## Protocole

| Période | Usage | Transactions |
|---|---|---|
| Janvier à avril 2026 | Choix du modèle par validation croisée temporelle, entraînement, calibration | 33 157 |
| Mai 2026 | Pondération et seuils | 8 546 |
| Juin 2026 | Test final | 8297, dont 122 fraudes |

La fraude représente 1,5 % des transactions : la PR-AUC sert de critère principal, l'accuracy n'est pas utilisée.

## Première version : choix du modèle

| Candidat | PR-AUC moyenne | Écart-type |
|---|---|---|
| Forêt aléatoire | 0,762 | 0,048 |
| XGBoost pondéré (retenu) | 0,745 | 0,050 |
| XGBoost | 0,738 | 0,049 |
| XGBoost, sous-échantillonnage 1:10 | 0,630 | 0,105 |
| Régression logistique | 0,456 | 0,051 |

La forêt aléatoire obtient la meilleure moyenne. XGBoost est retenu parce que l'écart est inférieur à l'écart-type entre plis et que ses explications SHAP sont exactes et immédiates, alors que la forêt demande environ 0,1 s par transaction. Cette règle était écrite dans `params.yaml` (`preferred_kind`, `tolerance`) ; elle favorise aujourd'hui le vote. Le sous-échantillonnage dégrade les résultats.

## Première version : résultats sur le test

| Score | PR-AUC | ROC-AUC |
|---|---|---|
| Score de risque | **0,763** (IC 95 % : 0,69 à 0,83) | 0,967 |
| Probabilité seule | 0,761 | 0,976 |
| Anomalie seule | 0,148 | 0,883 |
| Baseline, cinq règles | 0,105 | 0,904 |

| À partir du niveau | Seuil | Alertes | Précision | Rappel | F1 |
|---|---|---|---|---|---|
| Moyen | 9,0 | 419 | 24 % | 83 % | 0,37 |
| Élevé | 14,0 | 178 | 52 % | 75 % | 0,61 |
| Critique | 68,6 | 77 | 95 % | 60 % | 0,73 |

Parmi les 100 scores les plus élevés, 83 % sont des fraudes.

![Courbe précision-rappel](../reports/plots/courbe_pr.png)
![Matrice de confusion](../reports/plots/matrice_confusion.png)

### Ce que l'Isolation Forest apporte

Sur ces données, presque rien en performance : sur mai, la meilleure PR-AUC est obtenue avec α = 1. Le poids retenu, α = 0,9, est le plus petit dont la perte reste sous 0,005. Il conserve un signal capable de réagir à des comportements absents des exemples étiquetés, à un coût négligeable. Ce bénéfice n'est pas démontré ici.

### Calibration (score de Brier : 0,0055)

| Probabilité prédite | Transactions | Moyenne prédite | Fraude observée |
|---|---|---|---|
| 0% à 1% | 7429 | 0,1 % | 0,1 % |
| 1% à 5% | 562 | 2,4 % | 3,4 % |
| 5% à 20% | 192 | 8,6 % | 4,2 % |
| 20% à 50% | 26 | 30,4 % | 19,2 % |
| 50% à 80% | 15 | 65,5 % | 73,3 % |
| 80% à 100% | 73 | 95,4 % | 95,9 % |

Les extrêmes sont fiables. Entre 5 % et 50 %, le modèle surestime le risque.

## Analyse des erreurs

- **Faux positifs (318)** : 86 % sont des opérations à l'étranger. Le modèle confond surtout voyageurs et fraudeurs ; une information de voyage déclaré serait la donnée la plus utile à ajouter.
- **Faux négatifs (21)** : montants et rythmes proches des habitudes, sans signal comportemental fort.

## Fuites de données écartées

1. **Catégorie incohérente avec le commerçant.** Dans 282 transactions, la catégorie diffère de celle du commerçant de référence, et les 282 sont des fraudes. C'est un artefact du générateur. La variable est exclue ; l'ajouter porterait la PR-AUC à 0,775, un gain trompeur.
2. **Secondes de l'horodatage.** Des fraudes tombent plus souvent sur une seconde nulle. Le modèle ne voit pas les secondes.
3. **Historique du client.** Seules les opérations strictement antérieures sont utilisées. Un test compare le calcul à une version naïve et vérifie que le futur ne modifie jamais le passé.
4. **`transactions_sale.jsonl`.** Toutes ses transactions figurent déjà dans le jeu principal. Il sert à tester la validation des données, jamais à mesurer le modèle.

## Réentraînement avec de nouvelles données

Version `1.0.0+b06cc7af`, comparée au champion par l'étape `compare` (`reports/comparaison.json`).

**Données ajoutées.** 103 440 transactions de 15 000 nouveaux clients, dont 1 811 fraudes, uniquement de janvier à avril. Leurs lois sont estimées sur les mois d'apprentissage d'origine ; elles ne reproduisent pas les deux artefacts décrits plus haut. Elles couvrent les cinq fraudes connues, la prise de contrôle de compte et le voyage légitime cohérent. Chaque ligne pèse 0,2, réglage choisi par validation croisée avant de regarder juin.

| Test de juin, seuil moyen | Modèle | PR-AUC | Fraudes détectées | Fausses alertes |
|---|---|---|---|---|
| Données d'origine | Référence | **0,763** | 101 sur 122 | 318 |
| Données d'origine | Nouveau | 0,746 | 100 sur 122 | **288** |
| Nouveaux clients générés | Référence | 0,751 | 66 sur 78 | 290 |
| Nouveaux clients générés | Nouveau | **0,786** | 67 sur 78 | **205** |

- **Données d'origine** : écart de PR-AUC de −0,017 (IC 95 % : −0,041 à +0,004). Pas de progrès démontré, plutôt un léger recul.
- **Voyages légitimes** : 44 % signalés à tort, contre 77 % (142 opérations).
- Le second test vient du même générateur que les données ajoutées : il avantage le nouveau modèle.

**Décision.** La règle de promotion refuse une perte supérieure à 0,01 sur le test d'origine. Le nouveau modèle est donc enregistré comme `challenger` et l'application a gardé la première version. Une administratrice ou un administrateur peut l'activer pour l'essayer.

**Enseignement.** En validation croisée, ces données semblaient aider (PR-AUC de 0,744 à 0,762) ; le test ne l'a pas confirmé. Des données simulées ajoutent peu d'information sur les fraudes d'origine, dont certaines, comme l'achat isolé à l'étranger, ressemblent aux achats légitimes. De vraies décisions d'analystes seraient plus utiles.

## Comparaison étendue à d'autres algorithmes

Version `1.0.0+a9ce7eee`, mêmes données que le réentraînement précédent, même validation croisée temporelle.

| Algorithme | PR-AUC moyenne | Écart-type |
|---|---|---|
| Forêt aléatoire | 0,768 | 0,049 |
| XGBoost (retenu) | 0,767 | 0,048 |
| XGBoost pondéré | 0,764 | 0,052 |
| Gradient boosting par histogrammes | 0,763 | 0,054 |
| Réseau de neurones | 0,752 | 0,046 |
| XGBoost, sous-échantillonnage 1:10 | 0,712 | 0,050 |
| Extra Trees | 0,709 | 0,058 |
| Arbre de décision | 0,655 | 0,055 |
| K plus proches voisins | 0,648 | 0,066 |
| Régression logistique | 0,472 | 0,052 |
| Bayes naïf | 0,205 | 0,052 |

Les cinq premiers sont à égalité, compte tenu de l'écart entre plis. Le même XGBoost est retenu : les résultats sur juin sont identiques à ceux de `1.0.0+b06cc7af` et le modèle servi n'a pas changé à ce stade. Le réseau de neurones, les plus proches voisins et Bayes naïf servent de comparaison seulement (`explicable: false`), car leurs alertes ne pourraient pas être expliquées par le calcul SHAP en place.

## Limites

- Données synthétiques, fraude simulée : aucune conclusion sur des données réelles.
- 122 fraudes dans le test, d'où un intervalle de confiance large.
- Six mois de données : ni saisonnalité annuelle, ni évolution des techniques de fraude.
- L'âge et le segment du client sont des variables du modèle. Un usage réel exigerait une analyse d'équité et une validation juridique.
- Les décisions des analystes sont conservées mais n'alimentent pas encore un réentraînement.
