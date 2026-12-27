# Comprendre les scores

## Probabilité de fraude
La probabilité de fraude est estimée par un classifieur supervisé entraîné sur des transactions étiquetées, puis calibrée. Une probabilité de 80 % signifie que, parmi des opérations comparables, environ huit sur dix étaient des fraudes dans les données d'apprentissage. Ce n'est pas une preuve.

## Score d'anomalie
Le score d'anomalie est produit par une Isolation Forest, sans étiquette de fraude. Il mesure à quel point une opération est rare : 0 pour une opération courante, 1 pour une opération très atypique. Une opération atypique peut être parfaitement légitime.

## Score de risque
Le score de risque, sur 100, combine la probabilité de fraude et le score d'anomalie selon les pondérations alpha et bêta. Il sert à trier les alertes. Les deux composantes restent affichées séparément pour permettre une lecture critique.

## Niveaux de risque
Quatre niveaux existent : faible, moyen, élevé et critique. Aucune alerte n'est créée au niveau faible. Les seuils sont fixés sur une période de validation et peuvent être modifiés par un administrateur ; le changement ne s'applique qu'aux analyses suivantes.

## Facteurs contributifs
Les facteurs contributifs sont des valeurs SHAP. Une valeur positive augmente la probabilité estimée, une valeur négative la diminue. Ils expliquent le calcul du modèle, pas la cause réelle de l'opération.

## Limites du modèle
Le modèle est entraîné sur des données synthétiques. Il peut manquer des fraudes discrètes et signaler à tort des clients en voyage. Ses performances ne préjugent pas de résultats sur des données bancaires réelles.
