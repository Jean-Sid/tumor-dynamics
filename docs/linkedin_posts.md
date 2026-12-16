# Posts LinkedIn (brouillons)

À publier **seulement les chiffres que vous aurez reproduits vous-même** (surtout côté FreeFEM++). Joindre les figures de `figures/`, jamais celles du PDF d'analyse (images tierces).

## Post 1 — Comprendre l'article (J1-J2)

Comment une tumeur envahit-elle les tissus sains ? Une hypothèse : elle s'acidifie son environnement.

J'ai repris un article de Quiroga et al. (2015) qui modélise cela par 3 équations de réaction-diffusion (tissu sain, tumeur, ions H⁺) et cherche à **estimer δ1**, le pouvoir destructeur de l'acidité, par un problème inverse résolu avec une méthode adjointe.

Ce que je trouve intéressant : un seul paramètre biologique, mais toute la chaîne du calcul scientifique derrière (EDP non linéaires, éléments finis, optimisation sous contrainte PDE).

Je reproduis l'étude en indépendant, avec FreeFEM++ et Python. Premiers résultats la semaine prochaine.
#calculscientifique #modélisation #éléments finis #FreeFEM

## Post 2 — Première simulation

Quatre scénarios, δ1 = 0,5 / 1 / 4 / 12,5. Même tumeur initiale.

Constat qui m'a surpris : la tumeur évolue presque pareil (masse finale 0,145 → 0,168) mais le tissu sain, lui, passe de 94 % à 3 % de sa masse initiale.
Dans ce modèle, δ1 agit surtout sur le tissu sain ; la tumeur ne le « sent » qu'à travers un coefficient de diffusion minuscule.

[figure 01 + 02] Code : lien GitHub. (Solveur Python de référence ; version FreeFEM++ en cours de vérification.)

## Post 3 — Problème inverse : un résultat qui m'a obligé à vérifier

Avec uniquement les données d'acidité (u3), mon estimation de δ1 était stable (dispersion < 0,03 même avec 10 % de bruit) mais **fausse de 20 %**.
Le test « inverse crime » (données produites par le même solveur) retrouve δ1 à 10⁻⁶ près : le code est bon, le biais vient de l'erreur de discrétisation sur un observable peu sensible à δ1.
Ajouter l'observation du tissu sain ramène l'erreur à ~2 %.

Leçon : une estimation reproductible n'est pas une estimation juste.
[figure 04 + 05] #problèmesinverses #méthodeadjointe

## Post 4 — Validation du gradient adjoint

Gradient adjoint vs différences finies : l'écart passe de 30 % à 5 % quand le pas de temps est divisé par 8 (ordre 1). Cohérent avec un adjoint continu discrétisé en Euler.
Prochaine étape : adjoint discret, pour obtenir un gradient exact de la fonctionnelle discrète.
[figure 03]
