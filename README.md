# TUMOR-DYNAMICS

Simulation et estimation de paramètres d'un modèle de réaction-diffusion de l'invasion tumorale (Gatenby–Gawlinski), d'après **Quiroga, Fernández, Torres, Turner, *Adjoint method for a tumor invasion PDE-constrained optimization problem in 2D using adaptive finite element method*, Applied Mathematics and Computation 270 (2015) 358–368**.

> Outil expérimental de recherche en modélisation numérique. Données **synthétiques**. Aucune valeur clinique ou diagnostique.

## Le modèle

u1 tissu sain, u2 tumeur, u3 excès de H⁺, sur Ω = [0,1]², Neumann homogène :

```
∂t u1 = u1(1−u1) − δ1 u1 u3
∂t u2 = ρ2 u2(1−u2) + ∇·(D2 (1−u1) ∇u2)
∂t u3 = δ3 (u2 − u3) + Δu3
```
ρ2 = 1, D2 = 4·10⁻⁵, δ3 = 1, T = 10. **Inconnue : δ1** (effet destructif de l'acidité). Problème inverse :
min J(δ1) = ½∬(u3 − û3)² + ε/2 (δ1 − δref)², gradient par adjoint : J′ = ε(δ1−δref) + ∬ u1 u3 λ1.

## Contenu

| Dossier | Rôle | Statut |
|---|---|---|
| `python/` | Solveur de référence (splitting de Lie, volumes finis), adjoint, optimisation, figures | Exécuté |
| `freefem/` | Mêmes algorithmes en FreeFEM++ : direct (`01`), maillage adaptatif (`02`), inverse + adjoint (`03`) | `01` et `03` exécutés et comparés au Python ; `02` non encore testé |
| `docs/` | Analyse critique de l'article, pistes de recherche, brouillons de posts | |
| `figures/` `results/` | Sorties Python | |

## Lancer

```bash
# Python (≈ 10 min)
cd python
python run_experiments.py
python extension_u1_and_crime.py

# FreeFEM++ (depuis la racine du projet)
cd freefem
FreeFem++ -nw 01_direct.edp
FreeFem++ -nw 03_inverse_adjoint.edp -dtrue 4 -d0 8 -tau 0.05 -sub 4
```
Dépendances Python : numpy, scipy, matplotlib. Les fichiers `.vtu` de `freefem/results` s'ouvrent avec ParaView (gratuit).

## Résultats

### Problème direct : FreeFEM++ contre Python (grille 64×64, τ = 0,05, t = 10)

| δ1 | Masse tumorale MT (FF / Python) | Masse saine MS (FF / Python) |
|---|---|---|
| 0,5 | 0,1446 / ≈ 0,145 | 0,9407 / ≈ 0,94 |
| 4 | 0,1511 / n.c. | 0,5410 / ≈ 0,54 |
| 12,5 | 0,1631 / 0,1675 | 0,0308 / 0,0287 |

Écart ≤ 3 % sur la masse tumorale et ≤ 0,002 en absolu sur la masse saine. La tumeur évolue presque pareil quel que soit δ1, alors que le tissu sain passe de 94 % à 3 % : δ1 agit surtout sur u1.

### Problème inverse (données synthétiques générées sur grille fine, sans bruit)

| Expérience | δ1 estimé (valeur vraie) |
|---|---|
| Python, « inverse crime » (mêmes solveur et maillage) | 4,000002 (4) ; 12,500001 (12,5) |
| Python, observable u3 seul, τ = 0,1 | 3,20 (4) ; 9,84 (12,5) ; 12,32 (16) |
| Python, observables u3 + u1 | 3,92 (4) ; 12,71 (12,5) |
| FreeFEM++, u3 seul, τ = 0,1 | 3,54 (4) |
| FreeFEM++, u3 seul, τ = 0,05 | 3,92 (4) |

Le biais diminue quand le pas de temps diminue : il vient principalement de l'erreur de discrétisation en temps (splitting de Lie d'ordre 1). Le bruit blanc gaussien jusqu'à 10 % du RMS change peu l'estimation (écart-type ≤ 0,03) dans nos tests : ce résultat ne se transpose pas aux tables 2–4 de l'article, qui montrent une forte dispersion.

À τ = 0,05, le minimum de la fonctionnelle discrète est vers 3,7 ; l'estimation 3,92 est plus proche de 4 en partie parce que l'erreur du gradient adjoint déplace l'arrêt de l'optimiseur.

### Gradient adjoint contre différences finies (FreeFEM++, τ = 0,05)

| δ1 | adjoint | différences finies | écart |
|---|---|---|---|
| 6 | 0,228 | 0,236 | 3 % |
| 8 | 0,383 | 0,405 | 5 % |
| 14 | 0,566 | 0,617 | 8 % |
| 3 | −0,094 | −0,064 | 46 % |
| 0 | −0,378 | −0,124 | 200 % |

Pour δ1 ≥ 6, l'écart diminue avec le pas de temps (20 % à τ = 0,1, 5 % à τ = 0,05). Python : écart divisé par ≈ 2 à chaque division de τ par 2.

![scénarios](figures/01_scenarios_champs.png)
![gradient](figures/03_validation_gradient.png)

## Questions ouvertes

- **Gradient adjoint à faible δ1** : pour δ1 ≤ 3, l'écart avec les différences finies est de 45 à 200 % dans FreeFEM++ et ne diminue pas avec τ. Origine non identifiée (propriété de l'adjoint continu avec des données sur maillage fin, effet des seuils `max(0,·)`, ou erreur d'implémentation). Test prévu : même comparaison avec l'adjoint Python.
- Le script `02_adaptive.edp` n'a pas encore été exécuté.
- Pondération des observables u3 et u1 non étudiée.

## Limites

- Solveur de référence **différent** de celui des auteurs (MATLAB, éléments finis adaptatifs).
- Conditions initiales **choisies par nous** : l'article ne les donne pas.
- Bruit relatif au RMS, non comparable aux écarts absolus σ de l'article.
- Données synthétiques uniquement.

## Licence
MIT (ajouter un fichier `LICENSE`).