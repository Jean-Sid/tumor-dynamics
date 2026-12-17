# TUMOR-DYNAMICS

Simulation et estimation de paramètres d'un modèle de réaction-diffusion de l'invasion tumorale
(Gatenby–Gawlinski), d'après **Quiroga, Fernández, Torres, Turner, *Adjoint method for a tumor invasion PDE-constrained optimization problem in 2D using adaptive finite element method*, Applied Mathematics and Computation 270 (2015) 358–368**.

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
| `python/` | Solveur de référence (splitting de Lie, volumes finis), adjoint, optimisation, toutes les figures | **Exécuté**, résultats dans `results/` |
| `freefem/` | Mêmes algorithmes en FreeFEM++ (éléments finis P1) : direct (`01`), maillage adaptatif (`02`), inverse + adjoint (`03`) | `01` et `03` **exécutés** sous FreeFEM++ 4.16 (Windows) ; `02` **non testé** |
| `docs/` | Analyse critique de l'article, pistes de recherche, posts LinkedIn | |
| `figures/` `results/` | Sorties | |

## Lancer

```bash
# Python (≈ 10-15 min). Sous Windows/macOS, remplacer ProcessPoolExecutor par
# ThreadPoolExecutor dans run_experiments.py (voir plus bas).
cd python
python run_experiments.py
python extension_u1_and_crime.py

# FreeFEM++ (depuis VS Code : Terminal > Run Task, ou en ligne de commande)
cd freefem
FreeFem++ -nw 01_direct.edp
FreeFem++ -nw 03_inverse_adjoint.edp -dtrue 4 -d0 8 -noise 0.02
# plus précis (plus long) :
FreeFem++ -nw 03_inverse_adjoint.edp -dtrue 4 -d0 8 -noise 0.02 -tau 0.05 -sub 4
```
Dépendances Python : numpy, scipy, matplotlib.

**Note Windows/macOS.** `run_experiments.py` utilise `ProcessPoolExecutor`, prévu pour Linux. Ailleurs, remplacer la ligne d'import par :
`from concurrent.futures import ThreadPoolExecutor as ProcessPoolExecutor`.
Sous Windows, créer le dossier `freefem/results` à la main si besoin.

## Résultats

### Solveur Python (grille 32², τ = 0,1)

| Expérience | Résultat |
|---|---|
| Gradient adjoint vs différences finies | écart 30 % → 5 % quand τ passe de 0,2 à 0,025 (ordre 1) |
| Scénarios δ1 = 0,5 / 1 / 4 / 12,5 | tissu sain final 0,94 / 0,88 / 0,54 / 0,03 ; masse tumorale 0,145 → 0,168 |
| Contrôle « inverse crime » | δ1 retrouvé : 4,000002 et 12,500001 |
| Données sur grille fine, observable u3 seul | 3,20 (vrai 4), 9,84 (vrai 12,5), 12,32 (vrai 16) : biais −20 % à −23 %, dispersion < 0,03 même à 10 % de bruit |
| Observables {u3, u1} | 3,92 (vrai 4), 12,71 (vrai 12,5) |

### FreeFEM++ vs Python : problème direct (64×64, τ = 0,05, t = 10)

| δ1 | Masse tumorale FreeFEM++ | Masse tumorale Python | Tissu sain FreeFEM++ | Tissu sain Python |
|---|---|---|---|---|
| 0,5 | 0,1446 | 0,145 | 0,9407 | 0,94 |
| 4 | 0,1511 | n/d | 0,5410 | 0,54 |
| 12,5 | 0,1631 | 0,1675 | 0,0308 | 0,0287 |

Accord à environ 3 % sur la masse tumorale et à 0,002 près (en absolu) sur la masse de tissu sain.

### FreeFEM++ : problème inverse (vrai δ1 = 4, départ δ1 = 8, bruit 2 %)

| Réglage | Estimation de δ1 | Itérations |
|---|---|---|
| τ = 0,1 (défaut) | 3,54 | 27 |
| τ = 0,05, `-sub 4` | 3,916 | 13 |

Le biais baisse quand le pas de temps diminue. Je l'attribue surtout à l'erreur en temps (splitting de Lie, ordre 1) plutôt qu'au maillage. L'explication est plausible mais pas démontrée : le pas de temps du solveur et celui des données ont changé ensemble entre les deux essais. À τ = 0,05, la racine du gradient par différences finies est proche de 3,74, contre 3,9 pour le gradient adjoint : la valeur 3,92 est donc plus proche de 4 en partie à cause de l'erreur de l'adjoint, pas seulement par précision.

### FreeFEM++ : gradient adjoint vs différences finies (τ = 0,05)

| δ1 | Adjoint | Différences finies | Écart |
|---|---|---|---|
| 14 | 0,566 | 0,617 | ≈ 8 % |
| 8 | 0,383 | 0,405 | ≈ 5 % |
| 6 | 0,228 | 0,236 | ≈ 3 % |
| 3 | −0,094 | −0,064 | ≈ 46 % |
| 2 | −0,173 | −0,106 | ≈ 63 % |
| 0 | −0,378 | −0,124 | ≈ 200 % |

À τ = 0,1 et δ1 = 8 : 0,305 contre 0,384 (≈ 20 %).

Lecture complète, limites et comparaison avec l'article : `docs/analyse_critique.md`.

![scénarios](figures/01_scenarios_champs.png)
![gradient](figures/03_validation_gradient.png)

## Questions ouvertes

- **Écart de gradient à faible δ1 dans FreeFEM++.** L'écart adjoint / différences finies est faible pour δ1 ≥ 6 mais grand pour δ1 ≤ 3, et il ne diminue pas quand τ diminue. Cause inconnue. Les tests Python n'ont couvert que δ1 = 3 et 8 avec des données produites par le même solveur : ils ne sont pas comparables.
- Le maillage adaptatif (`02_adaptive.edp`) n'a pas été testé.
- Un adjoint discret donnerait un gradient exact de la fonctionnelle discrète.

## Limites

- Solveur de référence **différent** de celui des auteurs (MATLAB, éléments finis adaptatifs) ; conditions initiales **choisies par nous** (l'article ne les donne pas).
- Bruit relatif au RMS, non comparable aux écarts absolus σ de l'article.
- `02_adaptive.edp` n'a pas été exécuté.
- Aucun résultat ici n'a de valeur clinique.

## Licence

MIT, voir le fichier LICENSE.