# Pistes de recherche et d'ouverture

Classées par rapport coût / valeur pour un portfolio. Chaque piste est formulée comme une **question** testable.

## Niveau 1 — faisable en 1 à 3 semaines (à partir de ce dépôt)

1. **L'observation de u1 rend-elle δ1 identifiable ?**
   Constat : avec u3 seul, J(δ1) est un creux large (`figures/04`). Hypothèse : δ1 agit *directement* sur u1, donc observer u1 (densité de tissu sain, accessible en histologie) devrait resserrer l'estimation. Premier test : `python/extension_u1_and_crime.py`.
2. **Quelle part du biais vient de la discrétisation ?**
   Les estimations sur données de maillage fin sont décalées ; le contrôle « inverse crime » isole cette part. Piste : étude de convergence de l'estimateur en (h, τ).
3. **Gradient discret exact vs adjoint continu.**
   L'adjoint continu (comme dans l'article) converge en O(τ) vers le gradient discret. Implémenter l'adjoint *discret* (discretize-then-optimize) et comparer précision / coût.
4. **Parallélisation utile :** multi-départs et réalisations de bruit en parallèle (`ProcessPoolExecutor` / MPI), mesure du speed-up réel (l'étape de réaction seule n'est pas le goulot).

## Niveau 2 — 1 à 3 mois

5. **Estimation de plusieurs paramètres** θ = (δ1, ρ2, D2, δ3) : matrice de Fisher / Hessienne de J, valeurs singulières, directions non identifiables ; régularisation adaptée.
6. **Incertitude :** intervalle de confiance par approximation de Laplace (Hessienne), puis bootstrap paramétrique ; comparer.
7. **Maillage adaptatif avec estimateur résiduel** (celui de l'article) vs adaptation basée sur le Hessien (`freefem/02_adaptive.edp`) : coût / précision pour le même nombre de degrés de liberté.
8. **Condition initiale comme inconnue :** l'article ne la précise pas ; estimer conjointement taille/position de la tumeur initiale.
9. **Données manquantes :** observations sur un sous-ensemble de points/temps (capteurs épars, coupes).

## Niveau 3 — projet long (3 à 6 mois)

10. **Passage en 3D** (FreeFEM++ 3D ou FEniCS) et géométries irrégulières.
11. **Chaîne image → géométrie → simulation** : 3D Slicer (segmentation) → maillage → solveur. À présenter comme chaîne *méthodologique* : un signal IRM n'est pas une concentration de H⁺ ; il faut un **modèle d'observation** explicite et validé.
12. **Contrôle optimal** : ajouter un terme thérapeutique −γ c(x,t) u2 et optimiser c. Terme non présent dans [A] : à justifier biologiquement.
13. **Application web (TumorDynamics Lab)** : API (FastAPI) autour du moteur + interface (React/Streamlit). À ne faire qu'**après** validation du moteur ; présentation comme outil de recherche, jamais comme dispositif de diagnostic.

## Références à lire en priorité

- Gatenby & Gawlinski (1996), *A reaction–diffusion model of cancer invasion*, Cancer Research 56.
- Quiroga et al. (2015) — l'article de départ.
- Ghafouri & Biros, *Inverse Problem Regularization for 3D Multi-Species Tumor Growth Models* (arXiv:2408.13903).
- Hinze, *Optimization with PDE constraints* (Springer, 2009) — théorie de l'adjoint.
- Hogea, Davatzikos, Biros (2008), J. Math. Biol. 56 — estimation de paramètres pour un modèle de gliome.
