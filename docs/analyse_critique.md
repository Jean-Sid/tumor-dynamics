# Analyse critique : article de Quiroga et al. (2015) vs analyse « projet médical »

Deux documents comparés :

- **[A]** Quiroga, Fernández, Torres, Turner, *Adjoint method for a tumor invasion PDE-constrained optimization problem in 2D using adaptive finite element method*, Applied Mathematics and Computation 270 (2015) 358–368.
- **[B]** Le fichier « Analyse et projet médical » (23 pages, produit avec ChatGPT) qui décortique [A] et propose le projet TUMOR-DYNAMICS.

## 1. Ce que [B] restitue correctement

| Point de [B] | Vérification dans [A] |
|---|---|
| Système de 3 EDP (tissu sain u1, tumeur u2, H⁺ u3), diffusion de u2 en D2(1−u1) | Eq. (1), p. 360 ✔ |
| Paramètre estimé : δ1 (effet destructif des H⁺), δ1<1 non invasif, δ1>1 invasif | p. 360 ✔ |
| Fonctionnelle de moindres carrés + régularisation de Tikhonov | Eq. (4), p. 361 ✔ |
| Gradient par adjoint : 1 problème direct + 1 adjoint par itération | §2.3 et §3, p. 362–363 ✔ |
| Splitting réaction (EDO, RK45) / diffusion (EF adaptatifs) | §3.1, p. 363–364 ✔ |
| Valeurs du tableau 1 : 4→4,2666 ; 12,5→12,4937 ; 16→16,6246 | Table 1, p. 367 ✔ |
| Erreur relative < 20 % « dans la plupart des cas » | Conclusions, p. 367 ✔ |
| Remarque pertinente : δ̂1 = 16 testé alors que l'article dit que δ1 > 12,5 est irréaliste | p. 361 et p. 365 ✔ — bonne observation |
| Les données H⁺ viennent de la microscopie à fluorescence (ratio imaging), pas de l'IRM | p. 361 ✔ — [B] a raison d'insister |

## 2. Ce que [B] ne dit pas, ou présente de façon trop favorable

1. **Les images de [B] ne sont pas des résultats de ce modèle.** Les visuels de la section 3.1 (disques rouges, formes en « étoile », surfaces 3D « Normal / Benign / Malignant Cells ») et ceux de la section 4 (courbes « LMBM / LBFGS », maquette COMSOL, IRM de gliome) viennent d'autres sources (brunch.co.kr, frontiersin.org, comsol.com…). Ils illustrent le *genre* de figure attendu, mais **ne doivent pas être publiés comme vos résultats**. Les figures de ce dépôt (dossier `figures/`) sont, elles, produites par le code fourni.

2. **Les conditions initiales ne sont pas données dans [A].** Ni la forme de la tumeur initiale, ni u1(0), ni u3(0) ne sont précisées (section 4 donne seulement Ω=[0,1]², T=10, ρ2=1, D2=4·10⁻⁵, δ3=1). [B] propose « une région centrale tumorale » sans le signaler comme un choix. **Toute reproduction suppose des choix qu'il faut documenter** (voir `python/tumor.py::initial_condition`).

3. **L'erreur relative sur la *moyenne* masque une très grande dispersion.** Tables 2–4 de [A] : pour δ̂1 = 4 et σ = 0,1, δ̄1 = 3,25 avec écart-type ±1,00 ; pour δ̂1 = 12,5 et σ = 0,15, δ̄1 = 13,58 ± 3,63 ; pour δ̂1 = 16, ±4,23. L'« erreur < 20 % » porte sur la moyenne de 10 estimations dont l'écart-type vaut parfois 25–30 % de la valeur. [B] reprend le « < 20 % » sans cette nuance.

4. **Le tableau 1 est suspect pour δ̂1 = 16.** Moyenne 16,6246 avec un écart-type de 1,9·10⁻⁵ : les 10 initialisations convergent vers *la même valeur*, mais elle est **à 4 % de la vérité**, alors que 16 ∈ U_ad = [0, 20]. Cela signale un biais systématique (discrétisation, minimum plat, critère d'arrêt) que [A] ne discute pas. De même, 4,2666 ± 7·10⁻³ pour δ̂1 = 4.

5. **Les fonctionnelles de la figure 6 sont presque plates** (échelle ~0,999–1,009 pour le bruit). [A] écrit que J̃ « semble convexe » ; la planéité révèle une **faible identifiabilité**, que [B] range seulement dans les « ouvertures » sans l'identifier comme limite *observée* de [A].

6. **Le « parallélisme » est moins central que ne le suggère [B].** Dans [A], l'étape de réaction est locale (une EDO par nœud) donc triviale à paralléliser, mais ce n'est pas le goulot. Une parallélisation plus utile pour un portfolio : lancer en parallèle les **multi-départs / réalisations de bruit** (embarrassingly parallel), qui est exactement ce que demande l'étude de robustesse.

7. **« Reproduire la méthode adjointe » : prudence.** [A] utilise un adjoint **continu** (eq. 8) discrétisé séparément ; il n'y a pas de garantie que le gradient discret soit celui de la fonctionnelle discrète. [B] recommande bien de valider par différences finies — c'est la bonne idée, et c'est ce que fait ce dépôt (voir §3).

8. **Détail typographique de [A]** : dans l'extraction texte, le terme de diffusion de l'acide apparaît comme « + u3 » à la place de « + Δu3 » (symbole perdu). [B] écrit correctement Δu3.

## 3. Ce que ce dépôt apporte de plus (résultats réellement calculés)

Chiffres produits par `python/run_experiments.py` et `python/extension_u1_and_crime.py` (voir `results/*.json`). Grille de calcul 32×32, τ = 0,1, données synthétiques générées sur grille 96×96 avec τ = 0,025.

**a) Le gradient adjoint est cohérent, mais converge lentement.** Écart relatif adjoint / différences finies : 30 % (τ=0,2) → 17 % (0,1) → 9,5 % (0,05) → 5 % (0,025), soit un ordre 1 en τ, identique pour δ1 = 3 et 8 (`figures/03_validation_gradient.png`). C'est attendu pour un adjoint *continu* discrétisé en Euler ; un adjoint *discret* donnerait l'égalité à la précision machine.

**b) Constat structurel : δ1 n'influence u3 que très indirectement.** Dans le modèle aux paramètres de [A], l'équation de u2 ne dépend de δ1 qu'à travers D2(1−u1), D2 = 4·10⁻⁵. Résultats : masse tumorale finale 0,145 (δ1=0,5) → 0,168 (δ1=12,5), alors que le tissu sain passe de 0,94 à 0,03 (`figures/02`). L'acide u3 (diffusion de coefficient 1, soit 2,5·10⁴ fois celui de u2) reste quasi uniforme (`figures/01`). L'écart relatif de l'observable u3 entre δ1 = 0,5 et δ1 = 4 / 12,5 / 16 vaut seulement 3,5 % / 9,8 % / 11,6 % en norme L² (`figures/06`).

**c) Estimation avec u3 seul : très peu de dispersion, mais un biais systématique.** Avec des données sur grille fine, l'optimisation par adjoint converge de façon reproductible (8 initialisations aléatoires, écart-type < 2·10⁻³) vers **3,20 pour δ̂1 = 4, 9,84 pour 12,5, 12,32 pour 16** : biais de −20 % à −23 %. (Chiffres obtenus avec τ = 0,1.) Le bruit gaussien blanc, même à 10 % du RMS, ne change presque rien (écart-type ≤ 0,03) car il se moyenne sur 32²×101 valeurs. **Ce résultat est opposé à la forte dispersion de [A] (tables 2–4) : on ne peut donc pas la transposer** ; elle dépend du nombre de données et du type de bruit (non reproduits ici).

**d) Contrôle « inverse crime » : le code est correct, le biais vient de la discrétisation, surtout en temps.** Si les données sont générées par le *même* solveur/maillage que l'inversion, on retrouve 4,000002 et 12,500001. Le biais de (c) est donc l'effet de l'erreur de discrétisation (surtout en temps : splitting de Lie d'ordre 1) sur un observable peu sensible à δ1. Les essais FreeFEM++ le confirment : à maillage inchangé, l'estimation passe de 3,54 (τ = 0,1) à 3,92 (τ = 0,05) pour une valeur vraie de 4. Corollaire : [A] génère aussi ses données avec son propre modèle ; ses estimations quasi exactes (tableau 1) sont à lire avec cette réserve.

**e) Observer aussi u1 corrige la quasi-totalité du biais.** Avec observations {u3, u1} : 3,92 (vrai 4) et 12,71 (vrai 12,5), écart-type < 0,01, à bruit 2 % et 5 %. Interprétation : δ1 agit *directement* sur u1. Réserve : les deux champs sont ajoutés sans pondération, et u1 domine peut-être la fonctionnelle ; l'étude de la pondération et de l'accessibilité expérimentale de u1 (histologie) reste à faire. C'est une extension simple et nouvelle par rapport à [A].

## 4. Limites de cette reproduction (à dire explicitement)

- Solveur de référence en **volumes finis + splitting de Lie** (Python), pas le code MATLAB/EF adaptatifs de [A].
- Conditions initiales **choisies par nous**.
- Données **synthétiques** (maillage fin + projection), pas des mesures expérimentales ; bruit **relatif au RMS**, alors que [A] utilise un écart-type absolu σ ∈ {0,1 ; 0,15 ; 0,2}.
- Les scripts FreeFEM++ `01_direct.edp` et `03_inverse_adjoint.edp` ont été exécutés (FreeFEM++ 4.16, Windows) et comparés au solveur Python (voir README). `02_adaptive.edp` n'a pas encore été testé. Le gradient adjoint de `03` s'écarte des différences finies de 45 à 200 % pour δ1 ≤ 3 (question ouverte).
- Aucun résultat ici n'a de valeur clinique.