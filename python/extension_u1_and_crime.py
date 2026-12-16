"""
extension_u1_and_crime.py -- deux contrôles ajoutés au-delà de l'article :

 (1) 'inverse crime' : données générées par le MÊME solveur/maillage que
     l'inversion. Si l'estimation devient quasi exacte, le biais observé avec
     des données sur maillage fin est dû à l'erreur de discrétisation.
 (2) observation de u1 EN PLUS de u3 : δ1 agit directement sur u1, donc l'on
     attend une meilleure identifiabilité. Ici on compare les profils J(δ1)
     avec observations {u3} seules ou {u3, u1}, en présence de bruit.
Le gradient est calculé par différences finies centrées (l'adjoint de
tumor.py ne couvre que l'observation de u3) : c'est suffisant pour 1 paramètre.
"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.dirname(__file__))
from tumor import Grid, Forward, synth_data, time_weights
import tumor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
g = Grid(32); fw = Forward(g, tau=0.1)
w = time_weights(fw.N, fw.tau)


def J(d, obs, comps):
    tr = fw.solve(d)
    s = 0.0
    for c in comps:
        s += 0.5 * g.h**2 * np.sum(w[:, None] * (tr[:, c, :] - obs[c]) ** 2)
    return s


def fine_field(dtrue, comp):
    gf = Grid(96); ff = Forward(gf, tau=0.025, ic=tumor.initial_condition(gf))
    tr = ff.solve(dtrue)[:, comp, :][::4]
    b = 3
    return np.array([x.reshape(32, b, 32, b).mean(axis=(1, 3)).ravel() for x in tr])


rng = np.random.default_rng(7)
out = {}
for dtrue in [4.0, 12.5]:
    full = fw.solve(dtrue)
    # (1) inverse crime
    obs = {2: full[:, 2, :]}
    r = minimize_scalar(lambda d: J(d, obs, [2]), bounds=(0, 20), method="bounded",
                        options={"xatol": 1e-4})
    out[f"crime_{dtrue}"] = float(r.x)
    # (2) u3 seul vs u3+u1, données fines + bruit
    fine = {2: fine_field(dtrue, 2), 0: fine_field(dtrue, 0)}
    for lv in [0.02, 0.05]:
        for comps, label in [([2], "u3"), ([2, 0], "u3+u1")]:
            ests = []
            for _ in range(4):
                noisy = {c: fine[c] + lv * np.sqrt(np.mean(fine[c] ** 2)) *
                         rng.standard_normal(fine[c].shape) for c in comps}
                rr = minimize_scalar(lambda d: J(d, noisy, comps), bounds=(0, 20),
                                     method="bounded", options={"xatol": 1e-3})
                ests.append(float(rr.x))
            out[f"obs_{label}_dtrue{dtrue}_noise{lv}"] = {
                "mean": float(np.mean(ests)), "std": float(np.std(ests)), "all": ests}
            print(dtrue, lv, label, "mean %.2f std %.2f" % (np.mean(ests), np.std(ests)))
    print("crime", dtrue, out[f"crime_{dtrue}"])
json.dump(out, open(os.path.join(RES, "extension_results.json"), "w"), indent=1)
