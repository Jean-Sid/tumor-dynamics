"""
run_experiments.py - génère tous les résultats et figures du dépôt.
    python run_experiments.py            (~ quelques minutes)
Sorties : ../figures/*.png, ../results/*.json
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
from tumor import (Grid, Forward, synth_data, cost_only, adjoint_gradient,
                   initial_condition)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
RES = os.path.join(HERE, "..", "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "axes.grid": False})
rng = np.random.default_rng(2026)
out = {}

NX, TAU = 32, 0.1
g = Grid(NX)
fw = Forward(g, tau=TAU)
t_axis = np.arange(fw.N + 1) * TAU

# -------------------------------------------------------------------- 1
print("[1] Scénarios A-D")
scen = {"A": 0.5, "B": 1.0, "C": 4.0, "D": 12.5}
gf = Grid(64); fwf = Forward(gf, tau=0.05)           # figures plus lisses
trs = {k: fwf.solve(v) for k, v in scen.items()}
fig, ax = plt.subplots(3, 4, figsize=(11, 8))
names = ["u1  tissu sain", "u2  tumeur", "u3  H+ (acidité)"]
for j, (k, v) in enumerate(scen.items()):
    for i in range(3):
        im = ax[i, j].imshow(trs[k][-1, i].reshape(64, 64).T, origin="lower",
                             extent=[0, 1, 0, 1], vmin=0, vmax=1 if i < 2 else 0.5,
                             cmap=["viridis", "magma", "cividis"][i])
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if i == 0: ax[i, j].set_title(f"Scénario {k} : δ1 = {v}")
        if j == 0: ax[i, j].set_ylabel(names[i])
fig.suptitle("Champs à t = 10 (solveur Python de référence, grille 64x64)", y=0.995)
fig.tight_layout(); fig.savefig(f"{FIG}/01_scenarios_champs.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
tt = np.arange(trs["A"].shape[0]) * 0.05
metrics = {}
for k, v in scen.items():
    MT = trs[k][:, 1].sum(1) * gf.h**2
    MS = trs[k][:, 0].sum(1) * gf.h**2
    area = (trs[k][:, 1] > 0.5).sum(1) * gf.h**2
    ax[0].plot(tt, MT, label=f"{k} (δ1={v})")
    ax[1].plot(tt, MS, label=f"{k} (δ1={v})")
    ax[2].plot(tt, area, label=f"{k} (δ1={v})")
    metrics[k] = {"delta1": v, "MT_final": float(MT[-1]), "MS_final": float(MS[-1]),
                  "area_u2_gt_0.5_final": float(area[-1]),
                  "u1_min_final": float(trs[k][-1, 0].min()),
                  "u_in_bounds": bool(trs[k][:, :2].min() >= -1e-9 and trs[k][:, :2].max() <= 1 + 1e-9)}
ax[0].set_title("Masse tumorale  ∫u2"); ax[1].set_title("Masse saine  ∫u1")
ax[2].set_title("Aire {u2 > 0.5}")
for a in ax: a.set_xlabel("t"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/02_scenarios_masses.png"); plt.close(fig)
out["scenarios"] = metrics
print(json.dumps(metrics, indent=1))

# -------------------------------------------------------------------- 2
print("[2] Validation du gradient adjoint (ordre en temps)")
rows = []
for tau in [0.2, 0.1, 0.05, 0.025]:
    f_ = Forward(g, tau=tau)
    data = f_.solve(12.5)[:, 2, :]
    for d in [3.0, 8.0]:
        tr = f_.solve(d)
        ga = adjoint_gradient(f_, tr, data, d)
        h = 1e-4
        fd = (cost_only(f_.solve(d + h), data, g, tau) -
              cost_only(f_.solve(d - h), data, g, tau)) / (2 * h)
        rows.append({"tau": tau, "delta1": d, "adjoint": ga, "fd": fd,
                     "rel_err": abs(ga - fd) / abs(fd)})
out["gradient_check"] = rows
fig, ax = plt.subplots(figsize=(4.8, 3.6))
for d in [3.0, 8.0]:
    r = [x for x in rows if x["delta1"] == d]
    ax.loglog([x["tau"] for x in r], [x["rel_err"] for x in r], "o-", label=f"δ1 = {d}")
tt_ = np.array([0.025, 0.2]); ax.loglog(tt_, 1.3 * tt_ / 0.2 * 0.3, "k--", lw=.8, label="pente 1")
ax.set_xlabel("pas de temps τ"); ax.set_ylabel("|adjoint - DF| / |DF|")
ax.set_title("Gradient adjoint vs différences finies"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/03_validation_gradient.png"); plt.close(fig)

# -------------------------------------------------------------------- 3
print("[3] Données synthétiques (grille fine, anti 'inverse crime')")
true_vals = [4.0, 12.5, 16.0]
data = {}
cache = os.path.join(RES, "synthetic_data.npz")
if os.path.exists(cache):
    z = np.load(cache); data = {float(k): z[k] for k in z.files}
    data = {float(k): v for k, v in data.items()}
else:
    for dt in true_vals:
        t0 = time.time(); data[dt] = synth_data(96, 0.025, fw, dt)
        print("   delta_true", dt, "%.1fs" % (time.time() - t0))
    np.savez(cache, **{str(k): v for k, v in data.items()})
data = {float(k): v for k, v in data.items()}


def make_problem(dat, eps_rel=1e-5, d0=8.0):
    tr0 = fw.solve(d0)
    c0 = cost_only(tr0, dat, g, TAU)
    eps = eps_rel * c0 * 0 + eps_rel * c0 if eps_rel > 0 else 0.0

    def fun(x):
        d = float(x[0]); tr = fw.solve(d)
        J = cost_only(tr, dat, g, TAU, eps, d, 0.0) / c0
        dJ = adjoint_gradient(fw, tr, dat, d, eps, 0.0) / c0
        return J, np.array([dJ])
    return fun, c0


def identify(dat, d0, eps_rel=1e-5):
    fun, c0 = make_problem(dat, eps_rel)
    r = minimize(fun, [d0], jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0)],
                 options={"maxiter": 25, "maxfun": 30, "ftol": 1e-10, "gtol": 1e-7})
    return float(r.x[0]), int(r.nfev), float(r.fun)


print("[4] Profil de la fonctionnelle J(δ1)")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
grid_d = np.linspace(0.0, 20.0, 41)
profiles = {}
for a, dt in zip(ax, true_vals):
    dat = data[dt]
    J = np.array([cost_only(fw.solve(d), dat, g, TAU) for d in grid_d])
    profiles[dt] = {"delta": grid_d.tolist(), "J": J.tolist()}
    a.plot(grid_d, J / J.max(), "o-", ms=3)
    a.axvline(dt, color="r", ls="--", lw=1, label=f"vrai δ1 = {dt}")
    a.set_xlabel("δ1"); a.set_ylabel("J / max J"); a.legend(fontsize=8)
    a.set_title(f"Données générées avec δ1 = {dt}")
fig.tight_layout(); fig.savefig(f"{FIG}/04_profil_fonctionnelle.png"); plt.close(fig)
out["profile_argmin"] = {str(k): float(grid_d[np.argmin(v["J"])]) for k, v in profiles.items()}
out["profile_J_ratio_max_min"] = {str(k): float(max(v["J"]) / min(v["J"])) for k, v in profiles.items()}
print(out["profile_argmin"], out["profile_J_ratio_max_min"])

print("[5] Identification sans bruit, 8 initialisations aléatoires")
tab1 = {}
for dt in true_vals:
    d0s = rng.uniform(1, 19, 8)
    with ProcessPoolExecutor(2) as ex:
        est = [r[0] for r in ex.map(identify, [data[dt]] * len(d0s), d0s)]
    tab1[str(dt)] = {"mean": float(np.mean(est)), "std": float(np.std(est)),
                     "all": [float(e) for e in est]}
    print(dt, tab1[str(dt)]["mean"], tab1[str(dt)]["std"])
out["identification_noise_free"] = tab1

print("[6] Identification bruitée (bruit gaussien relatif au RMS de u3_obs)")
levels = [0.0, 0.01, 0.02, 0.05, 0.10]
NREAL = 6
tab2 = {}
for dt in [4.0, 12.5]:
    rms = np.sqrt(np.mean(data[dt] ** 2))
    tab2[str(dt)] = {}
    for lv in levels:
        noisy = [data[dt] + lv * rms * rng.standard_normal(data[dt].shape)
                 for _ in range(NREAL if lv > 0 else 1)]
        with ProcessPoolExecutor(2) as ex:
            est = np.array([r[0] for r in ex.map(identify, noisy, [8.0] * len(noisy))])
        tab2[str(dt)][str(lv)] = {"mean": float(est.mean()), "std": float(est.std()),
                                   "rel_err_of_mean": float(abs(est.mean() - dt) / dt),
                                   "mean_abs_rel_err": float(np.mean(np.abs(est - dt) / dt)),
                                   "all": est.tolist()}
        print(dt, lv, "mean %.3f std %.3f" % (est.mean(), est.std()))
out["identification_noisy"] = tab2

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, dt in zip(ax, [4.0, 12.5]):
    m = [tab2[str(dt)][str(l)]["mean"] for l in levels]
    s = [tab2[str(dt)][str(l)]["std"] for l in levels]
    a.errorbar(np.array(levels) * 100, m, yerr=s, fmt="o-", capsize=3)
    a.axhline(dt, color="r", ls="--", label="valeur vraie")
    a.axhspan(0, 20, color="grey", alpha=.07)
    a.set_xlabel("bruit (% du RMS de u3)"); a.set_ylabel("δ1 estimé (moyenne ± écart-type)")
    a.set_title(f"δ1 vrai = {dt}"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/05_robustesse_bruit.png"); plt.close(fig)

# -------------------------------------------------------------------- 7
print("[7] Sensibilité : pourquoi l'identifiabilité est faible")
# Observable u3 pour plusieurs δ1 : écart relatif maximal entre scénarios
base = fw.solve(0.5)[:, 2, :]
sens = {}
for d in [1.0, 4.0, 12.5, 16.0]:
    cur = fw.solve(d)[:, 2, :]
    sens[str(d)] = float(np.sqrt(np.mean((cur - base) ** 2)) / np.sqrt(np.mean(base ** 2)))
out["u3_relative_difference_vs_delta0.5"] = sens
print(sens)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for d in [0.5, 4.0, 12.5]:
    ax.plot(t_axis, fw.solve(d)[:, 2, :].mean(1), label=f"δ1 = {d}")
ax.set_xlabel("t"); ax.set_ylabel("moyenne spatiale de u3")
ax.set_title("L'observable u3 dépend peu de δ1"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/06_sensibilite_observable.png"); plt.close(fig)

with open(f"{RES}/results.json", "w") as f:
    json.dump(out, f, indent=1)
print("OK")
