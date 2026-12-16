"""
tumor.py - Solveur de référence (Python) du modèle de Gatenby-Gawlinski
sous la forme adimensionnée utilisée par Quiroga et al. (2015), eq. (1) :

    u1_t = u1 (1 - u1) - d1 u1 u3
    u2_t = rho2 u2 (1 - u2) + div( D2 (1 - u1) grad u2 )
    u3_t = d3 (u2 - u3) + Lap u3            (d3 = delta3)

Conditions de Neumann homogènes sur [0,1]^2.

Choix numériques (indépendants de l'article, qui est en MATLAB/FEM adaptatif) :
  - volumes finis cell-centered sur grille uniforme nx x nx (Neumann naturel),
  - splitting de Lie : réaction (RK4 locale, point par point) puis
    diffusion (Euler implicite),
  - gradient de J par problème adjoint CONTINU (eq. 8-9 de l'article),
    discrétisé avec le même pas de temps.

Ce n'est PAS une reproduction du code des auteurs : l'article ne donne pas les
conditions initiales ; elles sont définies dans `initial_condition`.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ----------------------------------------------------------------------------
# Paramètres de l'article (section 4)
# ----------------------------------------------------------------------------
RHO2 = 1.0
D2 = 4e-5
DELTA3 = 1.0
T_FINAL = 10.0


class Grid:
    def __init__(self, nx):
        self.nx = nx
        self.h = 1.0 / nx
        x = (np.arange(nx) + 0.5) * self.h
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")
        self.n = nx * nx
        # Laplacien (Neumann) -- coefficient constant
        self.L0 = self._operator(np.ones((nx, nx)))
        self.ident = sp.identity(self.n, format="csc")

    def _operator(self, k):
        """Matrice de  div(k grad .)  (flux nul au bord), k aux centres."""
        nx, h = self.nx, self.h
        idx = np.arange(self.n).reshape(nx, nx)
        rows, cols, vals = [], [], []
        diag = np.zeros((nx, nx))
        # faces en x
        kf = 0.5 * (k[:-1, :] + k[1:, :]) / h**2
        a, b = idx[:-1, :].ravel(), idx[1:, :].ravel()
        rows += [a, b]; cols += [b, a]; vals += [kf.ravel(), kf.ravel()]
        diag[:-1, :] -= kf; diag[1:, :] -= kf
        # faces en y
        kf = 0.5 * (k[:, :-1] + k[:, 1:]) / h**2
        a, b = idx[:, :-1].ravel(), idx[:, 1:].ravel()
        rows += [a, b]; cols += [b, a]; vals += [kf.ravel(), kf.ravel()]
        diag[:, :-1] -= kf; diag[:, 1:] -= kf
        rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
        return sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.n, self.n))

    def operator(self, k_flat):
        return self._operator(k_flat.reshape(self.nx, self.nx))

    def grad_dot(self, f, g):
        """Terme  grad f . grad g  aux centres, sous forme de flux de faces :
        0.5 * somme_{faces adjacentes} (df)(dg)/h^2. C'est la dérivée exacte de
        la forme discrète  mu^T A(k) u  par rapport à k aux centres, donc la
        version 'cohérente' du terme D2 grad(u2).grad(lambda2) de l'adjoint."""
        nx, h = self.nx, self.h
        F, G = f.reshape(nx, nx), g.reshape(nx, nx)
        out = np.zeros((nx, nx))
        dfx, dgx = np.diff(F, axis=0), np.diff(G, axis=0)
        c = 0.5 * dfx * dgx / h**2
        out[:-1, :] += c; out[1:, :] += c
        dfy, dgy = np.diff(F, axis=1), np.diff(G, axis=1)
        c = 0.5 * dfy * dgy / h**2
        out[:, :-1] += c; out[:, 1:] += c
        return out.ravel()


def initial_condition(grid, radius=0.12, width=0.02, amp=0.5, shape="disk"):
    """Tumeur compacte au centre, tissu sain partout, acidité = tumeur.
    Support compact : évite que la queue gaussienne croisse de façon
    logistique (artefact) -- voir docs/analyse_critique.md."""
    r = np.sqrt((grid.X - 0.5) ** 2 + (grid.Y - 0.5) ** 2)
    if shape == "ellipse":
        r = np.sqrt(((grid.X - 0.5) / 1.6) ** 2 + ((grid.Y - 0.5) * 1.6) ** 2)
    u2 = amp * 0.5 * (1 - np.tanh((r - radius) / width))
    u2[u2 < 1e-12] = 0.0
    u1 = np.ones_like(u2)
    u3 = u2.copy()
    return u1.ravel(), u2.ravel(), u3.ravel()


# ----------------------------------------------------------------------------
# Problème direct
# ----------------------------------------------------------------------------
def _react(u1, u2, u3, d1, dt, substeps=2):
    """RK4 point par point sur le système de réaction (3 EDO par noeud)."""
    def f(a, b, c):
        return (a * (1 - a) - d1 * a * c,
                RHO2 * b * (1 - b),
                DELTA3 * (b - c))
    h = dt / substeps
    for _ in range(substeps):
        k1 = f(u1, u2, u3)
        k2 = f(u1 + .5*h*k1[0], u2 + .5*h*k1[1], u3 + .5*h*k1[2])
        k3 = f(u1 + .5*h*k2[0], u2 + .5*h*k2[1], u3 + .5*h*k2[2])
        k4 = f(u1 + h*k3[0], u2 + h*k3[1], u3 + h*k3[2])
        u1 = u1 + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        u2 = u2 + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        u3 = u3 + h/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
    return u1, u2, u3


class Forward:
    """Résout le problème direct et garde toute la trajectoire."""

    def __init__(self, grid, tau=0.1, T=T_FINAL, ic=None):
        self.g, self.tau, self.T = grid, tau, T
        self.N = int(round(T / tau))
        self.ic = ic if ic is not None else initial_condition(grid)
        self._lu3 = spla.splu((grid.ident - tau * grid.L0).tocsc())

    def solve(self, d1):
        g, tau = self.g, self.tau
        u1, u2, u3 = [a.copy() for a in self.ic]
        traj = np.empty((self.N + 1, 3, g.n))
        traj[0] = (u1, u2, u3)
        for n in range(1, self.N + 1):
            u1, u2, u3 = _react(u1, u2, u3, d1, tau)
            u1 = np.clip(u1, 0.0, 1.0)
            # diffusion : u2 (coefficient retardé D2 (1-u1)), u3 (Laplacien)
            A = g.operator(D2 * (1.0 - u1))
            u2 = spla.spsolve((g.ident - tau * A).tocsc(), u2)
            u3 = self._lu3.solve(u3)
            traj[n] = (u1, u2, u3)
        return traj


# ----------------------------------------------------------------------------
# Fonctionnelle, adjoint, gradient
# ----------------------------------------------------------------------------
def time_weights(N, tau):
    w = np.full(N + 1, tau)
    w[0] = w[-1] = tau / 2
    return w


def cost_only(traj, data, grid, tau, eps=0.0, d1=0.0, d1ref=0.0):
    w = time_weights(traj.shape[0] - 1, tau)
    r = traj[:, 2, :] - data
    return 0.5 * grid.h**2 * np.sum(w[:, None] * r**2) + 0.5 * eps * (d1 - d1ref) ** 2


def adjoint_gradient(fwd, traj, data, d1, eps=0.0, d1ref=0.0):
    """J~'(d1) = eps (d1-d1ref) + int u1 u3 lambda1  (eq. 9), avec lambda
    solution de l'adjoint (eq. 8) rétrograde, lambda(T)=0.
    On pose mu(s) = lambda(T-s) :
       mu1_s = (1-2u1) mu1 - d1 u3 mu1 + D2 grad u2 . grad mu2
       mu2_s = rho2 (1-2u2) mu2 + div(D2 (1-u1) grad mu2) + d3 mu3
       mu3_s = -d3 mu3 + Lap mu3 - d1 u1 mu1 - (u3 - u3hat)
    """
    g, tau, N = fwd.g, fwd.tau, fwd.N
    m1 = np.zeros(g.n); m2 = np.zeros(g.n); m3 = np.zeros(g.n)
    integral = 0.0
    # lambda1 à t_N = 0 -> contribution nulle au temps final
    integrand_next = np.zeros(g.n)          # u1 u3 lambda1 à t_{n+1}
    for n in range(N - 1, -1, -1):          # pas rétrograde t_{n+1} -> t_n
        u1 = 0.5 * (traj[n, 0] + traj[n + 1, 0])
        u2 = 0.5 * (traj[n, 1] + traj[n + 1, 1])
        u3 = 0.5 * (traj[n, 2] + traj[n + 1, 2])
        res = 0.5 * ((traj[n, 2] - data[n]) + (traj[n + 1, 2] - data[n + 1]))
        r1 = (1 - 2 * u1) * m1 - d1 * u3 * m1 + D2 * g.grad_dot(u2, m2)
        r2 = RHO2 * (1 - 2 * u2) * m2 + DELTA3 * m3
        r3 = -DELTA3 * m3 - d1 * u1 * m1 - res
        m1 = m1 + tau * r1
        m2 = m2 + tau * r2
        m3 = m3 + tau * r3
        # diffusion implicite (coefficient (1-u1) au milieu du pas)
        A = g.operator(D2 * (1.0 - u1))
        m2 = spla.spsolve((g.ident - tau * A).tocsc(), m2)
        m3 = fwd._lu3.solve(m3)
        integrand = traj[n, 0] * traj[n, 2] * m1
        integral += 0.5 * tau * g.h**2 * np.sum(integrand + integrand_next)
        integrand_next = integrand
    return eps * (d1 - d1ref) + integral


def synth_data(fine_nx, fine_tau, coarse, d1_true, ic_kwargs=None):
    """Données synthétiques générées sur un maillage PLUS FIN puis projetées
    (moyenne par blocs) sur le maillage grossier : évite le 'inverse crime'."""
    gf = Grid(fine_nx)
    icf = initial_condition(gf, **(ic_kwargs or {}))
    ff = Forward(gf, tau=fine_tau, ic=icf)
    tr = ff.solve(d1_true)[:, 2, :]
    step = int(round(coarse.tau / fine_tau))
    tr = tr[::step]
    b = fine_nx // coarse.g.nx
    out = np.empty((tr.shape[0], coarse.g.n))
    for i in range(tr.shape[0]):
        out[i] = tr[i].reshape(coarse.g.nx, b, coarse.g.nx, b).mean(axis=(1, 3)).ravel()
    return out
