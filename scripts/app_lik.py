"""Paper S v2.3: exact likelihood of the S-0 frailty model for several frailty families and calendar covariates
(Supplementary S12 and S13).

In origin group g and month t, P(no onset | eta) = exp(-mu_it eta) with mu_it = mu_i exp(z_gt' beta), where z_gt holds
the calendar indicators that apply to the group. The probability of the set B of streams that begin interruptions is
the signed sum of joint survival functions (inclusion-exclusion over B, Eq. (S10.2) with one cluster), and each joint
survival function is the Laplace transform of the frailty at the sum of the mu_it over the streams concerned:
    gamma (mean 1, variance theta)            L(s) = (1 + theta s)^(-1/theta)
    inverse Gaussian (mean 1, variance theta) L(s) = exp{(1 - sqrt(1 + 2 theta s)) / theta}
    lognormal (mean 1, variance theta)        L(s) = E exp(-s eta), Gauss-Hermite quadrature (40 nodes)
    positive stable (index a)                 L(s) = exp(-s^a), a = 1 independence, smaller a stronger dependence
Streams of origins with fewer than five streams are independent (Bernoulli terms). At theta -> 0 (a = 1) every family
reduces to independence. The data enter the jitted functions as arguments, so simulated panels of the same shape reuse
one compilation (S13).
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, itertools
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np
import jax, jax.numpy as jnp
from jax.scipy.special import logsumexp
from scipy.optimize import minimize, brentq
import app_model2 as am
from app_model2 import GROUPS, multi, origins, T
import ccffit2 as cf
jax.config.update('jax_enable_x64', True)

ORDER = list(origins.index)
OTHER = [o for o in ORDER if o not in multi]
SIDS = [s for o in ORDER for s in GROUPS[o][0]]
SIDX = {s: k for k, s in enumerate(SIDS)}
NS = len(SIDS)
SLOTS = {o: np.array([SIDX[s] for s in GROUPS[o][0]]) for o in ORDER}
NB = 64                                    # subsets of an onset set of up to six streams
PB = 64                                    # unique rows per origin, padded to a multiple of PB
_Z, _W = np.polynomial.hermite_e.hermegauss(40)
GH_Z = jnp.asarray(_Z); GH_LW = jnp.asarray(np.log(_W / _W.sum()))
DEP_BOUNDS = {'gamma': (cf.LOG_TH_MIN, cf.LOG_TH_MAX), 'invgauss': (cf.LOG_TH_MIN, cf.LOG_TH_MAX),
              'lognormal': (cf.LOG_TH_MIN, np.log(20.0)), 'stable': (0.15, 1.0)}
DEP_INDEP = {'gamma': cf.LOG_TH_MIN, 'invgauss': cf.LOG_TH_MIN, 'lognormal': cf.LOG_TH_MIN, 'stable': 1.0}


def log_lt(family, M, dep):
    """log Laplace transform at M >= 0; dep = log theta (gamma, inverse Gaussian, lognormal) or the index a (stable)"""
    if family == 'none':
        return -M
    if family == 'stable':
        Ms = jnp.where(M > 0, M, 1.0)                      # keeps the gradient in a finite where M = 0
        return jnp.where(M > 0, -jnp.power(Ms, dep), 0.0)
    th = jnp.exp(dep)
    if family == 'gamma':
        return -jnp.log1p(th * M) / th
    if family == 'invgauss':
        return -2.0 * M / (1.0 + jnp.sqrt(1.0 + 2.0 * th * M))          # = (1 - sqrt(1 + 2 th M)) / th, stable form
    if family == 'lognormal':
        s2 = jnp.log1p(th)
        eta = jnp.exp(jnp.sqrt(s2) * GH_Z - s2 / 2)
        return logsumexp(-M[..., None] * eta + GH_LW, axis=-1)
    raise ValueError(family)


class Design:
    """calendar covariates: list of (name, H (T,) 0/1, origins it applies to). Builds the data of one panel."""

    def __init__(self, covariates):
        self.cov = covariates
        self.names = [c[0] for c in covariates]
        self.nb = len(covariates)

    def zmat(self, o):
        Z = np.zeros((T, self.nb))
        for j, (_, H, ors) in enumerate(self.cov):
            if o in ors:
                Z[:, j] = H
        return Z

    def pack(self, Xmap):
        Dm, Di = {}, {}
        for o in multi:
            X = Xmap[o]; m = X.shape[1]; Z = self.zmat(o)
            rows = {}
            for t in range(T):
                key = (tuple(int(v) for v in X[t]), tuple(Z[t]))
                rows[key] = rows.get(key, 0) + 1
            P = int(PB * np.ceil(len(rows) / PB))
            nmax = max(sum(1 for v in x if v == 1) for x, _ in rows)
            nb = max(NB, 2 ** nmax)
            MASK = np.zeros((P, nb, m)); SIGN = np.zeros((P, nb)); ZP = np.zeros((P, self.nb)); CNT = np.zeros(P)
            for p, ((x, z), c) in enumerate(rows.items()):
                x = np.array(x); Dn = np.where(x == 1)[0]; S = (x == 0).astype(float)
                subsets = itertools.chain.from_iterable(itertools.combinations(Dn, r) for r in range(len(Dn) + 1))
                for j, Bset in enumerate(subsets):
                    mk = S.copy(); mk[list(Bset)] = 1.0
                    MASK[p, j] = mk; SIGN[p, j] = (-1.0) ** len(Bset)
                ZP[p] = z; CNT[p] = c
            Dm[o] = tuple(jnp.asarray(a) for a in (MASK, SIGN, ZP, CNT))
        for o in OTHER:
            X = Xmap[o]; Z = self.zmat(o)
            Di[o] = tuple(jnp.asarray(a) for a in ((X == 0).astype(float), (X == 1).astype(float), Z))
        return Dm, Di


def ll_group(d, lmu, beta, dep, family):
    MASK, SIGN, ZP, CNT = d
    mut = jnp.exp(lmu)[None, :] * jnp.exp(ZP @ beta)[:, None]
    M = jnp.einsum('psm,pm->ps', MASK, mut)
    logL = log_lt(family, M, dep)
    live = SIGN != 0
    lmax = jnp.max(jnp.where(live, logL, -jnp.inf), axis=1)
    lmax = jnp.where(jnp.isfinite(lmax), lmax, 0.0)
    s = jnp.sum(jnp.where(live, SIGN * jnp.exp(logL - lmax[:, None]), 0.0), axis=1)
    return jnp.sum(CNT * (lmax + jnp.log(jnp.maximum(s, 1e-300))))


def ll_ind(d, lmu, beta):
    x0, x1, Z = d
    mut = jnp.exp(lmu)[None, :] * jnp.exp(Z @ beta)[:, None]
    return jnp.sum(x0 * (-mut)) + jnp.sum(x1 * am.log1mexp(-mut))


class Model:
    """parameters: log mu (NS) | beta (one per covariate) | dependence parameter per origin of `common`
    (the other multi origins are independent, as are the origins with fewer than five streams)."""

    def __init__(self, family, design, common=tuple(multi)):
        self.family, self.design, self.common = family, design, list(common)
        self.i_beta = NS
        self.i_dep = {o: NS + design.nb + j for j, o in enumerate(self.common)}
        self.k = NS + design.nb + len(self.common)
        fam, i_dep, nbeta = family, self.i_dep, design.nb

        def negll(th, D):
            Dm, Di = D
            beta = th[NS:NS + nbeta]
            tot = 0.0
            for o in multi:
                lmu = th[SLOTS[o]]
                if o in i_dep:
                    tot += ll_group(Dm[o], lmu, beta, th[i_dep[o]], fam)
                else:
                    tot += ll_group(Dm[o], lmu, beta, 0.0, 'none')
            for o in OTHER:
                tot += ll_ind(Di[o], th[SLOTS[o]], beta)
            return -tot
        self.f = jax.jit(negll); self.g = jax.jit(jax.grad(negll))

    def start(self, mu0=None, dep0=None):
        x = np.zeros(self.k); b = []
        for s in SIDS:
            x[SIDX[s]] = np.log(mu0[s]) if mu0 else np.log(0.05)
        b += [(-12.0, 3.0)] * NS
        b += [(-6.0, 6.0)] * self.design.nb
        lo, hi = DEP_BOUNDS[self.family]
        for o in self.common:
            v = (dep0 or {}).get(o, 0.6 if self.family == 'stable' else np.log(0.3))
            x[self.i_dep[o]] = float(np.clip(v, lo, hi)); b.append((lo, hi))
        return x, b

    def fit(self, D, x0=None, fixed=None, starts=None, mu0=None):
        best = None
        cands = [x0] if x0 is not None else (starts or [None])
        for st in cands:
            x, b = self.start(mu0=mu0)
            if isinstance(st, np.ndarray):
                x = st.copy()
            elif isinstance(st, dict):
                x, b = self.start(mu0=mu0, dep0=st)
            if fixed:
                for j, v in fixed.items():
                    x[j] = v; b[j] = (v, v)
            r = minimize(lambda z: float(self.f(jnp.asarray(z), D)), x, jac=lambda z: np.asarray(self.g(jnp.asarray(z), D)),
                         method='L-BFGS-B', bounds=b, options=dict(maxiter=5000, ftol=1e-14, gtol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
        return best

    def profile(self, D, j, xhat, nhat, cut, lo, hi):
        """interval of parameter j where 2 (profile nll - nhat) <= cut; boundary values when the cut is not reached"""
        def pf(v):
            r = self.fit(D, x0=xhat, fixed={j: v})
            return 2 * (r.fun - nhat) - cut if np.isfinite(r.fun) else 1e6
        v = float(xhat[j])
        L = lo if pf(lo) <= 0 else brentq(pf, lo, v, xtol=1e-3)
        U = hi if pf(hi) <= 0 else brentq(pf, v, hi, xtol=1e-3)
        return float(L), float(U)

    def npar(self):
        return self.k


def mu_dict(x):
    return {s: float(np.exp(x[SIDX[s]])) for s in SIDS}
