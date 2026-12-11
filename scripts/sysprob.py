"""Paper S v2.3: system probabilities by conditional quasi-Monte Carlo (Section 3.5 and S11).

Given the frailties, the streams are independent. So the probability that k or more inputs are disrupted, given the
frailties, is exact: for each input, a sum over the subsets of its sources whose import shares exceed the threshold, and
then a Poisson-binomial distribution over the inputs. Only the frailties are sampled, by the inverse distribution function
at scrambled Sobol points. Hence
 - the value at independence is exact, because there is no frailty to sample;
 - the error is far smaller than that of plain Monte Carlo over every stream (v2.2 and earlier);
 - the same points serve every parameter value (common random numbers), so the value changes smoothly with the
   parameters and coordinate searches and differences between structures are not disturbed by sampling noise.
The error is estimated from R independent scramblings of the Sobol points (standard error of the mean of R estimates).

Frailty components: each stream loads on a set of latent components and its frailty is their sum (the origin structure
has one component per origin group; the origin x cluster structure one per group; model F one origin component and one
cluster component per origin). Streams without components are independent (frailty 1).
Conditional on the frailty eta_i of stream i, P(no onset) = exp(-lam_i * eta_i).
"""
import itertools
import numpy as np
from scipy import special, stats
from scipy.stats import qmc

N_POINTS = 2 ** 14          # points per scrambling
N_SCRAMBLE = 8              # independent scramblings (the error estimate uses their spread)
SEED = 20261211


class Inputs:
    """The application's structure: an input is disrupted when interrupted streams carry more than `thr` of its import
    value; the product is disrupted when k or more inputs are disrupted."""

    def __init__(self, shares, sids, thr=0.5):
        self.sids = list(sids)
        idx = {s: k for k, s in enumerate(self.sids)}
        self.codes = sorted({int(s.split('_')[0]) for s in shares})
        self.cols, self.dis = [], []
        for c in self.codes:
            cols = [idx[s] for s in shares if int(s.split('_')[0]) == c]
            w = np.array([shares[self.sids[k]] for k in cols])
            bits = np.array(list(itertools.product([0, 1], repeat=len(cols))), bool)
            self.cols.append(np.array(cols)); self.dis.append(bits[(bits * w).sum(1) > thr + 1e-12])
        self.thr = thr

    def p_input(self, q):
        """q: (n, K) conditional interruption probabilities -> (n, I) conditional disruption probabilities"""
        out = np.empty((q.shape[0], len(self.codes)))
        for j, (cols, dis) in enumerate(zip(self.cols, self.dis)):
            if len(dis) == 0:
                out[:, j] = 0.0
                continue
            qc = q[:, cols][:, None, :]
            out[:, j] = np.where(dis[None], qc, 1.0 - qc).prod(2).sum(1)
        return out


def tail(pdis, k):
    """P(at least k inputs disrupted) for conditionally independent inputs, rows of pdis = frailty points"""
    n, I = pdis.shape
    dist = np.zeros((n, k + 1)); dist[:, 0] = 1.0              # the last cell holds 'k or more'
    for j in range(I):
        p = pdis[:, j:j + 1]
        new = np.empty_like(dist)
        new[:, :1] = dist[:, :1] * (1 - p)
        if k > 1:
            new[:, 1:k] = dist[:, 1:k] * (1 - p) + dist[:, 0:k - 1] * p
        new[:, k:] = dist[:, k:] + dist[:, k - 1:k] * p
        dist = new
    return dist[:, k]


# ---------------------------------------------------------------- frailty families: sampling from uniforms and Laplace transforms
def gamma_draw(shape, rate, u):
    """Gamma(shape, rate) by the inverse distribution function; shape 0 gives 0"""
    if shape <= 0:
        return np.zeros_like(u)
    return special.gammaincinv(shape, u) / rate


def lognormal_draw(theta, u):
    """mean 1, variance theta"""
    s2 = np.log1p(theta)
    return np.exp(np.sqrt(s2) * special.ndtri(u) - s2 / 2)


def invgauss_draw(theta, u):
    """inverse Gaussian, mean 1, variance theta"""
    return stats.invgauss.ppf(u, mu=theta, scale=1.0 / theta)


def stable_draw(a, u1, u2):
    """positive stable with Laplace transform exp(-s^a), 0 < a < 1 (Kanter's representation; u2 gives the exponential)"""
    U = np.pi * np.clip(u1, 1e-12, 1 - 1e-12)
    E = -np.log(np.clip(u2, 1e-300, 1.0))
    return (np.sin(a * U) / np.sin(U) ** (1 / a)) * (np.sin((1 - a) * U) / E) ** ((1 - a) / a)


def log_lt(family, s, par):
    """log E exp(-s eta) for a frailty of mean 1 (gamma, lognormal, inverse Gaussian: variance par) or for the positive
    stable frailty (par = a); s >= 0"""
    if family == 'gamma':
        return -np.log1p(par * s) / par
    if family == 'invgauss':
        return (1.0 - np.sqrt(1.0 + 2.0 * par * s)) / par
    if family == 'stable':
        return -np.power(s, par)
    if family == 'lognormal':
        z, w = np.polynomial.hermite_e.hermegauss(80)
        w = w / w.sum(); s2 = np.log1p(par)
        eta = np.exp(np.sqrt(s2) * z - s2 / 2)
        s = np.asarray(s, float)
        return special.logsumexp(-np.multiply.outer(s, eta) + np.log(w), axis=-1)
    raise ValueError(family)


def lam_for_margin(family, m, par):
    """conditional intensity lam with E exp(-lam eta) = exp(-m) (the margin held fixed when the frailty changes)"""
    m = np.asarray(m, float)
    if family == 'gamma':
        return par * np.expm1(m / par)
    if family == 'invgauss':
        return m + par * m ** 2 / 2
    if family == 'stable':
        return m ** (1.0 / par)
    if family == 'lognormal':
        out = np.empty_like(m)
        for i, mi in np.ndenumerate(m):
            lo, hi = mi, mi
            while -log_lt('lognormal', hi, par) < mi:
                hi *= 2
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if -log_lt('lognormal', mid, par) < mi:
                    lo = mid
                else:
                    hi = mid
            out[i] = 0.5 * (lo + hi)
        return out
    raise ValueError(family)


class Points:
    """R scramblings of a Sobol sequence in `dim` dimensions (fixed seed, so every caller sees the same points)"""

    def __init__(self, dim, n=N_POINTS, r=N_SCRAMBLE, seed=SEED):
        self.dim, self.n, self.r = dim, n, r
        m = int(np.log2(n))
        self.U = [qmc.Sobol(dim, scramble=True, seed=seed + j).random_base2(m) if dim > 0 else np.zeros((n, 0))
                  for j in range(r)]


def p_k(inp, lam, comps, load, k=2, pts=None, return_se=False):
    """P(k or more inputs disrupted).
    lam: (K,) conditional intensities; comps: list of samplers f(U_block) -> (n,) values, one per latent component, each
    with its number of uniform dimensions (tuple (f, d)); load: (K, C) 0/1 matrix of stream loadings (rows of zeros:
    independent streams with frailty 1). pts: Points with dim >= sum of d."""
    lam = np.asarray(lam, float)
    if not comps:
        q = -np.expm1(-lam)[None, :]
        v = float(tail(inp.p_input(q), k)[0])
        return (v, 0.0) if return_se else v
    load = np.asarray(load, float)
    indep = load.sum(1) == 0
    est = []
    for U in pts.U:
        Z = np.empty((U.shape[0], len(comps))); col = 0
        for c, (f, d) in enumerate(comps):
            Z[:, c] = f(U[:, col:col + d]); col += d
        eta = Z @ load.T + indep[None, :]
        q = -np.expm1(-eta * lam[None, :])
        est.append(tail(inp.p_input(q), k).mean())
    est = np.array(est)
    v = float(est.mean()); se = float(est.std(ddof=1) / np.sqrt(len(est)))
    return (v, se) if return_se else v


def gamma_comp(shape, rate):
    return (lambda U, s=shape, r=rate: gamma_draw(s, r, U[:, 0]), 1)


def live(a):
    return a is not None and np.isfinite(a) and a < 5e3


def _unused(U):
    return np.zeros(U.shape[0])


def grouped_p(inp, streams, ac_map, groups, k=2, pts=None, moved=(), return_se=False):
    """one gamma frailty per group (origin structure, or origin x cluster structure).
    streams: list of (sid, group, m), m = marginal hazard -log P(no onset), in the order of inp.sids;
    ac_map: group -> alpha_c (missing, None, infinite or >= 5e3: independent); groups: the groups that may carry a frailty,
    in a fixed order, so that each keeps its own Sobol coordinate (common random numbers across calls);
    moved: streams that leave their group (independent, same margin)."""
    assert [s for s, _, _ in streams] == inp.sids
    lam = np.empty(len(streams)); load = np.zeros((len(streams), len(groups))); comps = []; any_live = False
    for g in groups:
        a = ac_map.get(g)
        comps.append(gamma_comp(a, a) if live(a) else (_unused, 1))
        any_live |= live(a)
    for i, (sid, g, m) in enumerate(streams):
        a = ac_map.get(g)
        if g in groups and live(a) and sid not in moved:
            lam[i] = lam_for_margin('gamma', m, a); load[i, groups.index(g)] = 1.0
        else:
            lam[i] = m
    return p_k(inp, lam, comps if any_live else [], load, k, pts, return_se)


def fused_layout(origin_groups, cluster_of):
    """component order for model F: for each origin, U_o and then V_{o,c} for its clusters (sorted).
    origin_groups: {origin: [sids]}, cluster_of: {sid: cluster}"""
    comps = []
    for o, sids in origin_groups.items():
        comps.append((o, None))
        for c in sorted({cluster_of[s] for s in sids}):
            comps.append((o, c))
    return comps


def fused_p(inp, streams, ac_map, omega_map, layout, cluster_of, k=2, pts=None, moved=(), return_se=False):
    """model F: eta_i = U_o + V_{o,c(i)}, U_o ~ Gamma(omega a, a), V ~ Gamma((1 - omega) a, a); streams as in grouped_p
    with group = origin; layout from fused_layout."""
    assert [s for s, _, _ in streams] == inp.sids
    lam = np.empty(len(streams)); load = np.zeros((len(streams), len(layout))); comps = []; any_live = False
    for o, c in layout:
        a = ac_map.get(o)
        if live(a):
            w = omega_map[o]
            comps.append(gamma_comp(w * a if c is None else (1 - w) * a, a)); any_live = True
        else:
            comps.append((_unused, 1))
    for i, (sid, o, m) in enumerate(streams):
        a = ac_map.get(o)
        if live(a) and (o, None) in layout and sid not in moved:
            lam[i] = lam_for_margin('gamma', m, a)
            load[i, layout.index((o, None))] = 1.0; load[i, layout.index((o, cluster_of[sid]))] = 1.0
        else:
            lam[i] = m
    return p_k(inp, lam, comps if any_live else [], load, k, pts, return_se)
