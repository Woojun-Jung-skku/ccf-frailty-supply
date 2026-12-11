"""Paper S v2.2: trade and publication records fused in one likelihood (model F, Section 3.4 and S10).

Model F (additive gamma frailty, S-0 form). In origin group g and month t, stream i of technology cluster k(i) has the
frailty
    eta_it = U_gt + V_{g,k(i),t},   U_gt ~ Gamma(omega * a_g, a_g),   V_gkt ~ Gamma((1 - omega) * a_g, a_g),
all independent, so that every stream's frailty is Gamma(a_g, a_g) (alpha_c = a_g, as in the origin model) and the
frailties of two streams of the origin have correlation 1 in the same cluster and omega in different clusters.
omega = 1 is the origin structure of Section 5.2; omega = 0 is a frailty per origin x cluster group with one alpha_c per
origin. (The paper writes omega; varphi there denotes the supply structure.)
The clusters are the technology clusters that publication records define (association strength, average linkage,
number of clusters by the silhouette; S9), read from work/app/app_v09_publications.json.
Likelihood: S-0 form without item dispersion, P(no onset | eta) = exp(-mu_it eta) with mu_it = mu_i exp(beta H_t) for the
China streams; the probability of an onset pattern is a signed sum of joint survival functions (inclusion-exclusion
over the onset set), each a product of gamma Laplace transforms.
Computes
 1. fits with omega = 1 and with omega free (one omega for the three origins), LR, boundary p-value, AIC;
 2. a parametric bootstrap of the LR under the fitted origin model (argument 1: number of replicates);
 3. profile-likelihood intervals of omega and of the three alpha_c (90% and 97.5%);
 4. P(two or more inputs disrupted) in an ordinary month at the fitted values, with the pairwise formula (10);
 5. the range over model F: every omega in [0, 1] (the profile interval), and for each omega the product of the
    per-origin profile intervals of alpha_c given omega at level 0.90 ** (1 / 3), as Theta_s in Section 3.5; exact
    range by coordinate search (conditional quasi-Monte Carlo of sysprob.py with common random numbers since v2.3;
    plain Monte Carlo with common seeds in v2.2), pairwise formula as a check;
 6. sensitivity: cosine clusters; one omega per origin.
Output: work/app/app_v10_fusion.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, itertools, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np
from scipy import stats
from scipy.optimize import minimize, brentq
import jax, jax.numpy as jnp
import app_model2 as am
from app_model2 import GROUPS, multi, origins, T, H1, W
import ccffit2 as cf
import ccfmodel as cm
import sysprob as sp
jax.config.update('jax_enable_x64', True)

t0 = time.time()
SCOPE = 'China'
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
PUB = json.load(open(f'{W}/app_v09_publications.json'))
MAIN = json.load(open(f'{W}/app_v07_main.json'))
SHARES = MAIN['shares']
INPUTS = sorted({int(s.split('_')[0]) for s in SHARES})
ORDER = list(origins.index)
OTHER = [o for o in ORDER if o not in multi]
SIDS = [s for o in ORDER for s in GROUPS[o][0]]
SIDX = {s: k for k, s in enumerate(SIDS)}
NS = len(SIDS)
NB = 64                      # subsets of the onset set: up to six onsets in one origin-month
PBUCKET = 128                # patterns per origin (padded)
LOG_TH_MIN, LOG_TH_MAX = cf.LOG_TH_MIN, cf.LOG_TH_MAX
OUT = dict(model='additive gamma frailty: origin component (share omega) + technology-cluster component (share 1 - omega)')


def labels(kind):
    return {int(c): int(l) for c, l in PUB['clusters'][kind]['clusters'].items()}


# ---------------------------------------------------------------- data
def pack_origin(o, X, lab):
    sids = GROUPS[o][0]
    m = len(sids)
    cl = [lab[int(s.split('_')[0])] for s in sids]
    ks = sorted(set(cl))
    K = np.zeros((m, len(ks)))
    for i, c in enumerate(cl):
        K[i, ks.index(c)] = 1.0
    h = H1 if o == SCOPE else np.zeros(T, int)
    rows = {}
    for t in range(T):
        key = (tuple(int(v) for v in X[t]), int(h[t]))
        rows[key] = rows.get(key, 0) + 1
    nmax = max(sum(1 for v in x if v == 1) for x, _ in rows)
    nb = max(NB, 2 ** nmax)
    P = max(PBUCKET, int(2 ** np.ceil(np.log2(len(rows)))))
    MASK = np.zeros((P, nb, m)); SIGN = np.zeros((P, nb)); HF = np.zeros(P); CNT = np.zeros(P)
    for p, ((x, hh), c) in enumerate(rows.items()):
        x = np.array(x); D = np.where(x == 1)[0]; S = (x == 0).astype(float)
        subsets = itertools.chain.from_iterable(itertools.combinations(D, r) for r in range(len(D) + 1))
        for j, Bset in enumerate(subsets):
            mk = S.copy(); mk[list(Bset)] = 1.0
            MASK[p, j] = mk; SIGN[p, j] = (-1.0) ** len(Bset)
        HF[p] = hh; CNT[p] = c
    return tuple(jnp.asarray(a) for a in (MASK, SIGN, HF, CNT, K))


def pack_ind(o, X):
    x1 = jnp.asarray((X == 1).astype(float)); x0 = jnp.asarray((X == 0).astype(float))
    return x0, x1


def pack_all(Xmap, lab):
    return ({o: pack_origin(o, Xmap[o], lab) for o in multi}, {o: pack_ind(o, Xmap[o]) for o in OTHER})


# ---------------------------------------------------------------- parameters: log mu (NS) | beta | log theta_g (multi) | omega (1 or per origin)
I_BETA = NS
I_TH = {o: NS + 1 + j for j, o in enumerate(multi)}


def layout(per_origin_omega):
    i_omega = {o: NS + 1 + len(multi) + (j if per_origin_omega else 0) for j, o in enumerate(multi)}
    k = NS + 1 + len(multi) + (len(multi) if per_origin_omega else 1)
    return i_omega, k


def ll_origin(d, lmu, beta, log_th, omega):
    MASK, SIGN, HF, CNT, K = d
    th = jnp.exp(log_th)
    mut = jnp.exp(lmu)[None, :] * jnp.exp(beta * HF)[:, None]               # P x m
    M = jnp.einsum('psm,pm->ps', MASK, mut)                                   # P x NB
    Mk = jnp.einsum('psm,pm,mk->psk', MASK, mut, K)                           # P x NB x clusters
    logL = -omega * jnp.log1p(M * th) / th - (1.0 - omega) * jnp.sum(jnp.log1p(Mk * th), axis=2) / th
    live = SIGN != 0
    lmax = jnp.max(jnp.where(live, logL, -jnp.inf), axis=1)
    lmax = jnp.where(jnp.isfinite(lmax), lmax, 0.0)
    s = jnp.sum(jnp.where(live, SIGN * jnp.exp(logL - lmax[:, None]), 0.0), axis=1)
    lp = lmax + jnp.log(jnp.maximum(s, 1e-300))
    return jnp.sum(CNT * lp)


def ll_ind(d, lmu):
    x0, x1 = d
    mu = jnp.exp(lmu)
    return jnp.sum(x0 @ (-mu)) + jnp.sum(x1 @ am.log1mexp(-mu))


SLOTS = {o: np.array([SIDX[s] for s in GROUPS[o][0]]) for o in ORDER}


def make_negll(per_origin_omega):
    i_omega, _ = layout(per_origin_omega)

    def negll(th, D):
        dm, di = D
        tot = 0.0
        for o in multi:
            beta = th[I_BETA] if o == SCOPE else 0.0
            tot += ll_origin(dm[o], th[SLOTS[o]], beta, th[I_TH[o]], th[i_omega[o]])
        for o in OTHER:
            tot += ll_ind(di[o], th[SLOTS[o]])
        return -tot
    return jax.jit(negll), jax.jit(jax.grad(negll))


NEG = {False: make_negll(False), True: make_negll(True)}


def start_vector(per_origin_omega, omega0=0.5, ac=None):
    i_omega, k = layout(per_origin_omega)
    x = np.zeros(k)
    for o in ORDER:
        for s in GROUPS[o][0]:
            x[SIDX[s]] = np.log(MAIN['mu_S1'][o][s])
    x[I_BETA] = MAIN['fits']['beta']['hat']
    for o in multi:
        a = (ac or {}).get(o, MAIN['alpha_c'][o]['ac_hat'])
        x[I_TH[o]] = np.clip(-np.log(a), LOG_TH_MIN, LOG_TH_MAX)
    for o in multi:
        x[i_omega[o]] = omega0
    b = [(-12.0, 3.0)] * NS + [(-6.0, 6.0)] + [(LOG_TH_MIN, LOG_TH_MAX)] * len(multi)
    b += [(0.0, 1.0)] * (k - len(b))
    return x, b


def fit(D, per_origin_omega=False, x0=None, fixed=None, starts=None):
    f, g = NEG[per_origin_omega]
    best = None
    cands = [x0] if x0 is not None else (starts or [None])
    for st in cands:
        x, b = start_vector(per_origin_omega)
        if isinstance(st, np.ndarray):
            x = st.copy()
        elif isinstance(st, dict):
            x, b = start_vector(per_origin_omega, **st)
        if fixed:
            for j, v in fixed.items():
                x[j] = v; b[j] = (v, v)
        r = minimize(lambda z: float(f(jnp.asarray(z), D)), x, jac=lambda z: np.asarray(g(jnp.asarray(z), D)),
                     method='L-BFGS-B', bounds=b, options=dict(maxiter=5000, ftol=1e-14, gtol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    return best


def ac_of(x, o):
    return float(np.exp(-x[I_TH[o]]))


def live(a):
    return a is not None and np.isfinite(a) and a < 5e3


def profile(D, j, xhat, nhat, cut, lo, hi, per_origin_omega=False, extra_fixed=None):
    """interval of parameter j (own scale) where 2 * (profile nll - nhat) <= cut; boundary values when not reached.
    extra_fixed: other parameters held fixed (for intervals given omega)"""
    pf = lambda v: 2 * (fit(D, per_origin_omega, x0=xhat, fixed={**(extra_fixed or {}), j: v}).fun - nhat) - cut
    v = xhat[j]
    L = lo if pf(lo) <= 0 else brentq(pf, lo, v, xtol=1e-3)
    U = hi if pf(hi) <= 0 else brentq(pf, v, hi, xtol=1e-3)
    return float(L), float(U)


# ---------------------------------------------------------------- system: P(two or more inputs disrupted)
def marginal_hazards(x, per_origin_omega=False):
    """-log P(no onset) per stream in an ordinary month at the fitted values (does not depend on omega)"""
    mh = {}
    for o in ORDER:
        mu = np.exp(x[SLOTS[o]])
        a = ac_of(x, o) if o in multi else np.inf
        mh[o] = a * np.log1p(mu / a) if live(a) else mu
    return mh


_PTS = {}


def p_two(mh, ac_map, omega_map, lab, k=2, moved=()):
    """P(k or more inputs disrupted) under model F by conditional quasi-Monte Carlo (sysprob.py, since v2.3; plain Monte
    Carlo over 400,000 months in v2.2): exact given the frailties U and V, which are drawn at randomised Sobol points
    that are the same for every call with the same clusters (common random numbers across omega and alpha_c)."""
    cluster_of = {s: lab[int(s.split('_')[0])] for s in SIDS}
    lay = sp.fused_layout({o: GROUPS[o][0] for o in multi}, cluster_of)
    if len(lay) not in _PTS:
        _PTS[len(lay)] = sp.Points(len(lay))
    st = [(s, o, float(mh[o][j])) for o in ORDER for j, s in enumerate(GROUPS[o][0])]
    inp = sp.Inputs(SHARES, SIDS, thr=0.5)
    acm = {o: ac_map.get(o, np.inf) for o in multi}
    return sp.fused_p(inp, st, acm, omega_map, lay, cluster_of, k=k, pts=_PTS[len(lay)], moved=moved)


def p_two_pairwise(mh, ac_map, omega_map, lab, detail=False):
    """pairwise formula (10) with the covariances of the conditional reliabilities under model F; with detail, also the
    first-order terms by pair and by origin (percentage points by which each raises P(two or more))"""
    p = {s: float(np.exp(-mh[o][j])) for o in ORDER for j, s in enumerate(GROUPS[o][0])}
    inputs2 = {}
    for s in p:
        inputs2.setdefault(s.split('_')[0], []).append(s)
    h2 = cm.ReliabilityPolynomial(list(p), inputs=inputs2, shares=SHARES, k_fail=2, thr=0.5)
    groups, covs = [], []
    for o in multi:
        a = ac_map.get(o, np.inf)
        if not live(a):
            continue
        sids = GROUPS[o][0]; omega = omega_map[o]
        mu_a = a * np.expm1(mh[o] / a)
        cl = [lab[int(s.split('_')[0])] for s in sids]
        m = len(sids); C = np.zeros((m, m))
        pm = (1 + mu_a / a) ** (-a)
        for i in range(m):
            for j in range(i + 1, m):
                if cl[i] == cl[j]:
                    joint = (1 + (mu_a[i] + mu_a[j]) / a) ** (-a)
                else:
                    joint = ((1 + (mu_a[i] + mu_a[j]) / a) ** (-omega * a) * (1 + mu_a[i] / a) ** (-(1 - omega) * a)
                             * (1 + mu_a[j] / a) ** (-(1 - omega) * a))
                C[i, j] = C[j, i] = joint - pm[i] * pm[j]
        groups.append(list(sids)); covs.append(C)
    base = h2(p)
    imp = cm.importance_pairwise(h2, p, groups, covs) if groups else dict(total=0.0, per_group=[], per_pair={})
    val = float(1 - (base + imp['total']))
    if not detail:
        return val
    pairs = sorted(((f'{i} & {j}', -100 * t) for (i, j), t in imp['per_pair'].items()), key=lambda kv: -kv[1])
    return val, dict(independence=float(1 - base), by_origin={g[0].split('_')[1]: -100 * t for g, t in zip(groups, imp['per_group'])},
                     top_pairs=pairs[:6])


# ---------------------------------------------------------------- analysis for one cluster labelling
XOBS = {o: GROUPS[o][1] for o in ORDER}


def analyse(kind, per_origin_omega=False, full=True):
    lab = labels(kind)
    D = pack_all(XOBS, lab)
    i_omega, k = layout(per_origin_omega)
    r1 = fit(D, per_origin_omega, fixed={j: 1.0 for j in set(i_omega.values())})
    rF = fit(D, per_origin_omega, starts=[dict(omega0=v) for v in (0.1, 0.5, 0.9)] + [r1.x])
    lr = float(2 * (r1.fun - rF.fun))
    res = dict(kind=kind, per_origin_omega=per_origin_omega, clusters=PUB['clusters'][kind]['cluster_members'],
               nll_origin=float(r1.fun), nll_fused=float(rF.fun), npar_origin=k - len(set(i_omega.values())), npar_fused=k,
               lr=lr, p_boundary=float(0.5 * stats.chi2.sf(max(lr, 0.0), 1)),
               omega_hat={o: float(rF.x[i_omega[o]]) for o in multi}, ac_hat={o: ac_of(rF.x, o) for o in multi},
               ac_hat_origin_model={o: ac_of(r1.x, o) for o in multi}, beta=float(rF.x[I_BETA]))
    res['aic_origin'] = 2 * res['nll_origin'] + 2 * res['npar_origin']
    res['aic_fused'] = 2 * res['nll_fused'] + 2 * res['npar_fused']
    print(f"[{kind}{', omega per origin' if per_origin_omega else ''}] nll origin {r1.fun:.4f} fused {rF.fun:.4f} LR {lr:.3f} "
          f"p {res['p_boundary']:.4f}; omega {res['omega_hat']}; ac {res['ac_hat']}  ({time.time() - t0:.0f}s)")
    if not full:
        return res, D, r1, rF
    cut90 = float(stats.chi2.ppf(0.90, 1)); cut975 = float(stats.chi2.ppf(0.975, 1))
    j = i_omega[multi[0]]
    res['omega_90'] = profile(D, j, rF.x, rF.fun, cut90, 0.0, 1.0)
    res['omega_975'] = profile(D, j, rF.x, rF.fun, cut975, 0.0, 1.0)
    grid = np.linspace(0, 1, 21)
    res['omega_profile'] = [(float(v), float(2 * (fit(D, x0=rF.x, fixed={j: v}).fun - rF.fun))) for v in grid]
    res['ac_90'], res['ac_975'] = {}, {}
    for o in multi:
        for lev, c in (('ac_90', cut90), ('ac_975', cut975)):
            L, U = profile(D, I_TH[o], rF.x, rF.fun, c, LOG_TH_MIN, LOG_TH_MAX)
            res[lev][o] = [float(np.exp(-U)), float(np.exp(-L)) if L > LOG_TH_MIN + 1e-6 else float('inf')]
    print(f"   omega 90% {res['omega_90']} 97.5% {res['omega_975']}; ac 97.5% {res['ac_975']}  ({time.time() - t0:.0f}s)")
    # system
    mh = marginal_hazards(rF.x)
    omegas = {o: res['omega_hat'][o] for o in multi}
    sysr = dict(independence=p_two(mh, {}, omegas, lab), fitted=p_two(mh, res['ac_hat'], omegas, lab),
                fitted_pairwise=p_two_pairwise(mh, res['ac_hat'], omegas, lab))
    res['system'] = sysr
    print(f"   P(two or more): independence {100 * sysr['independence']:.3f}% fitted {100 * sysr['fitted']:.3f}% "
          f"(pairwise {100 * sysr['fitted_pairwise']:.3f}%)  ({time.time() - t0:.0f}s)")
    return res, D, r1, rF


# ---------------------------------------------------------------- range over model F with omega as a structure index
def range_over_omega(kind, omegas=None, n_groups=3):
    """omega indexes the structures between the origin structure (omega = 1) and the origin x technology structure with one
    alpha_c per origin (omega = 0). The trade records do not bound it (profile interval [0, 1]), so every omega in [0, 1] is
    a candidate. For each omega, Theta(omega) is the product of the profile intervals of the alpha_c of the three origins
    given omega, each at level 0.90 ** (1 / 3) as Theta_s of a structure (Section 3.5), and the margins are held at the
    estimates given omega. The range is the union over omega of the exact ranges over Theta(omega), found by coordinate
    search on a grid from the corner of strongest dependence (maximum) and from independence (minimum)."""
    lab = labels(kind)
    D = pack_all(XOBS, lab)
    i_omega, _ = layout(False); j = i_omega[multi[0]]
    lev = 0.90 ** (1 / n_groups); cut = float(stats.chi2.ppf(lev, 1))
    rF = fit(D, starts=[dict(omega0=v) for v in (0.1, 0.5, 0.9)])
    if omegas is None:
        omegas = np.linspace(0.0, 1.0, 11)
    rows = []
    for ph in omegas:
        x0 = rF.x.copy(); x0[j] = ph
        r = fit(D, fixed={j: float(ph)}, starts=[x0])
        ac_hat = {o: ac_of(r.x, o) for o in multi}
        lo, hi = {}, {}
        for o in multi:
            L, U = profile(D, I_TH[o], r.x, r.fun, cut, LOG_TH_MIN, LOG_TH_MAX, extra_fixed={j: float(ph)})
            lo[o] = float(np.exp(-U)); hi[o] = float(np.exp(-L)) if L > LOG_TH_MIN + 1e-6 else float('inf')
        mh = marginal_hazards(r.x)
        phm = {o: float(ph) for o in multi}
        grids = {o: list(np.exp(np.linspace(np.log(lo[o]), np.log(min(hi[o], 1e4)), 7))) + [np.inf] for o in multi}
        indep = p_two(mh, {}, phm, lab)
        corner = p_two(mh, lo, phm, lab)
        ext = {}
        for sense, start, sval in (('max', dict(lo), corner), ('min', {o: np.inf for o in multi}, indep)):
            cur, val = dict(start), sval
            for _ in range(3):                             # coordinate search, up to three sweeps
                changed = False
                for o in multi:
                    for a in grids[o]:
                        trial = dict(cur); trial[o] = a
                        v = p_two(mh, trial, phm, lab)
                        if (sense == 'max' and v > val + 1e-12) or (sense == 'min' and v < val - 1e-12):
                            cur, val, changed = trial, v, True
                if not changed:
                    break
            ext[sense] = dict(p_two=val, ac={o: (float(a) if np.isfinite(a) else None) for o, a in cur.items()},
                              pairwise=p_two_pairwise(mh, cur, phm, lab))
        row = dict(omega=float(ph), lr=float(2 * (r.fun - rF.fun)), ac_hat=ac_hat, ac_lo=lo, ac_hi=hi,
                   independence=indep, fitted=p_two(mh, ac_hat, phm, lab), corner=corner, max=ext['max'], min=ext['min'])
        rows.append(row)
        print(f"   omega {ph:.2f}: LR {row['lr']:.2f}; ac_lo {', '.join(f'{o} {lo[o]:.3g}' for o in multi)}; "
              f"P2 indep {100 * indep:.3f} fitted {100 * row['fitted']:.3f} corner {100 * corner:.3f} "
              f"range {100 * ext['min']['p_two']:.3f}--{100 * ext['max']['p_two']:.3f}% "
              f"(pairwise max {100 * ext['max']['pairwise']:.3f})  ({time.time() - t0:.0f}s)", flush=True)
    imax = max(rows, key=lambda r_: r_['max']['p_two']); imin = min(rows, key=lambda r_: r_['min']['p_two'])
    out = dict(level=lev, cut=cut, rows=rows, min=imin['min']['p_two'], max=imax['max']['p_two'],
               omega_at_min=imin['omega'], omega_at_max=imax['omega'])
    # first-order terms at the upper end: which pairs raise it
    x0 = rF.x.copy(); x0[j] = imax['omega']
    r = fit(D, fixed={j: imax['omega']}, starts=[x0])
    acm = {o: (a if a is not None else np.inf) for o, a in imax['max']['ac'].items()}
    _, out['upper_end_terms'] = p_two_pairwise(marginal_hazards(r.x), acm, {o: imax['omega'] for o in multi}, lab, detail=True)
    print('   terms at the upper end:', out['upper_end_terms'], flush=True)
    print(f"[{kind}] range over omega in [0, 1], Theta(omega) at level {lev:.4f}: {100 * out['min']:.3f}--{100 * out['max']:.3f}% "
          f"(min at omega {out['omega_at_min']:.1f}, max at omega {out['omega_at_max']:.1f})", flush=True)
    return out


# ---------------------------------------------------------------- parametric bootstrap of the LR under the origin model
def simulate_origin(x, rng):
    Xs = {}
    for o in ORDER:
        X = XOBS[o]; act = X >= 0
        mu = np.exp(x[SLOTS[o]])
        if o in multi:
            a = ac_of(x, o)
            eta = rng.gamma(a, 1 / a, size=T) if live(a) else np.ones(T)
            hmul = np.exp(x[I_BETA] * H1) if o == SCOPE else np.ones(T)
            pon = 1 - np.exp(-np.outer(eta * hmul, mu))
        else:
            pon = np.tile(1 - np.exp(-mu), (T, 1))
        Xs[o] = np.where(act, (rng.random(X.shape) < pon).astype(int), -1)
    return Xs


def bootstrap(kind, r1, nboot):
    lab = labels(kind)
    rng = np.random.default_rng(20261211)
    lrs = []
    for b in range(nboot):
        Xs = simulate_origin(r1.x, rng)
        Db = pack_all(Xs, lab)
        b1 = fit(Db, fixed={layout(False)[0][multi[0]]: 1.0}, starts=[r1.x])
        bF = fit(Db, starts=[dict(omega0=0.3), b1.x])
        lrs.append(max(0.0, float(2 * (b1.fun - bF.fun))))
        if (b + 1) % 50 == 0:
            print(f"   bootstrap {b + 1}/{nboot}  ({time.time() - t0:.0f}s)")
    return np.array(lrs)


if __name__ == '__main__':
    RES = {}
    res, D, r1, rF = analyse('assoc')
    RES['assoc'] = res
    if NBOOT > 0:
        lrs = bootstrap('assoc', r1, NBOOT)
        res['bootstrap'] = dict(n=int(NBOOT), p=float(np.mean(lrs >= res['lr'] - 1e-9)), share_zero=float(np.mean(lrs < 1e-6)),
                                q90=float(np.quantile(lrs, 0.90)), q95=float(np.quantile(lrs, 0.95)))
        print(f"   bootstrap p {res['bootstrap']['p']:.3f}; share at zero {res['bootstrap']['share_zero']:.2f}; "
              f"95% quantile {res['bootstrap']['q95']:.2f}")
    RES['cosine'], _, _, _ = analyse('cosine')
    RES['assoc_omega_per_origin'], _, _, _ = analyse('assoc', per_origin_omega=True, full=False)
    for kind in ('assoc', 'cosine'):
        RES[kind]['range_over_omega'] = range_over_omega(kind)
    OUT['results'] = RES
    OUT['elapsed_s'] = time.time() - t0
    json.dump(OUT, open(f'{W}/app_v10_fusion.json', 'w'), indent=1, default=float)
    print('done', round(OUT['elapsed_s']), 's')
