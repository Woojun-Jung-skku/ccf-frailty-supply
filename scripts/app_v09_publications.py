"""Paper S, S9: publication records as a second source of information on which streams share a cause.

Reads the archived panel (work/app/stream_events.csv) and the OpenAlex counts (work/app/app_v09_openalex.json,
written by fetch_openalex.py), and computes
 1. relatedness of the ten inputs from co-mention in the literature: association strength
    A_ab = n_ab N / (n_a n_b) (observed over expected co-mentions) and the cosine n_ab / sqrt(n_a n_b);
 2. the pair rule of Lemma 1 with external pair weights, in each origin group and pooled:
    level statistic   T_w = sum w_ab (O_ab - E_ab) / sqrt(sum w_ab^2 E_ab)            (null: fitted independence)
    contrast          C_w = sum (w_ab - wbar)(O_ab - E_ab) / sqrt(sum (w_ab - wbar)^2 E_ab), wbar = sum w E / sum E
                      (insensitive to a diffuse group frailty to first order; null: fitted origin frailty model)
    O_ab: months in which both streams start an interruption; E_ab: its expectation under the fitted independence
    model with the calendar term; p-values from a parametric bootstrap with the fitted margins;
 3. technology clusters of the inputs, from the publication relatedness alone (average linkage, number of clusters
    by the silhouette on the publication data); a frailty per origin x cluster group (S-0 form, calendar term on the
    China streams); fit, AIC, profile bounds; P(two or more inputs disrupted) at independence, at the fitted values
    and at the most dependent corner of the box with joint coverage about 0.90;
 4. research capability by author country for each input (shares of works), for the re-sourcing discussion.
Output: work/app/app_v09_publications.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, itertools, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize, brentq
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import jax, jax.numpy as jnp
import app_model2 as am
from app_model2 import (Model2, GROUPS, multi, origins, periods, T, H1, W, S1_STARTS, MMAX, AP_FIXED, pack,
                        ll_S1b, ll_INDb, profile_interval)
import ccffit2 as cf

t0 = time.time()
OUT = {}
SCOPE = 'China'
B = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
rng = np.random.default_rng(2026)
P = json.load(open(f'{W}/app_v09_openalex.json'))
CODES = sorted(int(c) for c in P['terms'])
SHORT = {280429: 'Rare gases', 280461: 'Silicon', 281111: 'HF', 281290: 'NF3 etc.', 282560: 'Ge oxides',
         282619: 'WF6 etc.', 370790: 'Photoresists', 381800: 'Wafers', 392099: 'Film (FPI)', 811292: 'Ga/Ge/In'}
OUT['retrieved'] = P['retrieved']; OUT['N'] = P['N']


# ---------------------------------------------------------------- 1. relatedness from co-mention
def relatedness(scope):
    N = P['N'][scope]; s = P['single'][scope]; pr = P['pair'][scope]
    A, C, n = {}, {}, {}
    for a, b in itertools.combinations(CODES, 2):
        nab = pr[f'{a}|{b}']; na = s[str(a)]; nb = s[str(b)]
        n[(a, b)] = nab
        A[(a, b)] = nab * N / (na * nb) if na * nb > 0 else 0.0
        C[(a, b)] = nab / np.sqrt(na * nb) if na * nb > 0 else 0.0
    return A, C, n


REL = {sc: relatedness(sc) for sc in P['N']}
A_all, C_all, n_all = REL['all']
OUT['relatedness'] = {sc: {f'{a}|{b}': dict(n=REL[sc][2][(a, b)], assoc=REL[sc][0][(a, b)], cosine=REL[sc][1][(a, b)])
                           for a, b in itertools.combinations(CODES, 2)} for sc in REL}
print('top related pairs (association strength, all works):')
for (a, b), v in sorted(A_all.items(), key=lambda kv: -kv[1])[:12]:
    print(f'   {SHORT[a]:>12} - {SHORT[b]:<12} A {v:8.1f}  cos {C_all[(a, b)]:.4f}  n {n_all[(a, b)]}')


def wfun(kind, scope='all'):
    A, C, _ = REL[scope]
    if kind == 'assoc':          # association strength on a log scale, floored at zero (pairs no closer than chance get 0)
        return {k: max(np.log(v), 0.0) if v > 0 else 0.0 for k, v in A.items()}
    if kind == 'cosine':
        return dict(C)
    raise ValueError(kind)


# ---------------------------------------------------------------- fitted models on the archived panel
M0 = Model2('IND', H=H1, scope=SCOPE); r0 = M0.fit()
M1 = Model2('S1', H=H1, scope=SCOPE); r1 = M1.fit(starts=S1_STARTS)
beta0 = float(r0.x[M0.i_beta]); beta1 = float(r1.x[M1.i_beta])
OUT['base'] = dict(nll_IND=float(r0.fun), nll_S1=float(r1.fun), aic_IND=2 * float(r0.fun) + 2 * M0.npar(),
                   aic_S1=2 * float(r1.fun) + 2 * M1.npar())
print(f"base fits: IND {r0.fun:.4f} S1 {r1.fun:.4f} ({time.time() - t0:.0f}s)")


def hmult(o, beta):
    return np.where(H1 == 1, np.exp(beta), 1.0) if o == SCOPE else np.ones(T)


def p_on_ind(o):
    mu = M0.mu(r0.x, o)
    return 1 - np.exp(-AP_FIXED * np.log1p(np.outer(hmult(o, beta0), mu) / AP_FIXED))


def sim_ind(o, nrep):
    sids, X = GROUPS[o]; act = X >= 0
    p = p_on_ind(o)
    return (rng.random((nrep,) + X.shape) < p[None]) & act[None]


def sim_s1(o, nrep):
    sids, X = GROUPS[o]; act = X >= 0
    mu = M1.mu(r1.x, o); ac = M1.alpha_c(r1.x, o); h = hmult(o, beta1)
    eta = rng.gamma(ac, 1 / ac, size=(nrep, T)) if ac < 5e3 else np.ones((nrep, T))
    lam = eta[:, :, None] * h[None, :, None] * mu[None, None, :]
    p = 1 - np.exp(-AP_FIXED * np.log1p(lam / AP_FIXED))
    return (rng.random((nrep,) + X.shape) < p) & act[None]


# ---------------------------------------------------------------- 2. weighted pair rule
def pair_setup(o, w):
    sids, X = GROUPS[o]; act = X >= 0; xo = (X == 1) & act
    codes = [int(s.split('_')[0]) for s in sids]
    pairs = list(itertools.combinations(range(len(sids)), 2))
    wv = np.array([w[tuple(sorted((codes[a], codes[b])))] for a, b in pairs])
    p = p_on_ind(o)
    E = np.array([(p[:, a] * p[:, b] * (act[:, a] & act[:, b])).sum() for a, b in pairs])
    O = np.array([(xo[:, a] & xo[:, b]).sum() for a, b in pairs])
    return sids, pairs, wv, E, O


def pair_counts(xb, pairs):
    xf = xb.astype(np.float32)
    G = np.einsum('bti,btj->bij', xf, xf)
    return np.stack([G[:, a, b] for a, b in pairs], axis=1)


def stats_from(O, E, wv):
    one = np.ones_like(wv)
    wbar = (wv * E).sum() / E.sum()
    wc = wv - wbar
    num = dict(T1=(O - E) @ one, Tw=(O - E) @ wv, Cw=(O - E) @ wc)
    var = dict(T1=E @ one, Tw=E @ wv ** 2, Cw=E @ wc ** 2)
    return num, var


def pair_tests(kind, scope_map):
    """scope_map: origin -> publication scope used for the weights of that origin's pairs"""
    res = {}
    pooled_obs = {k: [0.0, 0.0] for k in ('T1', 'Tw', 'Cw')}
    pooled_ind = {k: [np.zeros(B), np.zeros(B)] for k in ('T1', 'Tw', 'Cw')}
    pooled_s1 = {k: [np.zeros(B), np.zeros(B)] for k in ('T1', 'Tw', 'Cw')}
    for o in multi:
        w = wfun(kind, scope_map[o])
        sids, pairs, wv, E, O = pair_setup(o, w)
        num, var = stats_from(O, E, wv)
        Oi = pair_counts(sim_ind(o, B), pairs)
        Os = pair_counts(sim_s1(o, B), pairs)
        ni, _ = stats_from(Oi, E[None, :], wv)
        ns, _ = stats_from(Os, E[None, :], wv)
        d = dict(n_pairs=len(pairs), observed=int(O.sum()), expected=float(E.sum()))
        for k in ('T1', 'Tw', 'Cw'):
            z = num[k] / np.sqrt(var[k])
            d[k] = dict(z=float(z), p_ind=float(np.mean(ni[k] / np.sqrt(var[k]) >= z)),
                        p_s1=float(np.mean(ns[k] / np.sqrt(var[k]) >= z)))
            pooled_obs[k][0] += num[k]; pooled_obs[k][1] += var[k]
            pooled_ind[k][0] += ni[k]; pooled_ind[k][1] += var[k]
            pooled_s1[k][0] += ns[k]; pooled_s1[k][1] += var[k]
        # where the co-onsets fall: top third of pairs by publication relatedness
        top = wv >= np.quantile(wv, 2 / 3)
        d['top_third'] = dict(observed=int(O[top].sum()), expected=float(E[top].sum()), observed_rest=int(O[~top].sum()),
                              expected_rest=float(E[~top].sum()))
        d['pairs'] = [dict(pair=f'{sids[a]}|{sids[b]}', w=float(x), O=int(oo), E=float(ee))
                      for (a, b), x, oo, ee in sorted(zip(pairs, wv, O, E), key=lambda r: -r[1])]
        res[o] = d
    pooled = {}
    for k in ('T1', 'Tw', 'Cw'):
        z = pooled_obs[k][0] / np.sqrt(pooled_obs[k][1])
        pooled[k] = dict(z=float(z), p_ind=float(np.mean(pooled_ind[k][0] / np.sqrt(pooled_ind[k][1]) >= z)),
                         p_s1=float(np.mean(pooled_s1[k][0] / np.sqrt(pooled_s1[k][1]) >= z)))
    res['pooled'] = pooled
    return res


TESTS = {}
same = {o: 'all' for o in multi}
own = {'China': 'CN', 'Japan': 'JP', 'USA': 'US'}
for kind in ('assoc', 'cosine'):
    TESTS[f'{kind}_all'] = pair_tests(kind, same)
    TESTS[f'{kind}_own'] = pair_tests(kind, own)
OUT['pair_tests'] = TESTS
for key, R in TESTS.items():
    line = '; '.join(f"{o}: Tw z {R[o]['Tw']['z']:+.2f} (p {R[o]['Tw']['p_ind']:.3f}) Cw z {R[o]['Cw']['z']:+.2f} (p vs S1 {R[o]['Cw']['p_s1']:.3f})" for o in multi)
    print(f"[{key}] {line}; pooled Tw p {R['pooled']['Tw']['p_ind']:.3f}, Cw p {R['pooled']['Cw']['p_s1']:.3f}; T1 p {R['pooled']['T1']['p_ind']:.3f}")
print(f'pair tests done ({time.time() - t0:.0f}s)')


# ---------------------------------------------------------------- 3. technology clusters and an origin x cluster frailty
def clusters_from(kind, scope='all'):
    w = wfun(kind, scope)
    m = len(CODES)
    S = np.zeros((m, m))
    for (a, b), v in w.items():
        i, j = CODES.index(a), CODES.index(b); S[i, j] = S[j, i] = v
    S = S / S.max()
    D = 1 - S; np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method='average')
    best = None
    for k in range(3, 7):
        lab = fcluster(Z, k, criterion='maxclust')
        sil = []
        for i in range(m):
            same_ = [j for j in range(m) if lab[j] == lab[i] and j != i]
            if not same_:
                sil.append(0.0); continue
            a_ = D[i, same_].mean()
            b_ = min(D[i, [j for j in range(m) if lab[j] == c]].mean() for c in set(lab) if c != lab[i])
            sil.append((b_ - a_) / max(a_, b_))
        s = float(np.mean(sil))
        if best is None or s > best[0] + 1e-12:
            best = (s, k, lab)
    s, k, lab = best
    return {c: int(l) for c, l in zip(CODES, lab)}, k, s


class Model3:
    """S-0 frailty per arbitrary group (key -> (sids, X)); `common`: keys that carry a frailty; calendar term on keys in
    `covar_keys`. Same likelihood pieces as Model2."""

    def __init__(self, kind, groups, common, covar_keys, H=H1, ap_fixed=AP_FIXED):
        self.kind = kind; self.order = list(groups); self.groups = groups
        self.common = [g for g in common if kind != 'IND']
        self.nstream = {g: len(groups[g][0]) for g in self.order}
        self.H = np.asarray(H, int)
        self.covar = {g: g in covar_keys for g in self.order}
        self.data = {g: ((pack(groups[g][1][self.H == 0]), pack(groups[g][1][self.H == 1])) if self.covar[g]
                         else (pack(groups[g][1]),)) for g in self.order}
        k = 0; self.mu_slot = {}
        for g in self.order:
            self.mu_slot[g] = np.arange(k, k + MMAX); k += MMAX
        self.i_beta = k; k += 1
        self.gp = {}
        for g in self.common:
            self.gp[g] = k; k += 1
        self.k = k; self.log_ap = float(np.log(ap_fixed))
        data, covar, mu_slot, gp, i_beta, log_ap, order = self.data, self.covar, self.mu_slot, self.gp, self.i_beta, self.log_ap, self.order

        def negll(th):
            tot = 0.0
            for g in order:
                lmu = th[mu_slot[g]]
                sets = [(data[g][0], lmu), (data[g][1], lmu + th[i_beta])] if covar[g] else [(data[g][0], lmu)]
                for (U, C), lm in sets:
                    tot += ll_S1b(U, C, lm, log_ap, th[gp[g]]) if g in gp else ll_INDb(U, C, lm, log_ap)
            return -tot
        self.f = jax.jit(negll); self.g = jax.jit(jax.grad(negll))

    def start(self, th_c=0.5):
        x = np.zeros(self.k); b = []
        for g in self.order:
            X = self.groups[g][1]
            for j in range(MMAX):
                if j < X.shape[1]:
                    col = X[:, j]; act = col >= 0
                    pr = max(col[act].mean(), 0.3 / max(act.sum(), 1))
                    x[self.mu_slot[g][j]] = np.log(-np.log1p(-min(pr, 0.95))); b.append((-12, 3))
                else:
                    x[self.mu_slot[g][j]] = -30.0; b.append((-30.0, -30.0))
        x[self.i_beta] = 0.0; b.append((-6.0, 6.0))
        for g in self.common:
            x[self.gp[g]] = np.log(th_c); b.append((cf.LOG_TH_MIN, cf.LOG_TH_MAX))
        return x, b

    def fit(self, x0=None, fixed=None, starts=None):
        best = None
        cand = [x0] if x0 is not None else (starts or [None])
        for st in cand:
            x, b = self.start(**st) if isinstance(st, dict) else self.start()
            if isinstance(st, np.ndarray):
                x = st.copy()
            if fixed:
                for j, v in fixed.items():
                    x[j] = v; b[j] = (v, v)
            r = minimize(lambda z: float(self.f(jnp.asarray(z))), x, jac=lambda z: np.asarray(self.g(jnp.asarray(z))),
                         method='L-BFGS-B', bounds=b, options=dict(maxiter=5000, ftol=1e-14, gtol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
        return best

    def mu(self, x, g):
        return np.exp(x[self.mu_slot[g][:self.nstream[g]]])

    def alpha_c(self, x, g):
        return float(np.exp(-x[self.gp[g]]))

    def npar(self):
        return self.k - sum(MMAX - self.nstream[g] for g in self.order)


def cluster_groups(lab):
    G = {}
    for o in origins.index:
        sids, X = GROUPS[o]
        if o in multi:
            for c in sorted(set(lab.values())):
                idx = [j for j, s in enumerate(sids) if lab[int(s.split('_')[0])] == c]
                if idx:
                    G[f'{o}|{c}'] = ([sids[j] for j in idx], X[:, idx])
        else:
            G[o] = (sids, X)
    common = [g for g in G if '|' in g and len(G[g][0]) >= 2]
    covar = [g for g in G if g.split('|')[0] == SCOPE]
    return G, common, covar


# system: an input is disrupted when the interrupted streams carry more than half of its import value
shares = json.load(open(f'{W}/app_v07_main.json'))['shares']
INPUTS = sorted({int(s.split('_')[0]) for s in shares})


def p_two_mc(streams, ac_map, n=400_000, seed=7):
    """streams: list of (sid, group, marginal hazard m). ac_map: group -> alpha_c (missing or inf: independent)."""
    r = np.random.default_rng(seed)
    gl = sorted({g for _, g, _ in streams if np.isfinite(ac_map.get(g, np.inf)) and ac_map.get(g, np.inf) < 5e3})
    etas = {g: r.gamma(ac_map[g], 1 / ac_map[g], size=n) for g in gl}
    u = r.random((n, len(streams)))
    inter = np.zeros((n, len(streams)), bool)
    for k, (sid, g, m) in enumerate(streams):
        if g in etas:
            a = ac_map[g]; lam = a * np.expm1(m / a)
            inter[:, k] = u[:, k] < -np.expm1(-lam * etas[g])
        else:
            inter[:, k] = u[:, k] < -np.expm1(-m)
    sid_idx = {s: k for k, (s, _, _) in enumerate(streams)}
    dis = np.zeros((n, len(INPUTS)), bool)
    for j, c in enumerate(INPUTS):
        cols = [sid_idx[s] for s in shares if s.startswith(f'{c}_')]
        wv = np.array([shares[s] for s in shares if s.startswith(f'{c}_')])
        dis[:, j] = (inter[:, cols] * wv).sum(1) > 0.5
    nd = dis.sum(1)
    return float((nd >= 2).mean())


def streams_of(model, x, ac_hat):
    out = []
    for g in model.order:
        mu = model.mu(x, g)
        a = ac_hat.get(g, np.inf)
        for sid, m in zip(model.groups[g][0], mu):
            mh = a * np.log1p(m / a) if (np.isfinite(a) and a < 5e3) else m      # marginal hazard, ordinary month
            out.append((sid, g, float(mh)))
    return out


def cluster_analysis(kind):
    lab, k, sil = clusters_from(kind)
    G, common, covar = cluster_groups(lab)
    MC = Model3('S1', G, common, covar); rc = MC.fit(starts=S1_STARTS)
    MI = Model3('IND', G, common, covar); ri = MI.fit()
    nC = len(common)
    lev = 0.90 ** (1 / nC)                                   # per-group level for joint coverage about 0.90
    cut = float(stats.chi2.ppf(lev, 1)); cut90 = float(stats.chi2.ppf(0.90, 1))
    groups_out = {}
    ac_hat, ac_lo = {}, {}
    for g in common:
        j = MC.gp[g]
        lrb = float(2 * (MC.fit(x0=rc.x, fixed={j: cf.LOG_TH_MIN}).fun - rc.fun))
        L, U, _ = profile_interval(MC, j, rc.x, rc.fun, cut=cut)
        L9, U9, _ = profile_interval(MC, j, rc.x, rc.fun, cut=cut90)
        sids, X = G[g]
        groups_out[g] = dict(streams=sids, n_onsets=int((X == 1).sum()), months_ge2=int(((X == 1).sum(1) >= 2).sum()),
                             ac_hat=MC.alpha_c(rc.x, g), lr_boundary=lrb, ac_lo90=float(np.exp(-U9)),
                             ac_lo_joint=float(np.exp(-U)))
        ac_hat[g] = MC.alpha_c(rc.x, g); ac_lo[g] = float(np.exp(-U))
    st = streams_of(MC, rc.x, ac_hat)
    sys_out = dict(independence=p_two_mc(st, {}), fitted=p_two_mc(st, ac_hat), most_joint90=p_two_mc(st, ac_lo))
    res = dict(kind=kind, clusters={str(c): l for c, l in lab.items()}, n_clusters=k, silhouette=sil,
               cluster_members={str(c): [SHORT[x] for x in CODES if lab[x] == c] for c in sorted(set(lab.values()))},
               n_common_groups=nC, per_group_level=lev, nll_S1=float(rc.fun), nll_IND=float(ri.fun),
               npar_S1=MC.npar(), npar_IND=MI.npar(), aic_S1=2 * float(rc.fun) + 2 * MC.npar(),
               aic_IND=2 * float(ri.fun) + 2 * MI.npar(), lr_all=float(2 * (ri.fun - rc.fun)),
               beta=float(rc.x[MC.i_beta]), groups=groups_out, system=sys_out)
    return res


def boundary_p(lr):
    """p-value of the boundary likelihood ratio (50:50 mixture of chi2_0 and chi2_1)"""
    return float(0.5 * stats.chi2.sf(max(lr, 0.0), 1))


CL = {}
for kind in ('assoc', 'cosine'):
    CL[kind] = cluster_analysis(kind)
    R = CL[kind]
    print(f"[clusters, {kind}] k={R['n_clusters']} silhouette {R['silhouette']:.3f}: {R['cluster_members']}")
    print(f"   AIC: cluster frailty {R['aic_S1']:.2f}, independence {R['aic_IND']:.2f} (origin frailty {OUT['base']['aic_S1']:.2f}); LR all {R['lr_all']:.2f}")
    for g, d in R['groups'].items():
        print(f"   {g:<14} streams {len(d['streams'])} onsets {d['n_onsets']} months>=2 {d['months_ge2']} ac_hat {d['ac_hat']:.3g} LR {d['lr_boundary']:.2f} lo90 {d['ac_lo90']:.3g} lo_joint {d['ac_lo_joint']:.3g}")
    print(f"   P(two or more), ordinary month: independence {100 * R['system']['independence']:.2f}% fitted {100 * R['system']['fitted']:.2f}% most dependent (joint 0.90) {100 * R['system']['most_joint90']:.2f}%  ({time.time() - t0:.0f}s)")
for kind in CL:
    R = CL[kind]
    for g, d in R['groups'].items():
        d['p_boundary'] = boundary_p(d['lr_boundary'])
    pmin = min(d['p_boundary'] for d in R['groups'].values())
    R['min_p_boundary'] = pmin
    R['min_p_sidak'] = float(1 - (1 - pmin) ** R['n_common_groups'])
    print(f"[clusters, {kind}] smallest boundary p {pmin:.4f}; Sidak-adjusted over {R['n_common_groups']} groups {R['min_p_sidak']:.3f}")
OUT['clusters'] = CL


# 3b. the same cluster frailty with supply-side onsets only (demand-side onsets of S5 set to 0)
def supply_groups(thr_col):
    CLs = pd.read_csv(f'{W}/onset_classification.csv', parse_dates=['period'])
    dem = set(zip(CLs[CLs[thr_col]].sid, CLs[CLs[thr_col]].period))
    E2 = am.E.copy()
    mask = [(s, t) in dem for s, t in zip(E2.sid, E2.period)]
    E2.loc[mask, 'event'] = 0
    return {o: am.group_matrix(o, E2) for o in origins.index}


SUP = {}
lab_a = {int(c): l for c, l in CL['assoc']['clusters'].items()}
for thr in ('demand75', 'demand50'):
    GS = supply_groups(thr)
    G = {}
    for o in origins.index:
        sids, X = GS[o]
        if o in multi:
            for c in sorted(set(lab_a.values())):
                idx = [j for j, s in enumerate(sids) if lab_a[int(s.split('_')[0])] == c]
                if idx:
                    G[f'{o}|{c}'] = ([sids[j] for j in idx], X[:, idx])
        else:
            G[o] = (sids, X)
    common = [g for g in G if '|' in g and len(G[g][0]) >= 2]
    covar = [g for g in G if g.split('|')[0] == SCOPE]
    MC_ = Model3('S1', G, common, covar); rc_ = MC_.fit(starts=S1_STARTS)
    MI_ = Model3('IND', G, common, covar); ri_ = MI_.fit()
    d = dict(n_onsets=int(sum((G[g][1] == 1).sum() for g in G)), aic_S1=2 * float(rc_.fun) + 2 * MC_.npar(),
             aic_IND=2 * float(ri_.fun) + 2 * MI_.npar(), groups={})
    for g in common:
        j = MC_.gp[g]
        lrb = float(2 * (MC_.fit(x0=rc_.x, fixed={j: cf.LOG_TH_MIN}).fun - rc_.fun))
        d['groups'][g] = dict(ac_hat=MC_.alpha_c(rc_.x, g), lr_boundary=lrb, p_boundary=boundary_p(lrb),
                              months_ge2=int(((G[g][1] == 1).sum(1) >= 2).sum()))
    SUP[thr] = d
    print(f"[supply-side only, {thr}] onsets {d['n_onsets']}; AIC cluster {d['aic_S1']:.2f} vs independence {d['aic_IND']:.2f}; "
          + '; '.join(f"{g} LR {v['lr_boundary']:.2f}" for g, v in d['groups'].items() if v['lr_boundary'] > 0.5))
OUT['clusters_supply_side'] = SUP


# 3c. is the most dependent corner the largest value? move one group at a time to independence
def corner_check(kind):
    lab = {int(c): l for c, l in CL[kind]['clusters'].items()}
    G, common, covar = cluster_groups(lab)
    MC_ = Model3('S1', G, common, covar); rc_ = MC_.fit(starts=S1_STARTS)
    ac_hat = {g: MC_.alpha_c(rc_.x, g) for g in common}
    ac_lo = {g: CL[kind]['groups'][g]['ac_lo_joint'] for g in common}
    st = streams_of(MC_, rc_.x, ac_hat)
    base = p_two_mc(st, ac_lo)
    moves = {}
    for g in common:
        a2 = dict(ac_lo); a2[g] = np.inf
        moves[g] = p_two_mc(st, a2) - base
    return dict(corner=base, change_when_group_independent=moves)


OUT['corner_check'] = {kind: corner_check(kind) for kind in CL}
for kind, v in OUT['corner_check'].items():
    print(f"[corner check, {kind}] corner {100 * v['corner']:.3f}%; largest change when one group is set to independence "
          f"{100 * max(v['change_when_group_independent'].values()):+.3f} pp")


# 3d. range over the box with joint coverage about 0.90: coordinate search on a grid per group (common random numbers)
def box_range(kind, npts=7, sweeps=3):
    lab = {int(c): l for c, l in CL[kind]['clusters'].items()}
    G, common, covar = cluster_groups(lab)
    MC_ = Model3('S1', G, common, covar); rc_ = MC_.fit(starts=S1_STARTS)
    ac_hat = {g: MC_.alpha_c(rc_.x, g) for g in common}
    st = streams_of(MC_, rc_.x, ac_hat)
    grids = {g: list(np.exp(np.linspace(np.log(CL[kind]['groups'][g]['ac_lo_joint']), np.log(1e4), npts))) + [np.inf]
             for g in common}
    out = {}
    for sense in ('max', 'min'):
        cur = {g: (grids[g][0] if sense == 'max' else np.inf) for g in common}
        val = p_two_mc(st, cur)
        for _ in range(sweeps):
            changed = False
            for g in common:
                best_a, best_v = cur[g], val
                for a in grids[g]:
                    trial = dict(cur); trial[g] = a
                    v = p_two_mc(st, trial)
                    if (sense == 'max' and v > best_v + 1e-12) or (sense == 'min' and v < best_v - 1e-12):
                        best_a, best_v = a, v
                if best_a != cur[g]:
                    cur[g] = best_a; val = best_v; changed = True
            if not changed:
                break
        out[sense] = dict(p_two=val, at={g: (float(a) if np.isfinite(a) else None) for g, a in cur.items()})
    return out


OUT['box_range'] = {}
for kind in CL:
    OUT['box_range'][kind] = box_range(kind)
    r = OUT['box_range'][kind]
    print(f"[box range, {kind}] P(two or more) {100 * r['min']['p_two']:.3f}% to {100 * r['max']['p_two']:.3f}%; max at {r['max']['at']}  ({time.time() - t0:.0f}s)")

# reference: the origin frailty model of the paper, same Monte Carlo
ref = json.load(open(f'{W}/app_v07_main.json'))
refs = ref['system']['ordinary']
G0 = {o: GROUPS[o] for o in origins.index}
MO = Model3('S1', G0, list(multi), [SCOPE]); ro = MO.fit(starts=S1_STARTS)
ac_o = {o: MO.alpha_c(ro.x, o) for o in multi}
st_o = streams_of(MO, ro.x, ac_o)
lo_o = {o: ref['alpha_c'][o]['ac_lo96.5'] for o in multi}
OUT['origin_model_reference'] = dict(archived_independence=refs['independence']['mc']['p_two'],
                                     archived_most965=refs['most96.5']['mc']['p_two'],
                                     nll_check=float(ro.fun), independence=p_two_mc(st_o, {}), fitted=p_two_mc(st_o, ac_o),
                                     most965=p_two_mc(st_o, lo_o))
print('origin model, this Monte Carlo:', {k: (round(100 * v, 3) if k != 'nll_check' else round(v, 4)) for k, v in OUT['origin_model_reference'].items()})

# ---------------------------------------------------------------- 4. capability by author country
cap = {}
for c in CODES:
    cnt = P['countries'][str(c)]
    tot = P['single']['all'][str(c)]
    cap[str(c)] = {k: v / tot for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:8]}
OUT['capability'] = cap

OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v09_publications.json', 'w'), indent=1, default=float)
print('done', round(OUT['elapsed_s']), 's')
