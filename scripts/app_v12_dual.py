"""Paper S v2.5 (Section 5.4 and Supplementary S11): adding a second source, compared with moving a stream.

The re-sourcing priority of Corollary 2(iii) moves a stream out of its common-cause group, its margin fixed: the share of
the input is bought from another origin that is interrupted as often but independently of the group. Buying the share from
a second source that can replace the first is a different decision, because the share is then lost only when both sources
are interrupted. This script computes P2 = P(two or more inputs disrupted), ordinary month, after each of the following
changes to one stream i. Its conditional interruption probability given the frailties is q_i(eta) and its margin is
p_i = E q_i(eta).
    move     q_i -> p_i           another origin, independent of the group, same margin (Corollary 2(iii))
    outside  q_i -> q_i p_i       first source kept, second source outside the group with the same margin
    inside   q_i -> q_i^2         first source kept, second source in the same group (and cluster) with the same margin
    split    the share of stream i is halved between the first source and a source outside the group, same margin
    perfect  q_i -> 0             a source that is never interrupted (the largest possible effect)
 1. origin structure at independence, at the fitted values and at the most dependent corner of Theta: the reduction of P2
    for each of the 35 streams and each design; the part of the effect of `outside` that independence misses,
    against the priority times (1 - p_i). Also the reductions in the model without a common cause, at its own margins
 2. decision rules over the grid of Theta used in app_v11_sensitivity.py (343 points) for move, outside and split:
    leading stream at each grid point, smallest worst case, smallest maximum regret
 3. the leading streams at the fitted values and at the upper end of the other structures of Table 5: origin x cluster
    structures (margins refitted as in app_v09_publications.py) and model F (margins refitted as in app_v10_fusion.py).
    The script checks that the refits reproduce the archived upper ends
 4. co-onsets of streams from different origins, split by technology cluster (Section 3.4: technology causes are taken to
    act within an origin): observed pairs of onsets in the same month against their expectation under independence
Output: work/app/app_v12_dual.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, itertools, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
sys.argv = sys.argv[:1]
import numpy as np
from scipy.optimize import minimize
from scipy import stats
import jax, jax.numpy as jnp
import app_model2 as am
from app_model2 import GROUPS, multi, origins, T, H1, W, S1_STARTS, MMAX, AP_FIXED, pack, ll_S1b, ll_INDb
import ccffit2 as cf
import sysprob as sp
import app_v10_fusion as mf

t0 = time.time()
SCOPE = 'China'
MAIN = json.load(open(f'{W}/app_v07_main.json'))
PUB = json.load(open(f'{W}/app_v09_publications.json'))
FUS = json.load(open(f'{W}/app_v10_fusion.json'))['results']
SEN = json.load(open(f'{W}/app_v11_sensitivity.json'))
shares = MAIN['shares']
ORDER = list(origins.index)
DESIGNS = ('move', 'outside', 'inside', 'split', 'perfect')
live = sp.live
OUT = dict(method='conditional quasi-Monte Carlo (sysprob.py); ordinary month; margins held at the estimates of each structure')


# ---------------------------------------------------------------- P2 before and after a change to one stream
class Split:
    """structure of one input when the share of stream i is halved between the first source and a new one"""

    def __init__(self, inp, i):
        self.j = next(j for j, c in enumerate(inp.cols) if i in c)
        self.cols = inp.cols[self.j]
        w = np.array([shares[inp.sids[k]] for k in self.cols])
        a = int(np.where(self.cols == i)[0][0])
        w2 = np.append(w, w[a] / 2); w2[a] = w[a] / 2
        bits = np.array(list(itertools.product([0, 1], repeat=len(w2))), bool)
        self.dis = bits[(bits * w2).sum(1) > inp.thr + 1e-12]

    def p(self, q, pi):
        if len(self.dis) == 0:
            return np.zeros(q.shape[0])
        qc = np.column_stack([q[:, self.cols], np.full(q.shape[0], pi)])[:, None, :]
        return np.where(self.dis[None], qc, 1.0 - qc).prod(2).sum(1)


class Setup:
    """one structure and one set of margins. st: list of (sid, m) with m = -log P(no onset); load: function of the
    dispersions that returns (components, loadings, live flags)"""

    def __init__(self, st):
        self.sids = [s for s, _ in st]; self.m = np.array([m for _, m in st])
        self.p = -np.expm1(-self.m)
        self.inp = sp.Inputs(shares, self.sids, thr=0.5)
        self.col = np.array([next(j for j, c in enumerate(self.inp.cols) if i in c) for i in range(len(st))])
        self.split = [Split(self.inp, i) for i in range(len(st))]

    def lam_load(self, groups_of, ac, comps_of, C):
        """groups_of: stream -> group; ac: group -> alpha_c; comps_of: stream -> component indices"""
        lam = self.m.copy(); load = np.zeros((len(self.m), C))
        for i, s in enumerate(self.sids):
            a = ac.get(groups_of[s])
            if live(a) and s in comps_of:
                lam[i] = sp.lam_for_margin('gamma', self.m[i], a)
                load[i, comps_of[s]] = 1.0
        return lam, load

    def effects(self, lam, load, comps, pts, designs=DESIGNS, cand=None):
        """P2 before, and after each design on each candidate stream"""
        cand = list(range(len(self.m))) if cand is None else cand
        b, A = [], {d: [] for d in designs}
        indep = load.sum(1) == 0
        for U in pts.U:
            Z = np.column_stack([f(U[:, c:c + 1]) for c, (f, _) in enumerate(comps)])
            q = -np.expm1(-(Z @ load.T + indep[None, :]) * lam[None, :])
            pd = self.inp.p_input(q)
            b.append(sp.tail(pd, 2).mean())
            for d in designs:
                v = []
                for i in cand:
                    j = self.col[i]
                    if d == 'split':
                        pj = self.split[i].p(q, self.p[i])
                    else:
                        q2 = q[:, self.inp.cols[j]].copy(); a = int(np.where(self.inp.cols[j] == i)[0][0])
                        q2[:, a] = {'move': np.full(q.shape[0], self.p[i]), 'outside': q[:, i] * self.p[i],
                                    'inside': q[:, i] ** 2, 'perfect': np.zeros(q.shape[0])}[d]
                        dis = self.inp.dis[j]
                        pj = (np.where(dis[None], q2[:, None, :], 1.0 - q2[:, None, :]).prod(2).sum(1) if len(dis)
                              else np.zeros(q.shape[0]))
                    pd2 = pd.copy(); pd2[:, j] = pj
                    v.append(sp.tail(pd2, 2).mean())
                A[d].append(v)
        return float(np.mean(b)), {d: np.mean(A[d], axis=0) for d in designs}


def gamma_comps(shapes_rates):
    return [sp.gamma_comp(s, r) if s is not None else (sp._unused, 1) for s, r in shapes_rates]


def table(setup, base, after, designs=DESIGNS):
    """reductions of P2 in percentage points, by stream"""
    return {d: {s: float(100 * (base - after[d][i])) for i, s in enumerate(setup.sids)} for d in designs}


def lead(red, n=4):
    return [(s, round(v, 4)) for s, v in sorted(red.items(), key=lambda kv: -kv[1])[:n]]


# ---------------------------------------------------------------- 1. origin structure
ac_hat = {o: MAIN['alpha_c'][o]['ac_hat'] for o in multi}
lo965 = {o: MAIN['alpha_c'][o]['ac_lo96.5'] for o in multi}


def marg(o, mu):
    a = ac_hat.get(o, np.inf)
    return a * np.log1p(mu / a) if live(a) else mu


ST = [(s, float(marg(o, MAIN['mu_S1'][o][s]))) for o in ORDER for s in GROUPS[o][0]]
ORIG = {s: s.split('_', 1)[1] for s, _ in ST}
S0 = Setup(ST)
PTS = sp.Points(len(multi)); PTS_FAST = sp.Points(len(multi), n=2 ** 12, r=4)
COMP_O = {s: [multi.index(o)] for s, o in ORIG.items() if o in multi}


def origin_effects(ac, pts=PTS, designs=DESIGNS):
    lam, load = S0.lam_load(ORIG, ac, COMP_O, len(multi))
    comps = gamma_comps([(ac[o], ac[o]) if live(ac.get(o)) else (None, None) for o in multi])
    return S0.effects(lam, load, comps, pts, designs)


OUT['origin'] = {}
RED = {}
for name, ac in (('independence', {}), ('fitted', ac_hat), ('corner', lo965)):
    base, after = origin_effects(ac)
    RED[name] = table(S0, base, after)
    OUT['origin'][name] = dict(before=base, reduction_pp=RED[name], after={d: {s: float(after[d][i]) for i, s in enumerate(S0.sids)} for d in DESIGNS})
    print(f'origin structure, {name}: P2 {100 * base:.4f}%')
    for d in DESIGNS:
        print(f'   {d:<8} {lead(RED[name][d])}')
# the part of the effect of a second source outside the group that independence misses, against priority x (1 - p)
cmp_ = {}
for name in ('fitted', 'corner'):
    rows = {s: (RED[name]['outside'][s] - RED['independence']['outside'][s], RED[name]['move'][s] * (1 - S0.p[i]))
            for i, s in enumerate(S0.sids) if ORIG[s] in multi}
    x = np.array(list(rows.values()))
    top = sorted(rows, key=lambda s: -rows[s][0])[:4]
    cmp_[name] = dict(rows={s: [float(a), float(b)] for s, (a, b) in rows.items()}, corr=float(np.corrcoef(x.T)[0, 1]),
                      max_abs_diff=float(np.abs(x[:, 0] - x[:, 1]).max()))
    print(f"missed by independence, {name}: corr with priority x (1 - p) {cmp_[name]['corr']:.4f}, largest difference "
          f"{cmp_[name]['max_abs_diff']:.4f} pp; {[(s, round(rows[s][0], 3), round(rows[s][1], 3)) for s in top]}")
OUT['origin']['missed_by_independence'] = cmp_
# the model without a common cause has margins of its own (first row of Table 5)
ST_I = [(s, float(MAIN['mu_IND'][o][s])) for o in ORDER for s in GROUPS[o][0]]
S_I = Setup(ST_I)
b_, a_ = S_I.effects(*S_I.lam_load(ORIG, {}, COMP_O, len(multi)), gamma_comps([(None, None)] * len(multi)), PTS_FAST)
OUT['independence_model'] = dict(before=b_, reduction_pp=table(S_I, b_, a_))
print(f'independence model, own margins: P2 {100 * b_:.4f}%; ' + '; '.join(
    f"{d} {lead(OUT['independence_model']['reduction_pp'][d], 3)}" for d in ('outside', 'inside')))
print(f'1 done ({time.time() - t0:.0f}s)', flush=True)

# ---------------------------------------------------------------- 2. decision rules over the grid of Theta
gridvals = {o: list(np.exp(np.linspace(np.log(lo965[o]), np.log(1e4), 7))) for o in multi}
pts_list = list(itertools.product(*[gridvals[o] for o in multi]))
base, A = [], {d: [] for d in ('move', 'outside', 'split')}
for c in pts_list:
    acm = {o: (a if a < 5e3 else np.inf) for o, a in zip(multi, c)}
    b, a_ = origin_effects(acm, PTS_FAST, tuple(A))
    base.append(b)
    for d in A:
        A[d].append(a_[d])
base = np.array(base); A = {d: np.array(v).T for d, v in A.items()}       # streams x grid points
rules = {}
for d, M in A.items():
    inside_ = [i for i, s in enumerate(S0.sids) if d != 'move' or ORIG[s] in multi]
    M_ = M[inside_]; sid_ = [S0.sids[i] for i in inside_]
    regret = M_ - M_.min(0)[None, :]
    lead_ = {}
    for jj in range(M_.shape[1]):
        s = sid_[int(np.argmin(M_[:, jj]))]; lead_[s] = lead_.get(s, 0) + 1
    worst = {s: float(100 * M_[i].max()) for i, s in enumerate(sid_)}
    reg = {s: float(100 * regret[i].max()) for i, s in enumerate(sid_)}
    rules[d] = dict(leading_stream_counts=lead_, minimax=sorted(worst.items(), key=lambda kv: kv[1])[:4],
                    minimax_regret=sorted(reg.items(), key=lambda kv: kv[1])[:4], worst_after=worst, max_regret=reg)
    print(f"rules over Theta, {d}: leads {lead_}; worst case {[(s, round(v, 3)) for s, v in rules[d]['minimax']]}; "
          f"regret {[(s, round(v, 3)) for s, v in rules[d]['minimax_regret']]}")
OUT['decision'] = dict(grid_points=len(pts_list), upper_end_before=float(100 * base.max()), rules=rules)
chk = SEN['decision']['worst_after_by_stream']
assert max(abs(rules['move']['worst_after'][s] / 100 - chk[s]) for s in chk) < 1e-9, 'move differs from app_v11_sensitivity.json'
print(f'   move reproduces app_v11_sensitivity.json; upper end before {100 * base.max():.4f}%')
print(f'2 done ({time.time() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------- 3a. origin x cluster structures
def cluster_fit(kind):
    """margins and calendar coefficient of the origin x cluster structure (the model of app_v09_publications.Model3)"""
    lab = {int(c): int(l) for c, l in PUB['clusters'][kind]['clusters'].items()}
    G = {}
    for o in ORDER:
        sids, X = GROUPS[o]
        if o in multi:
            for c in sorted(set(lab.values())):
                idx = [j for j, s in enumerate(sids) if lab[int(s.split('_')[0])] == c]
                if idx:
                    G[f'{o}|{c}'] = ([sids[j] for j in idx], X[:, idx])
        else:
            G[o] = (sids, X)
    common = [g for g in G if '|' in g and len(G[g][0]) >= 2]
    order = list(G); slot = {}; k = 0
    for g in order:
        slot[g] = np.arange(k, k + MMAX); k += MMAX
    i_beta = k; k += 1
    gp = {g: k + j for j, g in enumerate(common)}; k += len(common)
    H = np.asarray(H1, int)
    data = {g: ((pack(G[g][1][H == 0]), pack(G[g][1][H == 1])) if g.split('|')[0] == SCOPE else (pack(G[g][1]),)) for g in order}
    log_ap = float(np.log(AP_FIXED))

    def negll(th):
        tot = 0.0
        for g in order:
            lmu = th[slot[g]]
            sets = [(data[g][0], lmu)] + ([(data[g][1], lmu + th[i_beta])] if len(data[g]) == 2 else [])
            for (U, C), lm in sets:
                tot += ll_S1b(U, C, lm, log_ap, th[gp[g]]) if g in gp else ll_INDb(U, C, lm, log_ap)
        return -tot
    f = jax.jit(negll); gr = jax.jit(jax.grad(negll))
    best = None
    for st in S1_STARTS:
        x = np.zeros(k); b = []
        for g in order:
            X = G[g][1]
            for j in range(MMAX):
                if j < X.shape[1]:
                    col = X[:, j]; act = col >= 0
                    pr = max(col[act].mean(), 0.3 / max(act.sum(), 1))
                    x[slot[g][j]] = np.log(-np.log1p(-min(pr, 0.95))); b.append((-12, 3))
                else:
                    x[slot[g][j]] = -30.0; b.append((-30.0, -30.0))
        b.append((-6.0, 6.0))
        for g in common:
            x[gp[g]] = np.log(st['th_c']); b.append((cf.LOG_TH_MIN, cf.LOG_TH_MAX))
        r = minimize(lambda z: float(f(jnp.asarray(z))), x, jac=lambda z: np.asarray(gr(jnp.asarray(z))), method='L-BFGS-B',
                     bounds=b, options=dict(maxiter=5000, ftol=1e-14, gtol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    ac = {g: float(np.exp(-best.x[gp[g]])) for g in common}
    st, grp = [], {}
    for g in order:
        mu = np.exp(best.x[slot[g][:len(G[g][0])]]); a = ac.get(g, np.inf)
        for s, m in zip(G[g][0], mu):
            st.append((s, float(a * np.log1p(m / a)) if live(a) else float(m))); grp[s] = g
    return st, grp, common, ac, float(best.fun)


OUT['clusters'] = {}
for kind in ('assoc', 'cosine'):
    st, grp, common, ac, nll = cluster_fit(kind)
    S = Setup(st)
    pts = sp.Points(len([g for g in dict.fromkeys(grp.values()) if '|' in g]))      # the groups of app_v09, singletons included
    allg = [g for g in dict.fromkeys(grp.values()) if '|' in g]
    comp_of = {s: [allg.index(g)] for s, g in grp.items() if g in common}
    upper = {g: (a if a is not None else np.inf) for g, a in PUB['box_range'][kind]['max']['at'].items()}
    d_ = dict(nll=nll, nll_archived=PUB['clusters'][kind]['nll_S1'])
    for name, acm in (('fitted', ac), ('upper', upper)):
        lam, load = S.lam_load(grp, acm, comp_of, len(allg))
        comps = gamma_comps([(acm[g], acm[g]) if g in acm and live(acm[g]) else (None, None) for g in allg])
        b, a_ = S.effects(lam, load, comps, pts)
        red = table(S, b, a_)
        d_[name] = dict(before=b, reduction_pp=red)
        print(f'clusters {kind}, {name}: P2 {100 * b:.4f}%; ' + '; '.join(f'{d} {lead(red[d], 3)}' for d in ('move', 'outside', 'inside')))
    ref = PUB['box_range'][kind]['max']['p_two']
    assert abs(d_['upper']['before'] - ref) < 2e-6, (d_['upper']['before'], ref)
    OUT['clusters'][kind] = d_
print(f'3a done ({time.time() - t0:.0f}s)', flush=True)

# ---------------------------------------------------------------- 3b. model F
OUT['model_F'] = {}
for kind in ('assoc', 'cosine'):
    lab = mf.labels(kind); D = mf.pack_all(mf.XOBS, lab)
    i_omega, _ = mf.layout(False); j = i_omega[multi[0]]
    rng_ = FUS[kind]['range_over_omega']
    row = max(rng_['rows'], key=lambda r_: r_['max']['p_two'])
    rF = mf.fit(D, starts=[dict(omega0=v) for v in (0.1, 0.5, 0.9)])
    x0 = rF.x.copy(); x0[j] = row['omega']
    r = mf.fit(D, fixed={j: float(row['omega'])}, starts=[x0])
    d_ = dict(omega_upper=row['omega'], omega_fitted=float(rF.x[j]))
    cluster_of = {s: lab[int(s.split('_')[0])] for s in mf.SIDS}
    lay = sp.fused_layout({o: GROUPS[o][0] for o in multi}, cluster_of)
    pts = sp.Points(len(lay))
    for name, xx, om, acm in (('fitted', rF.x, float(rF.x[j]), {o: mf.ac_of(rF.x, o) for o in multi}),
                              ('upper', r.x, float(row['omega']), {o: (a if a is not None else np.inf) for o, a in row['max']['ac'].items()})):
        mh = mf.marginal_hazards(xx)
        S = Setup([(s, float(mh[o][k])) for o in ORDER for k, s in enumerate(GROUPS[o][0])])
        comp_of = {s: [lay.index((ORIG[s], None)), lay.index((ORIG[s], cluster_of[s]))] for s in S.sids if ORIG[s] in multi}
        lam, load = S.lam_load(ORIG, acm, comp_of, len(lay))
        comps = gamma_comps([((om if c is None else 1 - om) * acm[o], acm[o]) if live(acm.get(o)) else (None, None) for o, c in lay])
        b, a_ = S.effects(lam, load, comps, pts)
        red = table(S, b, a_)
        d_[name] = dict(before=b, reduction_pp=red, ac={o: float(acm[o]) for o in multi})
        print(f'model F {kind}, {name} (omega {om:.2f}): P2 {100 * b:.4f}%; ' + '; '.join(f'{d} {lead(red[d], 3)}' for d in ('move', 'outside', 'inside')))
    assert abs(d_['upper']['before'] - rng_['max']) < 2e-6, (d_['upper']['before'], rng_['max'])
    OUT['model_F'][kind] = d_
print(f'3b done ({time.time() - t0:.0f}s)', flush=True)

# ---------------------------------------------------------------- 4. co-onsets across origins by technology cluster
OUT['cross_origin'] = {}
X = {s: GROUPS[o][1][:, k] for o in ORDER for k, s in enumerate(GROUPS[o][0])}
beta = MAIN['fits']['beta']['hat']
rate = {}
for s, m in ST:
    x = X[s]; act = x >= 0
    if ORIG[s] == SCOPE:                                    # calendar months at their fitted multiplier, total matched
        w_ = np.where(H1 == 1, np.exp(beta), 1.0)
        c0 = (x == 1).sum() / (w_ * act).sum(); rate[s] = np.minimum(c0 * w_, 1.0)
    else:
        rate[s] = np.full(T, (x == 1).sum() / act.sum())
for kind in ('assoc', 'cosine'):
    lab = {int(c): int(l) for c, l in PUB['clusters'][kind]['clusters'].items()}
    cl = {s: lab[int(s.split('_')[0])] for s in X}
    res = {}
    for name, cond in (('all', lambda a, b: True), ('same_input', lambda a, b: a.split('_')[0] == b.split('_')[0]),
                       ('same_cluster', lambda a, b: cl[a] == cl[b]),
                       ('same_cluster_other_input', lambda a, b: cl[a] == cl[b] and a.split('_')[0] != b.split('_')[0]),
                       ('other_cluster', lambda a, b: cl[a] != cl[b])):
        n = 0; ob = 0; ex = 0.0; va = 0.0
        for a, b in itertools.combinations(X, 2):
            if ORIG[a] == ORIG[b] or not cond(a, b):
                continue
            both = (X[a] >= 0) & (X[b] >= 0); pr = rate[a] * rate[b] * both
            n += 1; ob += int(((X[a] == 1) & (X[b] == 1)).sum()); ex += pr.sum(); va += (pr * (1 - pr)).sum()
        res[name] = dict(pairs=n, observed=ob, expected=float(ex), z=float((ob - ex) / np.sqrt(va)))
    OUT['cross_origin'][kind] = res
    print(f"cross-origin co-onsets, {kind}: " + '; '.join(f"{k} {v['observed']} vs {v['expected']:.1f} (z {v['z']:+.2f}, {v['pairs']} pairs)" for k, v in res.items()))

OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v12_dual.json', 'w'), indent=1, default=float)
print('done', round(OUT['elapsed_s']), 's')
