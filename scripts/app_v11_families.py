"""Paper S v2.3 (Supplementary S12, part 2): other frailty distributions for the origin groups.

The gamma frailty of the main model is replaced by an inverse Gaussian, a lognormal (both with mean 1 and variance
theta) and a positive stable frailty (Laplace transform exp(-s^a)), with the same S-0 form and Lunar New Year term on the
China streams (exact likelihood of app_lik.py). For each family: fit, Akaike criterion (every family has the same number
of parameters), likelihood ratio of each origin against independence, the 96.5% profile bound of the dependence
parameter on the side of dependence, the joint-onset ratio of a typical pair of streams (two streams at the median
fitted intensity of the China group: P(both begin interruptions) over the product of the marginal probabilities) at the
fitted values and at that bound, and the ordinary-month probability that two or more inputs are disrupted at
independence, at the fitted values and at the most dependent corner, margins held at each fit, by conditional
quasi-Monte Carlo with the frailties of the family (sysprob.py).
Output: work/app/app_v11_families.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np
import jax.numpy as jnp
from scipy import stats
import app_lik as al
from app_lik import Design, Model, NS, SIDS, SIDX, ORDER
from app_model2 import GROUPS, multi, H1, W
import ccffit2 as cf
import sysprob as sp

t0 = time.time()
MAIN = json.load(open(f'{W}/app_v07_main.json'))
CUT = float(stats.chi2.ppf(0.965, 1))
XOBS = {o: GROUPS[o][1] for o in ORDER}
MU0 = {s: MAIN['mu_S1'][o][s] for o in ORDER for s in GROUPS[o][0]}
INP = sp.Inputs(MAIN['shares'], SIDS, thr=0.5)
PTS = {1: sp.Points(len(multi)), 2: sp.Points(2 * len(multi))}
design = Design([('LNY_China', H1, ['China'])])
D = design.pack(XOBS)


def indep(fam, dep):
    return dep >= 1 - 1e-9 if fam == 'stable' else dep <= cf.LOG_TH_MIN + 1e-6


def lt(fam, s, dep):
    return float(np.exp(al.log_lt(fam, jnp.asarray(float(s)), dep))) if not indep(fam, dep) else float(np.exp(-s))


def system(fam, x, M, dep_map):
    """P(two or more inputs disrupted), ordinary month; margins from the fit x, dependence dep_map (origin -> dep)"""
    d = 2 if fam == 'stable' else 1
    st, lam, comps = [], [], []
    load = np.zeros((len(SIDS), len(multi)))
    for c, o in enumerate(multi):
        dep = dep_map.get(o)
        if dep is None or indep(fam, dep):
            comps.append((lambda U: np.zeros(U.shape[0]), d))
        elif fam == 'gamma':
            a = float(np.exp(-dep)); comps.append((lambda U, a=a: sp.gamma_draw(a, a, U[:, 0]), d))
        elif fam == 'invgauss':
            th = float(np.exp(dep)); comps.append((lambda U, th=th: sp.invgauss_draw(th, U[:, 0]), d))
        elif fam == 'lognormal':
            th = float(np.exp(dep)); comps.append((lambda U, th=th: sp.lognormal_draw(th, U[:, 0]), d))
        else:
            comps.append((lambda U, a=float(dep): sp.stable_draw(a, U[:, 0], U[:, 1]), d))
    any_dep = False
    for i, s in enumerate(SIDS):
        o = s.split('_', 1)[1]
        mu = float(np.exp(x[SIDX[s]]))
        dep_fit = float(x[M.i_dep[o]]) if o in M.i_dep else None
        m = -np.log(lt(fam, mu, dep_fit)) if dep_fit is not None else mu          # fitted marginal hazard
        dep = dep_map.get(o)
        if o in multi and dep is not None and not indep(fam, dep):
            par = {'gamma': float(np.exp(-dep)), 'invgauss': float(np.exp(dep)), 'lognormal': float(np.exp(dep)),
                   'stable': float(dep)}[fam]
            lam.append(float(sp.lam_for_margin(fam, np.array(m), par))); load[i, multi.index(o)] = 1.0; any_dep = True
        else:
            lam.append(float(m))
    return sp.p_k(INP, np.array(lam), comps if any_dep else [], load, k=2, pts=PTS[d])


def pair_ratio(fam, mu, dep):
    p1 = 1 - lt(fam, mu, dep)
    both = 1 - 2 * lt(fam, mu, dep) + lt(fam, 2 * mu, dep)
    return both / p1 ** 2


OUT = dict(families={})
for fam in ('gamma', 'invgauss', 'lognormal', 'stable'):
    M = Model(fam, design)
    lo, hi = al.DEP_BOUNDS[fam]
    if fam == 'stable':
        starts = [{o: v for o in multi} for v in (0.95, 0.7, 0.4)]
    else:
        starts = [{o: v for o in multi} for v in (np.log(0.5), np.log(0.05), np.log(2.0))]
    r = M.fit(D, starts=starts, mu0=MU0)
    x, nll = r.x, float(r.fun)
    d = dict(nll=nll, aic=2 * nll + 2 * M.npar(), npar=M.npar(), converged=bool(r.success), beta=float(x[NS]), origin={})
    corner = {}
    for o in multi:
        j = M.i_dep[o]
        rb = M.fit(D, x0=x, fixed={j: al.DEP_INDEP[fam]})
        L, U = M.profile(D, j, x, nll, CUT, lo, hi)
        bound = L if fam == 'stable' else U
        corner[o] = bound
        mu_med = float(np.median([np.exp(x[SIDX[s]]) for s in GROUPS[o][0]]))
        d['origin'][o] = dict(dep_hat=float(x[j]), lr_boundary=float(2 * (rb.fun - nll)), dep_bound965=float(bound),
                              at_independence=bool(indep(fam, float(x[j]))),
                              pair_ratio_fitted=pair_ratio(fam, mu_med, float(x[j])),
                              pair_ratio_bound=pair_ratio(fam, mu_med, float(bound)), mu_median=mu_med)
    fitted = {o: float(x[M.i_dep[o]]) for o in multi}
    d['system'] = dict(independence=system(fam, x, M, {}), fitted=system(fam, x, M, fitted), corner965=system(fam, x, M, corner))
    OUT['families'][fam] = d
    print(f"[{fam}] nll {nll:.3f} AIC {d['aic']:.1f} beta {d['beta']:.2f} | " + '; '.join(
        f"{o} dep {v['dep_hat']:.3g} LR {v['lr_boundary']:.2f} bound {v['dep_bound965']:.3g} ratio {v['pair_ratio_fitted']:.2f}/{v['pair_ratio_bound']:.2f}"
        for o, v in d['origin'].items()) + f" | P2 {100 * d['system']['independence']:.3f}/{100 * d['system']['fitted']:.3f}/{100 * d['system']['corner965']:.3f}%  ({time.time() - t0:.0f}s)", flush=True)
g = OUT['families']['gamma']
assert abs(g['nll'] - MAIN['fits']['nll']['S1']) < 2e-3
OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v11_families.json', 'w'), indent=1, default=float)
print('done', round(OUT['elapsed_s']), 's')
