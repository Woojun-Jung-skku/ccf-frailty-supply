"""Paper S v2.3 (Supplementary S12, part 1): calendar terms for the Japan and United States groups.

The main model has one calendar term, on the China streams in the Lunar New Year months. This script adds
 (a) the Lunar New Year term on the Japan streams, on the United States streams and on the streams of the other
     origins, each with its own coefficient (a Korea-side effect of the Lunar New Year would act on every origin);
 (b) a factory-closure term for Japan (January, May and August: New Year, the early-May closures and the mid-August
     closures) on the Japan streams;
 (c) a factory-closure term for the United States (July and December) on the United States streams;
 (d) all of them together.
For each variant: fit (gamma frailty per origin, S-0 form, exact likelihood of app_lik.py), likelihood ratio of each
added coefficient against zero, dispersion estimates, likelihood ratios against independence, 96.5% profile lower
bounds of alpha_c, and the ordinary-month probability that two or more inputs are disrupted (every calendar term at
zero) at independence, at the fitted values and at the most dependent corner of the 96.5% box, margins at the refit.
Output: work/app/app_v11_calendar.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np, pandas as pd
from scipy import stats
import app_lik as al
from app_lik import Design, Model, NS, SIDS, SIDX, ORDER, OTHER
from app_model2 import GROUPS, multi, periods, H1, W
import ccffit2 as cf
import sysprob as sp

t0 = time.time()
MAIN = json.load(open(f'{W}/app_v07_main.json'))
CUT965 = float(stats.chi2.ppf(0.965, 1)); CUT90 = float(stats.chi2.ppf(0.90, 1))
mon = pd.DatetimeIndex(periods).month.values
HJ = np.isin(mon, [1, 5, 8]).astype(int)
HU = np.isin(mon, [7, 12]).astype(int)
COV = {'LNY_China': (H1, ['China']), 'LNY_Japan': (H1, ['Japan']), 'LNY_USA': (H1, ['USA']), 'LNY_other': (H1, OTHER),
       'closure_Japan': (HJ, ['Japan']), 'closure_USA': (HU, ['USA'])}
VARIANTS = {'main': ['LNY_China'],
            'lny_all_origins': ['LNY_China', 'LNY_Japan', 'LNY_USA', 'LNY_other'],
            'closure_japan': ['LNY_China', 'closure_Japan'],
            'closure_usa': ['LNY_China', 'closure_USA'],
            'all': ['LNY_China', 'LNY_Japan', 'LNY_USA', 'LNY_other', 'closure_Japan', 'closure_USA']}
XOBS = {o: GROUPS[o][1] for o in ORDER}
MU0 = {s: MAIN['mu_S1'][o][s] for o in ORDER for s in GROUPS[o][0]}
DEP0 = {o: float(np.log(1 / min(MAIN['alpha_c'][o]['ac_hat'], 1e4))) for o in multi}
SHARES = MAIN['shares']
INP = sp.Inputs(SHARES, SIDS, thr=0.5)
PTS = sp.Points(len(multi))


def system(x, model):
    """P(two or more) in an ordinary month: independence, fitted, most dependent corner (needs lo)"""
    ac = {o: float(np.exp(-x[model.i_dep[o]])) for o in multi}
    st = []
    for o in ORDER:
        for s in GROUPS[o][0]:
            mu = float(np.exp(x[SIDX[s]]))
            a = ac.get(o)
            m = a * np.log1p(mu / a) if (a is not None and sp.live(a)) else mu
            st.append((s, o, float(m)))
    return st, ac


OUT = dict(months=dict(closure_Japan=[1, 5, 8], closure_USA=[7, 12]), variants={})
ref = None
for name, covs in VARIANTS.items():
    design = Design([(c, COV[c][0], COV[c][1]) for c in covs])
    D = design.pack(XOBS)
    M = Model('gamma', design)
    starts = [dict(DEP0), {o: np.log(0.5) for o in multi}, {o: np.log(0.05) for o in multi}]
    r = M.fit(D, starts=starts, mu0=MU0)
    x, nll = r.x, float(r.fun)
    d = dict(covariates=covs, nll=nll, npar=M.npar(), aic=2 * nll + 2 * M.npar(), converged=bool(r.success),
             beta={c: float(x[NS + j]) for j, c in enumerate(covs)}, beta_lr={}, origin={})
    for j, c in enumerate(covs):
        if c == 'LNY_China' and name != 'main':
            continue
        r0 = M.fit(D, x0=x, fixed={NS + j: 0.0})
        d['beta_lr'][c] = float(2 * (r0.fun - nll))
    if ref is not None:
        d['lr_against_main'] = float(2 * (ref['nll'] - nll)); d['df_against_main'] = len(covs) - 1
        d['p_against_main'] = float(stats.chi2.sf(max(d['lr_against_main'], 0.0), d['df_against_main']))
    lo = {}
    for o in multi:
        j = M.i_dep[o]
        rb = M.fit(D, x0=x, fixed={j: cf.LOG_TH_MIN})
        L, U = M.profile(D, j, x, nll, CUT965, cf.LOG_TH_MIN, cf.LOG_TH_MAX)
        L9, U9 = M.profile(D, j, x, nll, CUT90, cf.LOG_TH_MIN, cf.LOG_TH_MAX)
        lo[o] = float(np.exp(-U))
        d['origin'][o] = dict(ac_hat=float(np.exp(-x[j])), lr_boundary=float(2 * (rb.fun - nll)),
                              ac_lo965=lo[o], ac_lo90=float(np.exp(-U9)))
    st, ac = system(x, M)
    d['system'] = dict(independence=sp.grouped_p(INP, st, {}, list(multi), pts=PTS),
                       fitted=sp.grouped_p(INP, st, ac, list(multi), pts=PTS),
                       corner965=sp.grouped_p(INP, st, lo, list(multi), pts=PTS))
    OUT['variants'][name] = d
    if name == 'main':
        ref = d
        assert abs(nll - MAIN['fits']['nll']['S1']) < 2e-3, (nll, MAIN['fits']['nll']['S1'])
    print(f"[{name}] nll {nll:.3f} AIC {d['aic']:.1f}" + (f" LR vs main {d['lr_against_main']:.2f} (df {d['df_against_main']}, p {d['p_against_main']:.3f})" if ref is not d else '')
          + f"; beta {{{', '.join(f'{k}: {v:.2f}' for k, v in d['beta'].items())}}}; LR beta=0 {{{', '.join(f'{k}: {v:.2f}' for k, v in d['beta_lr'].items())}}}", flush=True)
    print('    ' + '; '.join(f"{o} ac {v['ac_hat']:.3g} LR {v['lr_boundary']:.2f} lo96.5 {v['ac_lo965']:.3f}" for o, v in d['origin'].items())
          + f" | P2 {100 * d['system']['independence']:.3f} / {100 * d['system']['fitted']:.3f} / {100 * d['system']['corner965']:.3f}%  ({time.time() - t0:.0f}s)", flush=True)
OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v11_calendar.json', 'w'), indent=1, default=float)
print('done', round(OUT['elapsed_s']), 's')
