"""Paper S v2.3 (Supplementary S13): coverage of the range procedure of Section 3.5 in simulated panels.

Truth: the main model (gamma frailty per origin group, S-0 form, Lunar New Year term on the China streams) with the
activity pattern of the data, the fitted calendar coefficient and the fitted marginal onset probabilities, and dispersions
  A  the fitted values (China 1.98, Japan independent, United States 5.21);
  B  a strong common cause, alpha_c = 1 in each of the three groups;
  C  independence.
The margins are the same in the three scenarios (the intensities are set so that the marginal onset probabilities equal
the fitted ones), so the probability of multi-input disruption under independence is the same, 1.20%.
Each replicate is refitted (exact likelihood of app_lik.py), the three per-origin profile intervals of alpha_c are found
at 96.5% (joint level about 0.90, the level of Theta_s in Section 5.4), and the range of P2 = P(two or more inputs
disrupted, ordinary month) over the box is taken as the smallest and largest value over a 3 x 3 x 3 grid of the box
(its corners and the geometric midpoints), margins held at the replicate's estimates. Recorded:
  alpha  - all three true dispersions inside their intervals (joint coverage of Theta_s);
  dep    - P2 at the true dispersions with the replicate's margins inside the range (the layer the range is meant for);
  full   - P2 at the true dispersions and the true margins inside the range (both layers).
Usage: python3 scripts/app_v11_coverage.py [replicates per scenario, default 200] [workers, default 4]
Output: work/app/app_v11_coverage.jsonl (one line per replicate), work/app/app_v11_coverage.json (summary)
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, time, itertools
import multiprocessing as mp
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np

NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
NWORK = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SCEN = {'A': None, 'B': 1.0, 'C': float('inf')}       # None: the fitted values
W = f'{SP_ROOT}/work/app'


def setup():
    global al, sp, cf, stats, M_, INP, PTS, MAIN, ORDER, multi, GROUPS, H1, T, SIDS, SIDX, NS, design, ac_hat, mh, beta
    from scipy import stats as _st
    import app_lik as _al
    import sysprob as _sp
    import ccffit2 as _cf
    from app_model2 import GROUPS as _G, multi as _m, H1 as _H, T as _T
    al, sp, cf, stats = _al, _sp, _cf, _st
    GROUPS, multi, H1, T = _G, list(_m), _H, _T
    ORDER, SIDS, SIDX, NS = _al.ORDER, _al.SIDS, _al.SIDX, _al.NS
    MAIN = json.load(open(f'{W}/app_v07_main.json'))
    beta = MAIN['fits']['beta']['hat']
    ac_hat = {o: MAIN['alpha_c'][o]['ac_hat'] for o in multi}
    mh = {}
    for o in ORDER:
        for s in GROUPS[o][0]:
            mu = MAIN['mu_S1'][o][s]; a = ac_hat.get(o, np.inf)
            mh[s] = a * np.log1p(mu / a) if sp.live(a) else mu
    design = _al.Design([('LNY_China', H1, ['China'])])
    M_ = _al.Model('gamma', design)
    INP = _sp.Inputs(MAIN['shares'], SIDS, thr=0.5)
    PTS = _sp.Points(len(multi), n=2 ** 12, r=4)


def truth(scen):
    a = SCEN[scen]
    return {o: (ac_hat[o] if a is None else a) for o in multi}


def p2(margins, acm):
    st = [(s, s.split('_', 1)[1], float(margins[s])) for s in SIDS]
    return sp.grouped_p(INP, st, {o: acm.get(o, np.inf) for o in multi}, multi, pts=PTS)


def simulate(acm, rng):
    Xs = {}
    for o in ORDER:
        X = GROUPS[o][1]; act = X >= 0
        a = acm.get(o, np.inf)
        live = sp.live(a)
        lam = np.array([(a * np.expm1(mh[s] / a) if live else mh[s]) for s in GROUPS[o][0]])
        eta = rng.gamma(a, 1 / a, size=T) if live else np.ones(T)
        h = np.exp(beta * H1) if o == 'China' else np.ones(T)
        pon = -np.expm1(-np.outer(eta * h, lam))
        Xs[o] = np.where(act, (rng.random(X.shape) < pon).astype(int), -1)
    return Xs


def profile_bounds(D, j, x, nll, cut):
    """alpha_c interval from the profile likelihood on log theta, tolerance 0.01 on the log scale"""
    from scipy.optimize import brentq
    lo, hi = cf.LOG_TH_MIN, cf.LOG_TH_MAX
    cache = {}

    def pf(v):
        if v not in cache:
            r = M_.fit(D, x0=x, fixed={j: v})
            cache[v] = 2 * (r.fun - nll) - cut if np.isfinite(r.fun) else 1e6
        return cache[v]
    v = float(np.clip(x[j], lo, hi))
    L = lo if pf(lo) <= 0 else brentq(pf, lo, v, xtol=1e-2)
    U = hi if pf(hi) <= 0 else brentq(pf, v, hi, xtol=1e-2)
    return (float(np.exp(-U)), float(np.exp(-L)) if L > lo + 1e-6 else float('inf'))


def one(job):
    scen, rep = job
    if 'al' not in globals():
        setup()
    rng = np.random.default_rng([20261212, ord(scen), rep])
    at = truth(scen)
    Xs = simulate(at, rng)
    D = M_.design.pack(Xs)
    mu0 = {s: (at[s.split('_', 1)[1]] * np.expm1(mh[s] / at[s.split('_', 1)[1]])
               if s.split('_', 1)[1] in multi and sp.live(at[s.split('_', 1)[1]]) else mh[s]) for s in SIDS}
    r = M_.fit(D, starts=[{o: np.log(0.5) for o in multi}, {o: np.log(0.02) for o in multi}], mu0=mu0)
    x, nll = r.x, float(r.fun)
    cut = float(stats.chi2.ppf(0.965, 1))
    box = {o: profile_bounds(D, M_.i_dep[o], x, nll, cut) for o in multi}
    ahat = {o: float(np.exp(-x[M_.i_dep[o]])) for o in multi}
    marg = {}
    for s in SIDS:
        o = s.split('_', 1)[1]; mu = float(np.exp(x[SIDX[s]]))
        a = ahat.get(o, np.inf)
        marg[s] = a * np.log1p(mu / a) if sp.live(a) else mu
    vals = []
    for combo in itertools.product(*[[box[o][0], (np.sqrt(box[o][0] * min(box[o][1], 1e4))), box[o][1]] for o in multi]):
        vals.append(p2(marg, dict(zip(multi, combo))))
    lo_, hi_ = float(min(vals)), float(max(vals))
    p_dep = p2(marg, at); p_full = p2(mh, at)
    inside = all(box[o][0] <= at[o] * (1 + 1e-9) and (at[o] <= box[o][1] * (1 + 1e-9) or np.isinf(box[o][1])) for o in multi)
    return dict(scen=scen, rep=rep, nll=nll, converged=bool(r.success), ahat=ahat, box=box, range=[lo_, hi_],
                p_dep=p_dep, p_full=p_full, alpha=bool(inside), dep=bool(lo_ - 1e-12 <= p_dep <= hi_ + 1e-12),
                full=bool(lo_ - 1e-12 <= p_full <= hi_ + 1e-12), corner_max=bool(np.argmax(vals) == 0),
                onsets=int(sum((Xs[o] == 1).sum() for o in ORDER)))


if __name__ == '__main__':
    t0 = time.time()
    out = f'{W}/app_v11_coverage.jsonl'
    done = set()
    if _os.path.exists(out):
        for ln in open(out):
            d = json.loads(ln); done.add((d['scen'], d['rep']))
    jobs = [(s, r) for r in range(NREP) for s in SCEN if (s, r) not in done]
    print(f'{len(jobs)} replicates to run ({len(done)} done) with {NWORK} workers', flush=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(NWORK) as pool, open(out, 'a') as f:
        for k, res in enumerate(pool.imap_unordered(one, jobs)):
            f.write(json.dumps(res, default=float) + '\n'); f.flush()
            if (k + 1) % 25 == 0:
                print(f'   {k + 1}/{len(jobs)}  ({time.time() - t0:.0f}s)', flush=True)
    rows = [json.loads(ln) for ln in open(out)]
    setup()
    summ = {}
    for s in SCEN:
        R = [r for r in rows if r['scen'] == s and r['rep'] < NREP]
        n = len(R)
        at = truth(s)
        summ[s] = dict(n=n, truth={o: (v if np.isfinite(v) else None) for o, v in at.items()},
                       p2_truth=p2(mh, at), p2_independence=p2(mh, {}),
                       coverage_alpha=float(np.mean([r['alpha'] for r in R])), coverage_dep=float(np.mean([r['dep'] for r in R])),
                       coverage_full=float(np.mean([r['full'] for r in R])), converged=float(np.mean([r['converged'] for r in R])),
                       corner_max=float(np.mean([r['corner_max'] for r in R])),
                       range_lo_median=float(np.median([r['range'][0] for r in R])), range_hi_median=float(np.median([r['range'][1] for r in R])),
                       width_median=float(np.median([r['range'][1] - r['range'][0] for r in R])),
                       se_binomial=float(np.sqrt(0.9 * 0.1 / max(n, 1))))
        print(f"[{s}] n {n}: coverage alpha {summ[s]['coverage_alpha']:.3f} dep {summ[s]['coverage_dep']:.3f} full {summ[s]['coverage_full']:.3f}; "
              f"P2 truth {100 * summ[s]['p2_truth']:.3f}%; median range {100 * summ[s]['range_lo_median']:.2f}-{100 * summ[s]['range_hi_median']:.2f}%")
    json.dump(dict(replicates=NREP, level=0.965, summary=summ, elapsed_s=time.time() - t0), open(f'{W}/app_v11_coverage.json', 'w'), indent=1, default=float)
    print('done', round(time.time() - t0), 's')
