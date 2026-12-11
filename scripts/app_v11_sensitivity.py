"""Paper S v2.3 (Supplementary S11): sensitivity of the system outputs to the structure function, the profile-likelihood
interval of the system probability, and decision rules for re-sourcing under the origin structure.

All system probabilities are by conditional quasi-Monte Carlo (sysprob.py), margins held at the estimates of the main
fit (app_v07_main.json), ordinary month.
 1. structure function: threshold 0.4, 0.5, 0.6 (share of an input's import value carried by interrupted streams above
    which the input is disrupted) x k = 1, 2, 3 (number of disrupted inputs at which the product is disrupted):
    P(k or more inputs disrupted) at independence, at the fitted values and at the most dependent corner of Theta_s
    (96.5% per origin); whether that corner gives the maximum over a 3 x 3 x 3 grid of Theta_s; the stream with the
    largest re-sourcing priority at the corner.
 2. profile-likelihood interval of P2 = P(two or more inputs disrupted). The likelihood separates over the origin groups
    (each group has its own margins and dispersion; the calendar coefficient belongs to the China group), so the joint
    profile likelihood ratio of the three dispersions is the sum of the per-origin profile curves d_g, tabulated here
    on a fine grid. The interval at level 1 - a is the range of P2 over {sum_g d_g(theta_g) <= chi2_1(1 - a)}: an upper
    (lower) end allots the budget chi2_1(1 - a) among the groups and moves each dispersion to the most (least) dependent
    value its share allows; a search over the allotments gives the ends.
 3. decision rules over the grid of Theta_s used in Section 5.4 (7 values per origin from the 96.5% lower bound to 1e4):
    for each stream of the three groups, P2 after the stream is moved out of its group (independent, same margin).
    Rules: largest import share; largest priority at the fitted values; largest priority at the most dependent corner;
    minimax (smallest worst case of P2 after the move); minimax regret; largest priority per unit of import share.
Output: work/app/app_v11_sensitivity.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, itertools, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np
import jax.numpy as jnp
from scipy import stats
import app_model2 as am
from app_model2 import Model2, GROUPS, multi, origins, H1, W
import ccffit2 as cf
import sysprob as sp

t0 = time.time()
MAIN = json.load(open(f'{W}/app_v07_main.json'))
SCOPE = 'China'
ORDER = list(origins.index)
shares = MAIN['shares']
ac_hat = {o: MAIN['alpha_c'][o]['ac_hat'] for o in multi}
lo965 = {o: MAIN['alpha_c'][o]['ac_lo96.5'] for o in multi}
live = sp.live


def marg(o, mu):
    a = ac_hat.get(o, np.inf)
    return a * np.log1p(mu / a) if live(a) else mu


ST = [(s, o, float(marg(o, MAIN['mu_S1'][o][s]))) for o in ORDER for s in GROUPS[o][0]]
SIDS = [s for s, _, _ in ST]
INP = {thr: sp.Inputs(shares, SIDS, thr=thr) for thr in (0.4, 0.5, 0.6)}
PTS = sp.Points(len(multi))                          # 8 x 2^14 points: headline values
PTS_FAST = sp.Points(len(multi), n=2 ** 12, r=4)     # grids and decision rules
CAND = [s for s, o, _ in ST if o in multi]


def P(acm, thr=0.5, k=2, moved=(), pts=PTS, se=False):
    full = {o: acm.get(o, np.inf) for o in multi}
    return sp.grouped_p(INP[thr], ST, full, list(multi), k=k, pts=pts, moved=moved, return_se=se)


OUT = dict(method='conditional quasi-Monte Carlo (sysprob.py); margins at the main fit; ordinary month')

# ---------------------------------------------------------------- 1. threshold x k
rows = []
coarse = {o: [lo965[o], float(np.sqrt(lo965[o] * 1e4)), np.inf] for o in multi}
for thr in (0.4, 0.5, 0.6):
    for k in (1, 2, 3):
        ind = P({}, thr, k); fit = P(ac_hat, thr, k); cor = P(lo965, thr, k)
        grid = [P(dict(zip(multi, c)), thr, k, pts=PTS_FAST) for c in itertools.product(*[coarse[o] for o in multi])]
        pri = {s: cor - P(lo965, thr, k, moved=(s,)) for s in CAND}
        lead = sorted(pri.items(), key=lambda kv: -kv[1])[:3]
        rows.append(dict(thr=thr, k=k, independence=ind, fitted=fit, corner=cor, ratio=cor / ind if ind > 0 else None,
                         corner_is_max=bool(np.argmax(grid) == 0), min_at_independence=bool(np.argmin(grid) == len(grid) - 1),
                         lead=[(s, v) for s, v in lead]))
        print(f"thr {thr} k {k}: indep {100 * ind:.4f}% fitted {100 * fit:.4f}% corner {100 * cor:.4f}% "
              f"(x{cor / ind:.3f}); corner max {rows[-1]['corner_is_max']}; lead {[(s, round(100 * v, 3)) for s, v in lead]}  ({time.time() - t0:.0f}s)", flush=True)
OUT['structure_function'] = rows

# ---------------------------------------------------------------- 2. profile-likelihood interval of P2
M1 = Model2('S1', H=H1, scope=SCOPE)
x1 = np.load(f'{W}/app_v07_x.npy')
nll1 = float(M1.f(jnp.asarray(x1)))
curves = {}
for o in multi:
    j = M1.gp[o]
    th_hat = float(x1[j])
    grid = np.unique(np.concatenate([np.linspace(cf.LOG_TH_MIN, np.log(4.0), 70), [th_hat]]))
    d = []
    for v in grid:
        d.append(0.0 if abs(v - th_hat) < 1e-12 else float(2 * (M1.fit(x0=x1, fixed={j: v}).fun - nll1)))
    d = np.maximum(np.array(d), 0.0)
    curves[o] = dict(log_th=grid.tolist(), d=d.tolist(), log_th_hat=th_hat)
    print(f"profile {o}: log theta_hat {th_hat:.3f}; d at independence {d[0]:.3f}; d at log(4) {d[-1]:.2f}  ({time.time() - t0:.0f}s)", flush=True)
OUT['profile_curves'] = curves


def side_funcs(o):
    c = curves[o]; g = np.array(c['log_th']); d = np.array(c['d']); h = c['log_th_hat']
    R = g >= h - 1e-12; L = g <= h + 1e-12
    gr, dr = g[R], np.maximum.accumulate(d[R])                 # increasing to the right (more dependence)
    gl, dl = g[L][::-1], np.maximum.accumulate(d[L][::-1])     # increasing to the left (towards independence)
    return (gr, dr), (gl, dl)


SIDES = {o: side_funcs(o) for o in multi}


def theta_at(o, b, side):
    """log theta reached with budget b on the given side ('dep' towards dependence, 'ind' towards independence)"""
    (gr, dr), (gl, dl) = SIDES[o]
    g, d = (gr, dr) if side == 'dep' else (gl, dl)
    if b >= d[-1]:
        return g[-1]
    i = int(np.searchsorted(d, b, side='right'))
    if i == 0:
        return g[0]
    t = (b - d[i - 1]) / (d[i] - d[i - 1]) if d[i] > d[i - 1] else 0.0
    return g[i - 1] + t * (g[i] - g[i - 1])


def ac_of(lt):
    return np.inf if lt <= cf.LOG_TH_MIN + 1e-9 else float(np.exp(-lt))


def interval(cut, n=24):
    out = {}
    for sense, side in (('max', 'dep'), ('min', 'ind')):
        best = None
        cand = [(i, j_, n - i - j_) for i in range(n + 1) for j_ in range(n + 1 - i)]
        for step in (n, 4 * n):
            for c in cand:
                b = [cut * x / step for x in c]
                acm = {o: ac_of(theta_at(o, bb, side)) for o, bb in zip(multi, b)}
                v = P(acm, pts=PTS_FAST)
                if best is None or (v > best[0] if sense == 'max' else v < best[0]):
                    best = (v, b, acm)
            # refine around the best allotment on a 4x finer simplex
            bi = [int(round(x / cut * 4 * n)) for x in best[1]]
            cand = []
            for di in range(-4, 5):
                for dj in range(-4, 5):
                    c = (bi[0] + di, bi[1] + dj, 4 * n - bi[0] - di - bi[1] - dj)
                    if min(c) >= 0:
                        cand.append(c)
        v = P(best[2])
        out[sense] = dict(p_two=v, budget=best[1], ac={o: (a if np.isfinite(a) else None) for o, a in best[2].items()})
    return out


OUT['joint_lr_independence'] = float(sum(np.array(curves[o]['d'])[0] for o in multi))
OUT['joint_lr_independence_main'] = MAIN['fits']['lr_all']
w = [stats.binom.pmf(i, 3, 0.5) for i in range(4)]
OUT['joint_lr_p_chibar'] = float(sum(w[i] * stats.chi2.sf(MAIN['fits']['lr_all'], i) for i in range(1, 4)))
OUT['profile_interval'] = {}
for lev in (0.90, 0.95):
    cut = float(stats.chi2.ppf(lev, 1))
    r = interval(cut)
    OUT['profile_interval'][str(lev)] = dict(cut=cut, **r)
    print(f"profile interval {lev:.2f}: P2 {100 * r['min']['p_two']:.4f}% to {100 * r['max']['p_two']:.4f}%; "
          f"max at {r['max']['ac']} (budget {[round(b, 2) for b in r['max']['budget']]}); min at {r['min']['ac']}  ({time.time() - t0:.0f}s)", flush=True)
print(f"joint LR at independence {OUT['joint_lr_independence']:.3f} (main {OUT['joint_lr_independence_main']:.3f}); chi-bar p {OUT['joint_lr_p_chibar']:.3f}")

# ---------------------------------------------------------------- 3. decision rules over the grid of Theta_s
gridvals = {o: list(np.exp(np.linspace(np.log(lo965[o]), np.log(1e4), 7))) for o in multi}
pts_list = list(itertools.product(*[gridvals[o] for o in multi]))
base, after = [], {s: [] for s in CAND}
for c in pts_list:
    acm = {o: (a if a < 5e3 else np.inf) for o, a in zip(multi, c)}
    b0 = P(acm, pts=PTS_FAST); base.append(b0)
    for s in CAND:
        after[s].append(P(acm, moved=(s,), pts=PTS_FAST))
base = np.array(base); A = np.array([after[s] for s in CAND])           # streams x grid points
gain = base[None, :] - A
best_after = A.min(0)
regret = A - best_after[None, :]
lead_counts = {}
for jj in range(A.shape[1]):
    s = CAND[int(np.argmax(gain[:, jj]))]
    lead_counts[s] = lead_counts.get(s, 0) + 1
pri_fit = {s: P(ac_hat) - P(ac_hat, moved=(s,)) for s in CAND}
pri_cor = {s: P(lo965) - P(lo965, moved=(s,)) for s in CAND}
rules = {
    'largest_share': max(CAND, key=lambda s: shares[s]),
    'priority_fitted': max(CAND, key=lambda s: pri_fit[s]),
    'priority_corner': max(CAND, key=lambda s: pri_cor[s]),
    'minimax': CAND[int(np.argmin(A.max(1)))],
    'minimax_regret': CAND[int(np.argmin(regret.max(1)))],
    'priority_per_share_corner': max(CAND, key=lambda s: pri_cor[s] / shares[s]),
    'priority_per_share_fitted': max(CAND, key=lambda s: pri_fit[s] / shares[s]),
}
ix = {s: i for i, s in enumerate(CAND)}
OUT['decision'] = dict(
    grid_points=len(pts_list), upper_end_before=float(base.max()),
    rules={k: dict(stream=s, share=shares[s], worst_after=float(A[ix[s]].max()), max_regret=float(regret[ix[s]].max()),
                   priority_fitted=pri_fit[s], priority_corner=pri_cor[s]) for k, s in rules.items()},
    leading_stream_counts=lead_counts,
    leading_group_share={o: sum(v for s, v in lead_counts.items() if s.endswith('_' + o)) / len(pts_list) for o in multi},
    worst_after_by_stream={s: float(A[ix[s]].max()) for s in CAND},
    max_regret_by_stream={s: float(regret[ix[s]].max()) for s in CAND},
    priority_fitted=pri_fit, priority_corner=pri_cor)
print('decision rules:')
for k_, v in OUT['decision']['rules'].items():
    print(f"   {k_:<26} {v['stream']:<16} share {v['share']:.2f} worst after {100 * v['worst_after']:.4f}% max regret "
          f"{100 * v['max_regret']:.4f} pp; priority fitted {100 * v['priority_fitted']:.3f} corner {100 * v['priority_corner']:.3f}")
print('   upper end before', round(100 * base.max(), 4), '; leading group share over the grid', OUT['decision']['leading_group_share'])
print('   leading streams', lead_counts)
OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v11_sensitivity.json', 'w'), indent=1, default=float)
print('done', round(OUT['elapsed_s']), 's')
