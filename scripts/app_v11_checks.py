"""Paper S v2.3 (Supplementary S10, S11 and S15): numerical checks of statements in the supplement.
 1. convergence of the case fits of Table 4 and Section 5.2: the frailty, independence and BFR models with the
    calendar term, the frailty and independence models without it, and both models on the supply-side onsets
    (75% rule); optimiser status and the largest gradient component not held at a bound
 2. standard error of the conditional quasi-Monte Carlo value (sysprob.fused_p) at omega = 0, 0.3, 0.4 and 1 of the
    model F range, at the dispersions that give the upper end (app_v10_fusion.json)
 3. the decision grid of app_v11_sensitivity.py (4 x 2^12 points) against the full computation (8 x 2^14 points) at
    the most dependent corner of Theta, before and after the moves that Table S15 reports
 4. P2 with the margins of the main fit at the China dispersion estimated from exporters' records
    (app_v11_mirror.json)
Output: work/app/app_v11_checks.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
_os.chdir(SP_ROOT)
import numpy as np
import pandas as pd
import app_model2 as am
from app_model2 import Model2, GROUPS, multi, origins, H1, W, S1_STARTS, BFR_STARTS
import sysprob as sp

t0 = time.time()
OUT = {}
MAIN = json.load(open(f'{W}/app_v07_main.json'))
ORDER = list(origins.index)
shares = MAIN['shares']
ac_hat = {o: MAIN['alpha_c'][o]['ac_hat'] for o in multi}
lo965 = {o: MAIN['alpha_c'][o]['ac_lo96.5'] for o in multi}


# ---------------------------------------------------------------- 1. convergence of the case fits
def report(label, m, r):
    b = m.start()[1]
    g = np.asarray(m.g(np.asarray(r.x)))
    lo = np.array([x[0] if x[0] is not None else -np.inf for x in b])
    hi = np.array([x[1] if x[1] is not None else np.inf for x in b])
    free = ~((np.isclose(r.x, lo) & (g > 0)) | (np.isclose(r.x, hi) & (g < 0)))
    pg = float(np.abs(g[free]).max()) if free.any() else 0.0
    print(f'{label:34s} success {r.success!s:5s} nll {r.fun:.4f} max|proj grad| {pg:.2e}  {r.message}', flush=True)
    return dict(success=bool(r.success), nll=float(r.fun), proj_grad=pg, message=str(r.message))


C = {}
m = Model2('S1', H=H1, scope='China'); C['S1 calendar'] = report('S1, calendar term', m, m.fit(starts=S1_STARTS))
m = Model2('IND', H=H1, scope='China'); C['IND calendar'] = report('IND, calendar term', m, m.fit())
m = Model2('BFR', H=H1, scope='China'); C['BFR calendar'] = report('BFR, calendar term', m, m.fit(starts=BFR_STARTS))
m = Model2('S1'); C['S1 no calendar'] = report('S1, no calendar term', m, m.fit(starts=S1_STARTS))
m = Model2('IND'); C['IND no calendar'] = report('IND, no calendar term', m, m.fit())
CL = pd.read_csv(f'{W}/onset_classification.csv', parse_dates=['period'])
key = set(zip(CL[CL.demand75].sid, CL[CL.demand75].period))
E2 = am.E.copy()
E2.loc[[(s, t) in key for s, t in zip(E2.sid, E2.period)], 'event'] = 0
G = {o: am.group_matrix(o, E2) for o in origins.index}
m = Model2('S1', groups=G, H=H1, scope='China'); C['S1 supply'] = report('S1, supply-side, calendar term', m, m.fit(starts=S1_STARTS))
m = Model2('IND', groups=G, H=H1, scope='China'); C['IND supply'] = report('IND, supply-side, calendar term', m, m.fit())
OUT['convergence'] = C
print(f'1. convergence done ({time.time() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------- 3 and 4. grouped model: grid against full, mirror
def marg(o, mu):
    a = ac_hat.get(o, np.inf)
    return a * np.log1p(mu / a) if sp.live(a) else mu


ST = [(s, o, float(marg(o, MAIN['mu_S1'][o][s]))) for o in ORDER for s in GROUPS[o][0]]
INP = sp.Inputs(shares, [s for s, _, _ in ST], thr=0.5)
PTS = sp.Points(len(multi))
PTS_FAST = sp.Points(len(multi), n=2 ** 12, r=4)


def P(acm, moved=(), pts=PTS):
    return float(sp.grouped_p(INP, ST, {o: acm.get(o, np.inf) for o in multi}, list(multi), k=2, pts=pts, moved=moved))


SENS = json.load(open(f'{W}/app_v11_sensitivity.json'))
GF = dict(corner_fast=P(lo965, pts=PTS_FAST), corner_full=P(lo965), grid_max_stored=SENS['decision']['upper_end_before'])
for s in ('811292_China', '282560_China', '370790_Japan'):
    GF[f'after_{s}_fast'] = P(lo965, moved=(s,), pts=PTS_FAST)
    GF[f'after_{s}_full'] = P(lo965, moved=(s,))
    GF[f'after_{s}_stored_worst'] = SENS['decision']['worst_after_by_stream'][s]
GF['largest_difference'] = max(abs(GF[k] - GF[k.replace('_fast', '_full')]) for k in GF if k.endswith('_fast'))
OUT['grid_vs_full'] = GF
print(f"3. grid against full: corner {100 * GF['corner_fast']:.4f}% (grid) vs {100 * GF['corner_full']:.4f}% (full); "
      f"largest difference {100 * GF['largest_difference']:.5f} points ({time.time() - t0:.0f}s)", flush=True)

MIR = json.load(open(f'{W}/app_v11_mirror.json'))
a_mir = MIR['refit']['origins']['China']['ac_hat']
OUT['p2_at_mirror'] = dict(ac_mirror_china=a_mir, independence=P({}), fitted=P(ac_hat),
                           mirror_china_only=P({'China': a_mir}),
                           mirror_china_with_fitted_usa=P({'China': a_mir, 'USA': ac_hat['USA']}),
                           lo965=lo965['China'])
print(f"4. P2 at the mirror China dispersion {a_mir:.3f}: "
      f"{100 * OUT['p2_at_mirror']['mirror_china_with_fitted_usa']:.3f}% ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- 2. QMC standard error on the model F range
_argv = sys.argv
sys.argv = [_argv[0], '0']                     # app_v10_fusion reads its bootstrap count at import
import app_v10_fusion as F
sys.argv = _argv
R = json.load(open(f'{W}/app_v10_fusion.json'))['results']
SE = {}
for kind in ('assoc', 'cosine'):
    lab = F.labels(kind)
    D = F.pack_all(F.XOBS, lab)
    i_omega, _ = F.layout(False)
    j = i_omega[F.multi[0]]
    rF = F.fit(D, starts=[dict(omega0=v) for v in (0.1, 0.5, 0.9)])
    cluster_of = {s: lab[int(s.split('_')[0])] for s in F.SIDS}
    lay = sp.fused_layout({o: F.GROUPS[o][0] for o in F.multi}, cluster_of)
    pts = sp.Points(len(lay))
    inp = sp.Inputs(F.SHARES, F.SIDS, thr=0.5)
    for row in R[kind]['range_over_omega']['rows']:
        ph = row['omega']
        if round(ph, 1) not in (0.0, 0.3, 0.4, 1.0):
            continue
        x0 = rF.x.copy(); x0[j] = ph
        r = F.fit(D, fixed={j: float(ph)}, starts=[x0])
        mh = F.marginal_hazards(r.x)
        st = [(s, o, float(mh[o][jj])) for o in F.ORDER for jj, s in enumerate(F.GROUPS[o][0])]
        acm = {o: (a if a is not None else np.inf) for o, a in row['max']['ac'].items()}
        v, se = sp.fused_p(inp, st, acm, {o: float(ph) for o in F.multi}, lay, cluster_of, k=2, pts=pts, return_se=True)
        SE[f'{kind}_{ph:.1f}'] = dict(p=100 * float(v), se=100 * float(se), stored=100 * row['max']['p_two'])
        print(f'2. {kind} omega {ph:.1f}: {100 * v:.4f}% se {100 * se:.6f} (stored {100 * row["max"]["p_two"]:.4f})', flush=True)
OUT['qmc_se_fusion'] = SE
OUT['note'] = 'qmc_se_fusion values in percentage points; all other probabilities as fractions'
OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v11_checks.json', 'w'), indent=1)
print(f'wrote {W}/app_v11_checks.json ({time.time() - t0:.0f}s)')
