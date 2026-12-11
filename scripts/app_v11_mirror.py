"""Paper S v2.3 (Supplementary S15): mirror statistics as a check on the onset record.
The exporters' own records of shipments to Korea (China, Japan and the United States, UN Comtrade, retrieved by
fetch_comtrade_mirror.sh) are put through the onset rule of app_events.py, and the resulting onsets are compared with
the import-side onsets of the 26 streams from those three origins.
 1. series: exporter net weight, with months that carry a value but no weight imputed at the series' median unit value;
    a series whose weight is missing in more than half of its months is measured by value instead. A month without a
    record inside the coverage window counts as zero exports (as on the import side). Coverage: Japan and the United
    States 2014-2025, China 2016-2024 (monthly partner detail starts in 2016 and 2025 was not yet available).
 2. onsets: value below 50% of the trailing 12-month median, first month of the run, as on the import side.
    Risk set for the comparison: months in which the import-side stream is active and the mirror trailing median is
    positive (so both rules look at the same stream-months).
 3. agreement: 2x2 table, Cohen's kappa, share of import-side onsets matched by a mirror onset in the same month and
    within one month; the same by origin; monthly correlation of log quantities.
 4. co-onsets: origin-months with two or more import-side onsets and the mirror count in the same months (exact, +-1);
    the Germanium-pair months of 2023.
 5. refit: the main model (S-0, Lunar New Year term on China) on mirror onsets in the common risk set, and for
    comparison on the import-side onsets of the same stream-months; per-origin
    alpha_c, 90% profile bounds, boundary LR, AIC against independence.
Output: work/app/app_v11_mirror.json, work/app/mirror_events.csv (derived onsets only; the raw exporter records stay
in data_raw/comtrade_mirror and are not redistributed).
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, glob, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np, pandas as pd

t0 = time.time()
W = f'{SP_ROOT}/work/app'
RAW = f'{SP_ROOT}/data_raw/comtrade_mirror'
NAMES = {156: 'China', 392: 'Japan', 842: 'USA'}
COVER = {156: ('2016-01-01', '2024-12-01'), 392: ('2014-01-01', '2025-12-01'), 842: ('2014-01-01', '2025-12-01')}
months = pd.date_range('2014-01-01', '2025-12-01', freq='MS')

# ---------------------------------------------------------------- 1. exporter records
rows = []
files = sorted(glob.glob(f'{RAW}/*.json'))
for f in files:
    with open(f) as fh:
        d = json.load(fh)
    for r in d.get('data') or []:
        if r.get('flowCode') != 'X' or r.get('partnerCode') != 410 or r.get('reporterCode') not in NAMES:
            continue
        if r.get('partner2Code') not in (0, None) or r.get('customsCode') not in ('C00', None) \
                or r.get('motCode') not in (0, None):
            continue
        p = str(r['period'])
        rows.append(dict(period=pd.Timestamp(f'{p[:4]}-{p[4:6]}-01'), code=int(r['cmdCode']),
                         reporter=int(r['reporterCode']), usd=r.get('primaryValue'), kg=r.get('netWgt')))
R = pd.DataFrame(rows).drop_duplicates(['period', 'code', 'reporter'])
print(f'files {len(files)}, records {len(R)}')

E = pd.read_csv(f'{W}/stream_events.csv', parse_dates=['period'])
E = E[E.partner.isin(NAMES)].copy()
E['sid'] = E.code.astype(str) + '_' + E.origin
streams = sorted(E.drop_duplicates('sid')[['sid', 'code', 'partner']].itertuples(index=False, name=None))
imp_q = E.pivot(index='period', columns='sid', values='value')
imp_ev = E.pivot(index='period', columns='sid', values='event')
imp_act = E.pivot(index='period', columns='sid', values='active').astype(bool)
eval_months = imp_ev.index

series, meas, mev, mrisk = {}, {}, {}, {}
for sid, c, p in streams:
    lo, hi = COVER[p]
    win = months[(months >= lo) & (months <= hi)]
    sub = R[(R.code == c) & (R.reporter == p)].set_index('period').reindex(win)
    usd = sub.usd.astype(float); kg = sub.kg.astype(float)
    has = usd.notna() & (usd > 0)
    kg_ok = kg.where(kg > 0)
    if (kg_ok.notna() & has).sum() >= 0.5 * max(int(has.sum()), 1):
        uv = (usd / kg_ok).median()
        q = kg_ok.where(kg_ok.notna(), usd / uv); meas[sid] = 'weight'
    else:
        q = usd; meas[sid] = 'value'
    q = q.where(has, 0.0).fillna(0.0)
    q = q.reindex(months)                                         # NaN outside the coverage window
    med = q.shift(1).rolling(12, min_periods=12).median()
    low = (q < 0.5 * med) & (med > 0)
    ev = low & ~low.shift(1, fill_value=False)
    series[sid] = q
    mev[sid] = ev.reindex(eval_months).fillna(False).astype(int)
    mrisk[sid] = ((med > 0) & q.notna()).reindex(eval_months).fillna(False) & imp_act[sid]
MEV = pd.DataFrame(mev); RISK = pd.DataFrame(mrisk)
IEV = (imp_ev == 1).astype(int)

# ---------------------------------------------------------------- 3. agreement
def agree(cols):
    rk = RISK[cols].values; a = IEV[cols].values[rk]; b = MEV[cols].values[rk]
    n = len(a); n11 = int(((a == 1) & (b == 1)).sum()); n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum()); n00 = n - n11 - n10 - n01
    po = (n11 + n00) / n
    pe = ((n11 + n10) * (n11 + n01) + (n00 + n10) * (n00 + n01)) / n ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    # import-side onsets matched by a mirror onset within one month (mirror onset at t-1, t or t+1, same stream)
    near = 0; tot = 0
    for s in cols:
        iv = IEV[s].values; mv = MEV[s].values; rv = RISK[s].values
        for t in np.where((iv == 1) & rv)[0]:
            tot += 1
            near += int(mv[max(t - 1, 0):t + 2].max() == 1)
    return dict(stream_months=n, import_onsets=n11 + n10, mirror_onsets=n11 + n01, both=n11, import_only=n10,
                mirror_only=n01, neither=n00, kappa=float(kappa), share_same_month=n11 / max(n11 + n10, 1),
                share_within_one=near / max(tot, 1), share_mirror_confirmed=n11 / max(n11 + n01, 1))

OUT = dict(files=len(files), records=int(len(R)), coverage={NAMES[p]: COVER[p] for p in COVER},
           measure=meas, n_streams=len(streams))
sids_by = {o: [s for s, c, p in streams if NAMES[p] == o] for o in NAMES.values()}
OUT['agreement'] = {'all': agree([s for s, _, _ in streams])}
for o, cols in sids_by.items():
    OUT['agreement'][o] = agree(cols)
cors = {}
for s, c, p in streams:
    a = imp_q[s]; b = series[s].reindex(imp_q.index)
    ok = a.notna() & b.notna() & (a > 0) & (b > 0)
    cors[s] = float(np.corrcoef(np.log(a[ok]), np.log(b[ok]))[0, 1]) if ok.sum() >= 12 else None
OUT['log_quantity_correlation'] = cors
vals = [v for v in cors.values() if v is not None]
OUT['log_quantity_correlation_median'] = float(np.median(vals))
for k, v in OUT['agreement'].items():
    print(f"[{k}] n {v['stream_months']} import {v['import_onsets']} mirror {v['mirror_onsets']} both {v['both']} "
          f"kappa {v['kappa']:.2f} same {v['share_same_month']:.2f} within1 {v['share_within_one']:.2f}")
print('median log-quantity correlation', round(OUT['log_quantity_correlation_median'], 2))

# ---------------------------------------------------------------- 4. co-onsets
co = {}
for o, cols in sids_by.items():
    rk = RISK[cols]
    imp_k = (IEV[cols] * rk).sum(axis=1); mir_k = (MEV[cols] * rk).sum(axis=1)
    mir_k1 = pd.Series([(MEV[cols].iloc[max(t - 1, 0):t + 2] * rk.iloc[max(t - 1, 0):t + 2]).max(axis=0).sum()
                        for t in range(len(eval_months))], index=eval_months)
    inwin = rk.any(axis=1)
    multi_months = imp_k[(imp_k >= 2) & inwin]
    co[o] = dict(months_in_window=int(inwin.sum()),
                 import_k_counts={int(k): int(v) for k, v in imp_k[inwin].value_counts().sort_index().items()},
                 mirror_k_counts={int(k): int(v) for k, v in mir_k[inwin].value_counts().sort_index().items()},
                 import_multi=[dict(period=str(t.date())[:7], import_k=int(imp_k[t]), mirror_k=int(mir_k[t]),
                                    mirror_k_within_one=int(mir_k1[t])) for t in multi_months.index],
                 mirror_multi=[dict(period=str(t.date())[:7], mirror_k=int(mir_k[t]), import_k=int(imp_k[t]))
                               for t in mir_k[(mir_k >= 2) & inwin].index])
    mm = co[o]['import_multi']
    co[o]['import_multi_confirmed_exact'] = int(sum(m['mirror_k'] >= 2 for m in mm))
    co[o]['import_multi_confirmed_within_one'] = int(sum(m['mirror_k_within_one'] >= 2 for m in mm))
    print(f"[{o}] import multi-onset months {len(mm)}, mirror >=2 same month {co[o]['import_multi_confirmed_exact']}, "
          f"within one {co[o]['import_multi_confirmed_within_one']}; mirror multi-onset months {len(co[o]['mirror_multi'])}")
OUT['co_onsets'] = co
ge = {}
for s in ('811292_China', '282560_China'):
    if s in series:
        q = series[s]; med = q.shift(1).rolling(12, min_periods=12).median()
        ge[s] = {str(t.date())[:7]: dict(mirror_q=float(q[t]), mirror_trailing_median=float(med[t]),
                                          mirror_onset=int(MEV[s].get(t, 0)), import_onset=int(IEV[s].get(t, 0)),
                                          import_active=bool(imp_act[s].get(t, False)))
                 for t in pd.date_range('2023-06-01', '2023-12-01', freq='MS')}
OUT['germanium_2023'] = ge
for s, d in ge.items():
    print(s, {k: (round(v['mirror_q']), round(v['mirror_trailing_median']), v['mirror_onset'], v['import_onset'])
              for k, v in d.items()})

# ---------------------------------------------------------------- 5. refit on mirror onsets, and on import onsets in the same risk set
import app_model2 as am
from app_model2 import Model2, GROUPS, H1, S1_STARTS, summarise_S1


def refit(EV):
    """the main model with the onsets of the three groups taken from EV (mirror or import side) in the common risk set;
    the eight other origins keep their import-side onsets"""
    groups = {}
    for o, (sids, X) in GROUPS.items():
        if o not in sids_by:
            groups[o] = (sids, X); continue
        Xm = np.full(X.shape, -1, int)
        for j, s in enumerate(sids):
            rk = RISK[s].reindex(pd.DatetimeIndex(am.periods)).fillna(False).values
            mv = EV[s].reindex(pd.DatetimeIndex(am.periods)).fillna(0).values
            Xm[rk, j] = mv[rk]
        groups[o] = (sids, Xm)
    M1 = Model2('S1', groups=groups, H=H1, scope='China'); r1 = M1.fit(starts=S1_STARTS)
    M0 = Model2('IND', groups=groups, H=H1, scope='China'); r0 = M0.fit()
    summ = summarise_S1(M1, r1.x, float(r1.fun), float(r0.fun), prof=True)
    aic = {'S1': 2 * float(r1.fun) + 2 * M1.npar(), 'IND': 2 * float(r0.fun) + 2 * M0.npar()}
    return dict(nll={'S1': float(r1.fun), 'IND': float(r0.fun)}, aic=aic, beta=float(r1.x[M1.i_beta]),
                converged={'S1': bool(r1.success), 'IND': bool(r0.success)},
                origins={o: summ[o] for o in M1.common}, lr_all=summ['lr_all'],
                onsets={o: int((groups[o][1] == 1).sum()) for o in sids_by},
                stream_months={o: int((groups[o][1] >= 0).sum()) for o in sids_by})


for key, EV in (('refit', MEV), ('refit_import_same_risk_set', IEV)):
    OUT[key] = R_ = refit(EV)
    print(f"{key}: AIC S1 {R_['aic']['S1']:.1f} IND {R_['aic']['IND']:.1f}; beta {R_['beta']:.2f}; "
          + '; '.join(f"{o} ac {d['ac_hat']:.3g} ({d['ac_lo']:.3g}-{d['ac_hi']:.3g}) LR {d['lr_boundary']:.2f}"
                      for o, d in R_['origins'].items()) + f"; onsets {R_['onsets']}")

# derived onsets only
rec = []
for s, c, p in streams:
    for t in eval_months:
        if RISK[s][t]:
            rec.append(dict(period=str(t.date()), sid=s, mirror_onset=int(MEV[s][t]), import_onset=int(IEV[s][t])))
pd.DataFrame(rec).to_csv(f'{W}/mirror_events.csv', index=False)
with open(f'{W}/app_v11_mirror.json', 'w') as fh:
    json.dump(OUT, fh, indent=1, default=float)
print(f'done {time.time() - t0:.0f} s')
