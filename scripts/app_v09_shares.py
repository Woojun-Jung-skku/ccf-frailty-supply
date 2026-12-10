"""Paper S, Sections 1 and 5.1: who supplies the ten inputs, by import value, 2015-2025.

Reads the Comtrade panel (work/app/korea_imports_long.csv, written by app_build.py from the files that
fetch_comtrade.sh downloads) and the archived stream panel (work/app/stream_events.csv), and computes
 1. each origin's share of the import value of the ten inputs over January 2015 - December 2025
    (US$ customs value; the denominator is the sum over all partners), and the share of Japan and China together,
    by sub-period and without silicon wafers;
 2. the largest origin of each input;
 3. for the three origin groups of Section 5.1, the number of streams, of onsets and of months with an onset;
 4. a check that the downloaded panel gives the stream shares stored in work/app/app_v07_main.json.
Output: work/app/app_v09_shares.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json
import pandas as pd

W = f'{SP_ROOT}/work/app'
NAMES = {392: 'Japan', 156: 'China', 842: 'USA', 490: 'Taiwan', 276: 'Germany', 702: 'Singapore', 634: 'Qatar',
         124: 'Canada', 826: 'United Kingdom', 56: 'Belgium', 643: 'Russia', 804: 'Ukraine', 251: 'France',
         704: 'Viet Nam', 699: 'India', 344: 'Hong Kong', 458: 'Malaysia', 203: 'Czechia'}
SHORT = {281111: 'HF', 370790: 'Resist', 392099: 'PI film', 811292: 'Ga/Ge metal', 282560: 'Ge oxide',
         381800: 'Si wafer', 280461: 'Si', 281290: 'Halides', 282619: 'Fluorides', 280429: 'Rare gases'}
Y0, Y1 = '2015-01-01', '2025-12-01'
SUB = [('2015-01-01', '2018-12-01'), ('2019-01-01', '2022-12-01'), ('2023-01-01', '2025-12-01')]
GROUPS = ['Japan', 'China', 'USA']

df = pd.read_csv(f'{W}/korea_imports_long.csv', parse_dates=['period'])
df = df[(df.period >= Y0) & (df.period <= Y1) & df.cmdCode.isin(list(SHORT))]
part = df[df.partnerCode != 0]
world = df[df.partnerCode == 0]
name = lambda p: NAMES.get(int(p), str(int(p)))


def origin_shares(d):
    v = d.groupby('partnerCode').primaryValue.sum()
    return (v / v.sum()).sort_values(ascending=False)


OUT = dict(period=[Y0[:7], Y1[:7]], months=int(part.period.nunique()), codes=int(part.cmdCode.nunique()),
           total_usd=float(part.primaryValue.sum()), world_rows_usd=float(world.primaryValue.sum()))

# 1. shares of the import value
s = origin_shares(part)
OUT['share'] = {name(p): float(x) for p, x in s.items() if x >= 0.01}
OUT['share_other'] = float(1 - sum(OUT['share'].values()))
OUT['share_japan_china'] = float(s.get(392, 0) + s.get(156, 0))
OUT['share_japan_china_by_period'] = {}
OUT['share_by_period'] = {}
for a, b in SUB:
    sp = origin_shares(part[(part.period >= a) & (part.period <= b)])
    key = f'{a[:4]}-{b[:4]}'
    OUT['share_by_period'][key] = {g: float(sp.get(c, 0)) for g, c in (('Japan', 392), ('China', 156), ('USA', 842))}
    OUT['share_japan_china_by_period'][key] = float(sp.get(392, 0) + sp.get(156, 0))
sw = origin_shares(part[part.cmdCode != 381800])
OUT['share_japan_china_without_si_wafer'] = float(sw.get(392, 0) + sw.get(156, 0))

# 2. the largest origin of each input
top = {}
for c, g in part.groupby('cmdCode'):
    sc = origin_shares(g)
    top[SHORT[int(c)]] = dict(origin=name(sc.index[0]), share=float(sc.iloc[0]), usd=float(g.primaryValue.sum()))
OUT['largest_origin_by_input'] = top
OUT['inputs_led'] = pd.Series([v['origin'] for v in top.values()]).value_counts().to_dict()

# 3. origin groups of Section 5.1 (from the archived stream panel)
E = pd.read_csv(f'{W}/stream_events.csv', parse_dates=['period'])
grp = {}
for o in GROUPS:
    e = E[E.origin == o]
    grp[o] = dict(streams=int(e.groupby(['code', 'partner']).ngroups), onsets=int((e.event == 1).sum()),
                  onset_months=int(e[e.event == 1].period.nunique()), share=OUT['share'].get(o, 0.0))
OUT['groups'] = grp
OUT['panel'] = dict(streams=int(E.groupby(['code', 'partner']).ngroups), origins=int(E.origin.nunique()),
                    onsets=int((E.event == 1).sum()), active_stream_months=int(E.active.sum()))

# 4. check against the stream shares used for the system structure (app_v07_main.json)
stored = json.load(open(f'{W}/app_v07_main.json'))['shares']
inv = {v: k for k, v in NAMES.items()}
tot_code = part.groupby('cmdCode').primaryValue.sum()
diff = {}
for sid, v in stored.items():
    code, o = sid.split('_', 1)
    x = part[(part.cmdCode == int(code)) & (part.partnerCode == inv[o])].primaryValue.sum() / tot_code[int(code)]
    diff[sid] = float(x - v)
OUT['check_stream_shares_max_abs_diff'] = max(abs(d) for d in diff.values())

json.dump(OUT, open(f'{W}/app_v09_shares.json', 'w'), indent=1)
print(f"{OUT['period'][0]} to {OUT['period'][1]}: {OUT['months']} months, {OUT['codes']} inputs, "
      f"US${OUT['total_usd'] / 1e9:.1f} billion (World rows US${OUT['world_rows_usd'] / 1e9:.1f} billion)")
print('shares of the import value:', {k: round(100 * v, 1) for k, v in OUT['share'].items()},
      f"other {100 * OUT['share_other']:.1f}")
print(f"Japan and China together: {100 * OUT['share_japan_china']:.1f}%; by period",
      {k: round(100 * v, 1) for k, v in OUT['share_japan_china_by_period'].items()},
      f"; without Si wafer {100 * OUT['share_japan_china_without_si_wafer']:.1f}%")
print('by period:', {k: {g: round(100 * x, 1) for g, x in v.items()} for k, v in OUT['share_by_period'].items()})
print('largest origin:', {k: (v['origin'], round(100 * v['share'])) for k, v in top.items()}, OUT['inputs_led'])
for o, g in grp.items():
    print(f"{o}: {g['streams']} streams, {g['onsets']} onsets in {g['onset_months']} months, "
          f"{100 * g['share']:.0f}% of the import value")
print('panel:', OUT['panel'])
print(f"stream shares vs app_v07_main.json: max abs diff {OUT['check_stream_shares_max_abs_diff']:.2e}")
