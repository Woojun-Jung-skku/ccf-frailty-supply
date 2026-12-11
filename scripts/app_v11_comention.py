"""Paper S v2.3 (Supplementary S14): how well co-mention in publication records reflects shared upstream supply, and how
much the technology clusters depend on the search.

 1. Known shared upstream supply of the ten inputs, from the production chains (USGS Mineral Commodity Summaries):
    fluorspar -> hydrogen fluoride (281111) -> nitrogen trifluoride and other halides (281290) and tungsten hexafluoride
    and other fluorides (282619); germanium refining -> germanium oxides (282560) and germanium and gallium metal
    (811292); polysilicon (280461) -> silicon wafers (381800); rare gases (280429), photoresists (370790) and polyimide
    film (392099) have no upstream in common with the other inputs. This grouping is compared with the clusters of
    S9 by the adjusted Rand index, and model F is refitted with it as the cluster labelling.
 2. The clusters are recomputed from the counts of three variants of the search (fetch_openalex_v11.py): narrow terms,
    works that also mention semiconductors, and works published in 2015-2025; the same rule as in S9 (association
    strength on a log scale floored at zero, average linkage, number of clusters by the silhouette, 3 to 6).
    For each variant: the clusters, the adjusted Rand index against the S9 clusters and against the known grouping, and
    model F refitted with the variant's clusters (omega, likelihood ratio against the origin structure).
Output: work/app/app_v11_comention.json
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, itertools, time
sys.path.insert(0, f'{SP_ROOT}/scripts')
import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import app_v10_fusion as F

t0 = time.time()
W = F.W
P0 = json.load(open(f'{W}/app_v09_openalex.json'))
P1 = json.load(open(f'{W}/app_v11_openalex.json'))
CODES = sorted(int(c) for c in P0['terms'])
SHORT = {280429: 'Rare gases', 280461: 'Silicon', 281111: 'HF', 281290: 'NF3 etc.', 282560: 'Ge oxides',
         282619: 'WF6 etc.', 370790: 'Photoresists', 381800: 'Wafers', 392099: 'Film (FPI)', 811292: 'Ga/Ge/In'}
KNOWN = {281111: 1, 281290: 1, 282619: 1, 282560: 2, 811292: 2, 280461: 3, 381800: 3, 280429: 4, 370790: 5, 392099: 6}


def clusters(N, single, pair):
    m = len(CODES); S = np.zeros((m, m))
    for a, b in itertools.combinations(CODES, 2):
        na, nb, nab = single[str(a)], single[str(b)], pair[f'{a}|{b}']
        A = nab * N / (na * nb) if na * nb > 0 else 0.0
        v = max(np.log(A), 0.0) if A > 0 else 0.0
        i, j = CODES.index(a), CODES.index(b); S[i, j] = S[j, i] = v
    S = S / S.max()
    D = 1 - S; np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method='average')
    best = None
    for k in range(3, 7):
        lab = fcluster(Z, k, criterion='maxclust')
        sil = []
        for i in range(m):
            same = [j for j in range(m) if lab[j] == lab[i] and j != i]
            if not same:
                sil.append(0.0); continue
            a_ = D[i, same].mean()
            b_ = min(D[i, [j for j in range(m) if lab[j] == c]].mean() for c in set(lab) if c != lab[i])
            sil.append((b_ - a_) / max(a_, b_))
        s = float(np.mean(sil))
        if best is None or s > best[0] + 1e-12:
            best = (s, k, lab)
    s, k, lab = best
    return {c: int(l) for c, l in zip(CODES, lab)}, k, s


def ari(l1, l2):
    """adjusted Rand index of two labellings of CODES"""
    a = [l1[c] for c in CODES]; b = [l2[c] for c in CODES]
    n = len(a)
    from collections import Counter
    comb = lambda x: x * (x - 1) / 2
    nij = Counter(zip(a, b)); ai = Counter(a); bj = Counter(b)
    sij = sum(comb(v) for v in nij.values()); sa = sum(comb(v) for v in ai.values()); sb = sum(comb(v) for v in bj.values())
    exp = sa * sb / comb(n); mx = (sa + sb) / 2
    return float((sij - exp) / (mx - exp)) if mx != exp else 1.0


def members(lab):
    return [[SHORT[c] for c in CODES if lab[c] == k] for k in sorted(set(lab.values()))]


def fit_F(lab):
    D = F.pack_all(F.XOBS, lab)
    i_omega, _ = F.layout(False); j = i_omega[F.multi[0]]
    r1 = F.fit(D, fixed={j: 1.0})
    rF = F.fit(D, starts=[dict(omega0=v) for v in (0.1, 0.5, 0.9)] + [r1.x])
    lr = float(2 * (r1.fun - rF.fun))
    return dict(omega_hat=float(rF.x[j]), lr=lr, p_boundary=float(0.5 * stats.chi2.sf(max(lr, 0.0), 1)),
                nll=float(rF.fun), ac_hat={o: F.ac_of(rF.x, o) for o in F.multi})


S9 = {int(c): int(l) for c, l in F.PUB['clusters']['assoc']['clusters'].items()}
lab0, k0, s0 = clusters(P0['N']['all'], P0['single']['all'], P0['pair']['all'])
assert lab0 == S9 or ari(lab0, S9) == 1.0, (lab0, S9)
OUT = dict(known=dict(labels={str(c): l for c, l in KNOWN.items()}, members=members(KNOWN), ari_vs_s9=ari(KNOWN, S9)),
           s9=dict(labels={str(c): l for c, l in S9.items()}, members=members(S9)), variants={})
OUT['known']['model_F'] = fit_F(KNOWN)
print(f"known grouping {members(KNOWN)}; ARI vs S9 {OUT['known']['ari_vs_s9']:.3f}; model F {OUT['known']['model_F']}  ({time.time() - t0:.0f}s)", flush=True)
OUT['s9']['model_F'] = fit_F(S9)
print(f"S9 clusters: model F {OUT['s9']['model_F']}", flush=True)
for name, v in P1['variants'].items():
    lab, k, s = clusters(v['N'], v['single'], v['pair'])
    d = dict(n_clusters=k, silhouette=s, labels={str(c): l for c, l in lab.items()}, members=members(lab),
             ari_vs_s9=ari(lab, S9), ari_vs_known=ari(lab, KNOWN),
             ge_pair_together=bool(lab[282560] == lab[811292]),
             fluorine_chain_together=bool(lab[281111] == lab[281290] == lab[282619]),
             N=v['N'], singles=v['single'])
    d['model_F'] = fit_F(lab) if d['ari_vs_s9'] < 1.0 else OUT['s9']['model_F']
    OUT['variants'][name] = d
    print(f"[{name}] k {k} silhouette {s:.3f}: {members(lab)}; ARI vs S9 {d['ari_vs_s9']:.3f} vs known {d['ari_vs_known']:.3f}; "
          f"Ge pair {d['ge_pair_together']} fluorine chain {d['fluorine_chain_together']}; model F omega {d['model_F']['omega_hat']:.2f} "
          f"LR {d['model_F']['lr']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
OUT['retrieved'] = P1['retrieved']
OUT['elapsed_s'] = time.time() - t0
json.dump(OUT, open(f'{W}/app_v11_comention.json', 'w'), indent=1, default=float)
print('done', round(OUT['elapsed_s']), 's')
