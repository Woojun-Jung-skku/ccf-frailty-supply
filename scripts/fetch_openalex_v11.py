"""Publication records for the sensitivity of the technology clusters to the search (paper S v2.3, S14).

Repeats the counts of fetch_openalex.py (whole universe only) for three variants of the search:
  narrow         the broadest terms dropped: helium (rare gases), SF6 (NF3 etc.), indium (Ga/Ge metal), and the
                 high-purity and colorless variants of silicon and polyimide film;
  semiconductor  the original terms, within works that also mention semiconductors, integrated circuits or
                 microelectronics (so that co-mention reflects closeness within semiconductor manufacturing);
  period         the original terms, works published in 2015-2025 (the period of the trade panel).
Output: work/app/app_v11_openalex.json (query strings, counts, retrieval date). OpenAlex updates its index
continuously, so counts can drift slightly between retrievals; the archived counts are the ones the paper uses.
Usage: python3 scripts/fetch_openalex_v11.py [--refresh]
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, time, itertools, datetime
sys.path.insert(0, f'{SP_ROOT}/scripts')
from fetch_openalex import TERMS, UNIVERSE, get

W = f'{SP_ROOT}/work/app'
OUT = f'{W}/app_v11_openalex.json'
NARROW = {
    280429: 'neon OR krypton OR xenon',
    280461: 'polysilicon OR "polycrystalline silicon"',
    281111: '"hydrogen fluoride" OR "hydrofluoric acid"',
    281290: '"nitrogen trifluoride" OR NF3',
    282560: '"germanium dioxide" OR GeO2',
    282619: '"tungsten hexafluoride" OR WF6',
    370790: 'photoresist OR photoresists',
    381800: '"silicon wafer" OR "silicon wafers"',
    392099: '"polyimide film" OR "polyimide films"',
    811292: 'gallium OR germanium',
}
CONTEXT = 'semiconductor OR semiconductors OR "integrated circuit" OR "integrated circuits" OR microelectronic OR microelectronics'
VARIANTS = {
    'narrow': dict(terms=NARROW, universe=UNIVERSE, context=None),
    'semiconductor': dict(terms=TERMS, universe=UNIVERSE, context=CONTEXT),
    'period': dict(terms=TERMS, universe='primary_topic.field.id:15|16|22|25,publication_year:2015-2025', context=None),
}


def count(search, universe):
    filt = (f'title_and_abstract.search:{search},' if search else '') + universe
    d = get({'filter': filt, 'per_page': 1, 'select': 'id'})
    time.sleep(1.05)
    return int(d['meta']['count'])


def expr(parts, context):
    p = [f'({x})' for x in parts]
    if context:
        p = [f'({context})'] + p
    return ' AND '.join(p) if p else ''


def main():
    if _os.path.exists(OUT) and '--refresh' not in sys.argv:
        print(f'{OUT} exists; pass --refresh to query again')
        return
    codes = sorted(TERMS)
    res = dict(retrieved=str(datetime.date.today()), variants={})
    for name, v in VARIANTS.items():
        t = v['terms']
        r = dict(universe_filter=v['universe'], context=v['context'], terms={str(c): t[c] for c in codes})
        r['N'] = count(expr([], v['context']), v['universe'])
        r['single'] = {str(c): count(expr([t[c]], v['context']), v['universe']) for c in codes}
        r['pair'] = {f'{a}|{b}': count(expr([t[a], t[b]], v['context']), v['universe'])
                     for a, b in itertools.combinations(codes, 2)}
        res['variants'][name] = r
        print(f'{name}: N {r["N"]:,}; singles {r["single"]}', flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
