"""Publication records for the ten inputs (paper S, S9): counts of works that mention each input and each pair of
inputs in their title or abstract, from the OpenAlex API (https://openalex.org, CC0 data).

Universe: works published 2010-2025 whose primary topic lies in the OpenAlex fields Chemical Engineering (15),
Chemistry (16), Engineering (22) or Materials Science (25). Counts are taken for the whole universe and for works with
at least one author in Japan, China or the United States, the three origin groups of the paper. For each input the
number of works by author country is also recorded (the top 25 countries).

Output: work/app/app_v09_openalex.json (query strings, counts, retrieval date). Re-running the script repeats the
queries; OpenAlex updates its index continuously, so counts can drift slightly between retrievals.
Usage: python3 scripts/fetch_openalex.py [--refresh]
"""
import os as _os
SP_ROOT = _os.environ.get('PAPER_S_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, time, itertools, datetime, urllib.parse, urllib.request

W = f'{SP_ROOT}/work/app'
OUT = f'{W}/app_v09_openalex.json'
API = 'https://api.openalex.org/works'
UA = 'paper-S-replication/1.0 (research script)'
API_KEY = _os.environ.get('OPENALEX_API_KEY')          # optional; the queries also run without a key

# search terms (title and abstract) for the ten HS six-digit inputs of the panel
TERMS = {
    280429: 'neon OR krypton OR xenon OR helium',
    280461: 'polysilicon OR "polycrystalline silicon" OR "high-purity silicon" OR "electronic-grade silicon"',
    281111: '"hydrogen fluoride" OR "hydrofluoric acid"',
    281290: '"nitrogen trifluoride" OR NF3 OR "sulfur hexafluoride" OR SF6',
    282560: '"germanium oxide" OR "germanium dioxide" OR GeO2',
    282619: '"tungsten hexafluoride" OR WF6',
    370790: 'photoresist OR photoresists',
    381800: '"silicon wafer" OR "silicon wafers"',
    392099: '"fluorinated polyimide" OR "polyimide film" OR "polyimide films" OR "colorless polyimide"',
    811292: 'gallium OR germanium OR indium',
}
UNIVERSE = 'primary_topic.field.id:15|16|22|25,publication_year:2010-2025'
SCOPES = {'all': '', 'JP': ',authorships.countries:jp', 'CN': ',authorships.countries:cn', 'US': ',authorships.countries:us'}


def get(params, tries=6):
    if API_KEY:
        params = dict(params, api_key=API_KEY)
    url = API + '?' + urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as e:                       # rate limit or transient error: back off and retry
            wait = 2.0 * (k + 1)
            print(f'  retry {k + 1} after {wait:.0f}s: {e}', file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f'failed: {url}')


def count(filt):
    d = get({'filter': filt, 'per_page': 1, 'select': 'id'})
    time.sleep(1.05)                                  # keyless limit for boolean searches: one per second
    return int(d['meta']['count'])


def main():
    old = json.load(open(OUT)) if (_os.path.exists(OUT) and '--refresh' not in sys.argv) else None
    if old is not None:
        print(f'{OUT} exists; pass --refresh to query again')
        return
    codes = sorted(TERMS)
    res = dict(universe_filter=UNIVERSE, terms={str(c): TERMS[c] for c in codes}, scopes=SCOPES,
               retrieved=str(datetime.date.today()), N={}, single={}, pair={}, countries={})
    for s, extra in SCOPES.items():
        res['N'][s] = count(UNIVERSE + extra)
        res['single'][s] = {}
        for c in codes:
            res['single'][s][str(c)] = count(f'title_and_abstract.search:({TERMS[c]}),{UNIVERSE}{extra}')
        res['pair'][s] = {}
        for a, b in itertools.combinations(codes, 2):
            res['pair'][s][f'{a}|{b}'] = count(f'title_and_abstract.search:({TERMS[a]}) AND ({TERMS[b]}),{UNIVERSE}{extra}')
        print(f'scope {s}: N {res["N"][s]:,}; singles {res["single"][s]}')
    for c in codes:
        d = get({'filter': f'title_and_abstract.search:({TERMS[c]}),{UNIVERSE}', 'group_by': 'authorships.countries',
                 'per_page': 25})
        time.sleep(1.05)
        res['countries'][str(c)] = {g['key'].rsplit('/', 1)[-1]: int(g['count']) for g in d['group_by'][:25]}
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
