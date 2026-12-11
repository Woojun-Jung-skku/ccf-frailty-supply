#!/bin/bash
# Mirror statistics (paper S v2.3, S15): monthly exports to Korea (partner 410) reported by China (156), Japan (392) and
# the United States (842) for the ten HS6 inputs, from the UN Comtrade public preview API. The preview API takes one
# period per call but several reporters, so each call asks for all three reporters of one month.
# China's monthly records with partner detail start in January 2016 and, at retrieval (11 December 2026), ended in
# December 2024, so China is requested for 2016-2024 only.
ROOT=${PAPER_S_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=$ROOT/data_raw/comtrade_mirror
mkdir -p "$OUT"
CODES="281111,370790,392099,811292,282560,381800,280461,281290,282619,280429"
for y in $(seq 2014 2025); do
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    p="${y}${m}"
    f="$OUT/p${p}.json"
    if [ -s "$f" ] && grep -q '"data"' "$f"; then continue; fi
    R="392,842"
    if [ "$y" -ge 2016 ] && [ "$y" -le 2024 ] && [ ! -s "$OUT/r156_${p}.json" ]; then R="156,392,842"; fi
    for attempt in 1 2 3 4 5 6; do
      code=$(curl -sS --max-time 90 -w "%{http_code}" "https://comtradeapi.un.org/public/v1/preview/C/M/HS?reporterCode=${R}&period=${p}&partnerCode=410&cmdCode=${CODES}&flowCode=X" -o "$f.tmp")
      if [ "$code" = "200" ] && grep -q '"data"' "$f.tmp" 2>/dev/null; then mv "$f.tmp" "$f"; break; fi
      if [ "$code" = "429" ]; then sleep $((attempt*30)); else sleep $((attempt*5)); fi
    done
    rm -f "$f.tmp"
    echo "$p $R $(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get('count'),d.get('error'))" "$f" 2>/dev/null)"
    sleep 3
  done
done
echo DONE
