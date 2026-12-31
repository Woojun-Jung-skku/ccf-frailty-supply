# A common-cause frailty model and importance decomposition for supply-system reliability

Code, assembled data panel, replication-level results and figures for

> Sungjin Jeon and Woojun Jung (equal contribution). *A common-cause frailty model and importance decomposition for supply-system reliability.* Manuscript for *Reliability Engineering & System Safety*.

The paper adds a shared gamma frailty per common-cause group and period to a gamma–Poisson model of the individual supply streams (the item model of Section 2.1). Two sources of information enter the case study: monthly trade records (UN Comtrade) show when streams were interrupted, and publication records (OpenAlex) define, before the fit, which streams may share a cause. Everything the paper reports in Sections 4 and 5, its seven figures and the supplementary material S2, S3 and S5–S15 can be regenerated from this repository.

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | Numerical core (`ccfmodel.py`: closed forms, quadrature, reliability polynomial and the importance decomposition; `ccffit2.py`: stacked marginal likelihoods in JAX); theory checks for Tables S1–S2 (`verify_theory.py`, `verify_importance.py`); simulation studies (`studyC.py`, Section 4 and Table 3; `studyE.py`, mechanism study of S3; `studyD.py`, a monitoring study that is not part of the final paper but is read by `make_tokens.py`) with their summaries (`analyze_sims.py`, `make_tokens.py`); the case study (`fetch_comtrade.sh`, `app_build.py`, `app_events.py` build the panel; `app_model2.py` is the binary-onset frailty model with the calendar covariate; `app_v07_calendar.py`, `app_v07_main.py`, `app_v07_bootstrap.py`, `app_v07_priors.py` are the analyses of Sections 5.1–5.5 and S5–S7; `app_v08_detection.py` and `app_v08_power.py` are the checks of S8: variants of the detection rule, the onset rate by calendar year and the power of the boundary test in the case-study design; `fetch_openalex.py` retrieves the publication counts and `app_v09_publications.py` is the analysis of the technology clusters of Sections 5.1 and 5.3–5.5 and S9; `app_v09_shares.py` computes the import-value shares of Sections 1 and 5.1; `app_v10_fusion.py` fits model F, which fuses the trade records and the technology clusters in one likelihood, and computes the range over its origin share (Sections 3.4 and 5.3–5.4, S10); `sysprob.py` computes every system probability, exactly given the frailties and by randomised quasi-Monte Carlo over them (Section 3.5, S11); `app_lik.py` is the exact likelihood of the binary-onset model for gamma, inverse Gaussian, lognormal and positive stable frailties; `app_v11_sensitivity.py` computes the profile-likelihood interval of the probability, the variants of the structure function and the decision rules over Θ for moving a stream (S11); `app_v12_dual.py` compares moving a stream with adding a second source to it, applies the decision rules to both, repeats the comparison for the other structures of Table 5 and counts the co-onsets across origins by technology cluster (Sections 5.1 and 5.4, Fig. 7b, S9, S11); `app_v11_calendar.py` and `app_v11_families.py` fit the other calendar terms and the other frailty families (S12); `app_v11_coverage.py` is the coverage simulation of the range procedure (Section 4, S13); `fetch_openalex_v11.py` and `app_v11_comention.py` repeat the publication counts with other queries, fields and periods and compare the clusters with a feedstock grouping (S14); `fetch_comtrade_mirror.sh` and `app_v11_mirror.py` compare the onsets with those in the exporters' own records (S15); `app_v11_checks.py` checks statements of S10, S11 and S15 (convergence of the case fits, standard errors on the model F range, the decision grid against the full computation, the probability at the dispersion estimated from the exporters' records); `tokens_v07.py` writes the numbers quoted in the text); figures (`figstyle.py` style module, `fig1_framework.py`, `fig4_workflow.py`, `figs_v2.py`, `figs_v3.py`, `figs_v07.py`). |
| `work/app/` | `stream_events.csv`: the assembled stream-month panel (35 streams × 132 months: activity, onset indicator, net weight, trailing share); `onset_classification.csv`: supply- or demand-side classification of the 272 onsets; `app_v07_*.json/csv`: results of the case study (fits, profile curves, diagnostics, system outputs, bootstrap, class of priors); `app_v08_detection.json` and `app_v08_variants.csv`: fits and system outputs under the variants of the detection rule and the onset indicators of each variant; `app_v08_power.jsonl` and `app_v08_power.json`: one record per simulated panel of the power check and its summary; `app_v09_openalex.json`: the publication counts retrieved from OpenAlex on 10 December 2026 (works that name each input and each pair of inputs, with the query strings); `app_v09_publications.json`: results of S9 (relatedness of the inputs, weighted pair statistics, fits and system ranges under the technology-cluster structures); `app_v09_shares.json`: import-value shares by origin, 2015–2025; `app_v10_fusion.json`: results of S10 (fits of model F, boundary bootstrap, profile of the origin share ω and the range over ω, with the cosine clusters as a sensitivity analysis); `app_v11_sensitivity.json`, `app_v11_calendar.json`, `app_v11_families.json`, `app_v11_coverage.json` (with one record per simulated panel in `app_v11_coverage.jsonl`), `app_v11_openalex.json` (the variant counts retrieved on 11 December 2026), `app_v11_comention.json` and `app_v11_mirror.json`: results of S11–S15; `app_v11_checks.json`: the checks of S10, S11 and S15; `app_v12_dual.json`: the effects of moving a stream and of adding a second source, the decision rules and the co-onsets across origins (Fig. 7b, S9, S11, Table S15); `mirror_events.csv`: the onsets derived from the exporters' records, stream by month, beside the import-side onsets. Raw UN Comtrade records are not redistributed; `scripts/fetch_comtrade.sh` and `scripts/fetch_comtrade_mirror.sh` retrieve them from the public API into `data_raw/comtrade/` and `data_raw/comtrade_mirror/`. |
| `work/studyC/`, `work/studyE/`, `work/studyD/` | One JSON-lines record per replication of the simulation studies (Study C: 2,880 fits of each model). |
| `work/` | `tokens.json`, `tokens_v07.json`: every number and table that the manuscript quotes, as produced by the scripts; `verify_theory.json`, `verify_importance.json`: Tables S1–S2; `studyC_joint_true_rates.csv`: the true joint-loss rates used in Fig. 5c. |
| `figures/` | Figs. 1–7 as submitted (PNG at 600 dpi and PDF, drawn at 180 mm). |

## Reproducing the results

Python 3.11 or later; the figures use the Liberation Sans font (Arial metrics). All scripts resolve their paths from their own location, so run them from any directory; set `PAPER_S_ROOT` to point elsewhere.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy, scipy, pandas, jax, matplotlib, pillow
```

**Theory checks (Tables S1–S2).**

```bash
python3 scripts/verify_theory.py           # -> work/verify_theory.json
python3 scripts/verify_importance.py       # -> work/verify_importance.json
```

**Simulation studies (Section 4, Table 3, Fig. 5; S3).** Each study runs in independent workers that append one record per replication; the archived records are in `work/study*/`.

```bash
python3 scripts/studyC.py 0 1 60           # worker 0 of 1, 60 replications per cell
python3 scripts/studyE.py 0 1 60
python3 scripts/analyze_sims.py            # summaries -> work/tab*_full.csv, sims_summary.json
python3 scripts/make_tokens.py             # -> work/tokens.json (Table 3, S3 and the numbers in Section 4)
```

**Case study (Section 5, Tables 4–5, Figs. 6–7; S5–S15).** The analysis scripts below reproduce every number of Section 5, and their archived results are in `work/app/`. The bootstrap, the class of priors and `tokens_v07.py` run from the archived panel and results. `app_v07_calendar.py`, `app_v07_main.py` and `app_v09_shares.py` also read the import table `work/app/korea_imports_long.csv` (value and net weight by input, origin and month), which is not redistributed; the first line below retrieves the records from the UN Comtrade public API and rebuilds it. A retrieval on 10 December 2026 rebuilt `work/app/stream_events.csv` byte for byte. `app_v08_detection.py` rebuilds the variant panels from the same table when it is present and otherwise reads the archived onset indicators in `work/app/app_v08_variants.csv`. OpenAlex updates its index continuously, so `fetch_openalex.py` can return slightly different counts; `app_v09_publications.py` reads the archived counts. On two cores, the bootstrap takes about an hour, the power check and the fused model about forty minutes each, the coverage simulation and the publication analysis about fifteen minutes each, the analyses of S11 about ten minutes, and each of the other analyses under four minutes. The retrieval of the exporters' records takes about forty-five minutes, because the public API limits the rate of calls.

```bash
bash scripts/fetch_comtrade.sh && python3 scripts/app_build.py && python3 scripts/app_events.py   # retrieve the UN Comtrade records; rebuild the import table and the panel
python3 scripts/app_v07_calendar.py        # calendar covariate variants, supply/demand classification (S5, Table S4)
python3 scripts/app_v07_main.py            # main model: fits, profile intervals, diagnostics, system outputs (Sections 5.2-5.5)
python3 scripts/app_v07_bootstrap.py 1000 50   # margin bootstrap, 1,000 replicates, grid check of the corners in the first 50 (S6, Table S5)
python3 scripts/app_v07_priors.py          # class of priors (S7, Table S6)
python3 scripts/tokens_v07.py              # -> work/tokens_v07.json
python3 scripts/app_v08_detection.py       # variants of the detection rule, onset rate by year (S8, Table S7)
python3 scripts/app_v08_power.py sim 2 200 101   # power check, one worker; the script lists the archived runs
python3 scripts/app_v08_power.py summary   # pair-rule information and rejection rates (S8, Table S8)
python3 scripts/app_v09_shares.py          # import-value shares by origin (Sections 1 and 5.1)
python3 scripts/fetch_openalex.py          # publication counts from the OpenAlex API (optional; archived in work/app/)
python3 scripts/app_v09_publications.py    # technology clusters, weighted pair statistics, cluster fits (Sections 5.3-5.5, S9)
python3 scripts/app_v10_fusion.py 500      # model F: fits, boundary bootstrap of 500 panels, range over omega (Sections 3.4, 5.3-5.4, S10)
python3 scripts/app_v11_sensitivity.py     # profile interval of the probability, threshold and k, decision rules for a move (S11, Table S14)
python3 scripts/app_v11_calendar.py        # other calendar terms (S12, Table S16)
python3 scripts/app_v11_families.py        # other frailty families (S12, Table S17)
python3 scripts/app_v11_coverage.py 200 4  # coverage of the range procedure, 200 panels per scenario, 4 workers (Section 4, S13, Table S18)
python3 scripts/fetch_openalex_v11.py      # variant publication counts (optional; archived in work/app/)
python3 scripts/app_v11_comention.py       # feedstock grouping and query, field and period variants (S14, Table S19)
bash scripts/fetch_comtrade_mirror.sh && python3 scripts/app_v11_mirror.py   # exporters' records and their onsets (S15, Table S20)
python3 scripts/app_v11_checks.py         # checks quoted in S10, S11 and S15 (about 30 s)
python3 scripts/app_v12_dual.py            # moving a stream and adding a second source, co-onsets across origins (Section 5.4, Fig. 7b, S9, S11, Table S15; about 5 minutes)
```

**Figures.** The scripts write to `work/figs_v2/`; with the archived results they reproduce the files in `figures/`. The figures were drawn with Matplotlib 3.11.2 (Python 3.13, installed with pip as above). A fresh installation with that version gives the same PNG files pixel by pixel; the PDF files can differ in the creation date, in the embedded font subsets (which depend on the version of fontTools) and in the rounding of coordinates (below 0.0001 pt). Other builds of Matplotlib can shift text and marks by a few pixels at 600 dpi.

```bash
python3 scripts/fig1_framework.py          # Fig. 1 (concept)
python3 scripts/figs_v2.py 3 2             # Fig. 2 (fig3_ccf) and Fig. 3 (fig2_system)
python3 scripts/fig4_workflow.py           # Fig. 4 (research framework)
python3 scripts/figs_v3.py 5               # Fig. 5 (identification)
python3 scripts/figs_v07.py 6 7            # Fig. 6 (case study) and Fig. 7 (system outputs)
```

## Notes

- Seeds are fixed in the scripts (`np.random.default_rng(...)`). Since v2.3 of the paper, system probabilities come from `sysprob.py`: exact given the frailties, with the frailties integrated at eight scramblings of 2^14 Sobol points (standard error below 0.001 percentage points at the reported points). The result keys named `mc` keep their working name and hold these values; before v2.3 they held Monte Carlo estimates over 400,000 simulated months.
- The quadrature for the frailty integral (S1) is `ccffit2.eta_logw` (fixed grid in log η) and `ccfmodel.eta_nodes` (generalised Gauss–Laguerre nodes for the closed forms).
- File names of the figure scripts keep their working names: `fig3_ccf` is Fig. 2 of the paper and `fig2_system` is Fig. 3.
- The calendar covariate of the paper (the indicator of the month that contains Lunar New Year’s Day, Section 5.1 and S5) keeps its working name `holiday` in the code and in the keys of the archived result files.

## Licence

MIT (see `LICENSE`). If you use this code or these results, please cite the paper and this repository (see `CITATION.cff`).
