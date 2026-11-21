# results

Saved outputs for the energy-exports project. Panel input files are not included; they can be rebuilt with `src/build_panel.py`.

## heterogeneity

18-country panel.

| File | Contents |
|---|---|
| `table1_headline.csv` | Headline pooled and Mean Group estimates |
| `fig_country_slopes_18.png` | Country-level slopes for the 18 countries |

## large_n

30-country panel, 2000-2023.

| File | Contents |
|---|---|
| `table1_large.csv` | Main estimates on the 30-country panel |
| `table1_18countries_wcb.csv` | 18-country estimates with wild cluster bootstrap |
| `table_wild_bootstrap.csv` | Wild cluster bootstrap p-values |
| `table_fwer_adjusted.csv` | Family-wise error adjusted p-values |
| `table_interacted_twfe.csv` | Fixed effects with interactions |
| `table_sample_splits.csv` | Estimates across sample splits |
| `table_spec_curve.csv`, `fig_spec_curve.png` | Specification curve over 48 specifications |
| `fig_permutation.png` | Permutation check |
| `table_cd_large.csv` | Cross-sectional dependence test |
| `table_cips.csv` | CIPS panel unit root test |
| `table4_dynamic_large.csv` | System GMM dynamic estimates |
| `table_delta_test.csv` | Slope homogeneity test |
| `table_delta_loo_2000_2020.csv`, `table_delta_loo_2000_2023.csv` | Slope homogeneity test leaving one country out, by window |
| `table_equivalence.csv`, `table_equivalence_headline.csv` | Equivalence tests |
| `fig_country_slopes_large.png` | Country-level slopes for the 30 countries |

## verification

Independent checks and simulations. See `notebooks/Energy_Exports_Independent_Verification.ipynb`.

| File | Contents |
|---|---|
| `hausman_grid.csv`, `hausman_grid.txt` | Hausman test size for Mean Group vs PMG over N (20, 30, 50) and T (25, 50, 100), 500 replications per cell |
| `hausman_mc.txt`, `hausman_mc_reps.csv` | Initial 100-replication run at N = 30, T = 25 |
| `westerlund_test_summary.txt`, `westerlund_continuity_diagnostic.csv` | Westerlund cointegration test results and diagnostic |
| `cips_reference_results.csv`, `population_cips_results.csv` | CIPS results from R |
| `ccemg_csardl_comparison.csv` | CCEMG and CS-ARDL comparison |
| `csardl_flagged_countries.csv` | Countries flagged in the CS-ARDL estimates |
| `dynamic_renewable.csv` | Dynamic estimates for renewables |

The size experiments for wild bootstrap, Driscoll-Kraay and the Pesaran-Yamagata test (`src/size_wild_bootstrap.py`, `src/size_pesaran_yamagata.py`) are reported in the verification notebook output. Their CSVs are not included.

Some results depend on live World Bank data, which is revised over time. Rerunning can shift those numbers slightly.
