# results

Saved outputs for the energy-exports project (renewable and non-renewable energy use and export performance).

**Main estimates**
- `table1_headline.csv`, `table1_large.csv`: pooled (TWFE) and Mean Group estimates for the 18- and 30-country panels
- `table1_18countries_wcb.csv`, `table_wild_bootstrap.csv`, `table_fwer_adjusted.csv`: wild cluster bootstrap and multiple-testing adjusted p-values
- `table_interacted_twfe.csv`, `table_sample_splits.csv`, `table_spec_curve.csv`: interactions, sample splits, 48-specification curve

**Diagnostics**
- `table_cd_large.csv`: cross-sectional dependence test
- `table_cips.csv`, `cips_reference_results.csv`, `population_cips_results.csv`: panel unit root tests
- `table_delta_test.csv`, `table_delta_loo_*.csv`: slope homogeneity test
- `westerlund_test_summary.txt`, `westerlund_continuity_diagnostic.csv`: cointegration test
- `table_equivalence*.csv`: equivalence tests

**Dynamic and robust estimators**
- `table4_dynamic_large.csv`, `dynamic_renewable.csv`: dynamic panel ARDL estimates (MG-ARDL, PMG, DFE)
- `ccemg_csardl_comparison.csv`, `csardl_flagged_countries.csv`: CCEMG and CS-ARDL estimates and countries flagged

**Simulations**
- `hausman_grid.*`, `hausman_mc*`: size of the Hausman test (Mean Group vs PMG)

**Figures:** `fig_*.png`

Panel data files (`energy_exports_panel*.csv`) are included. Some inputs come from live World Bank data, so results can shift slightly when rerun.
