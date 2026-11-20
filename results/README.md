# results

## JSON
- `results_wild_cluster_bootstrap.json`: wild cluster bootstrap for the LPM neighbour coefficient. The bootstrap p-value is below 0.001.
- `results_final_checks.json`: robustness set. Table of five specifications (the probit column holds raw coefficients, not marginal effects), probit marginal effect (`fe_only_probit_mfx`), cluster-robust first stage, alternative information proxies, leave-one-village-out range.
- `results_43village_robustness.json`: main LPM on all 49 villages vs the 43-village subset, with the excluded villages.
- `results_iv_diagnostics.json`: IV estimate and diagnostics. `first_stage_f` (162.3) is the non-robust F. The cluster-robust F is 18.45 (see `results_final_checks.json`). `hansen_j` is unavailable because the model is just-identified.
- `results_coefficient_path.json`: neighbour coefficient as controls are added. `spec_5_bcdjk_struct` is a benchmark of 0.

## CSV
- `moran_results.csv`: Moran's I by village for adoption, assets and SC/ST status, with permutation p-values.
- `residual_moran_results.csv`: Moran's I of the regression residuals by village.

## Figures (`figures/`)
- `fig_morans_i.png`: three panels of Moran's I across villages (adoption, assets, SC/ST status).
- `fig_coefficient_path.png`: neighbour coefficient across specifications.
