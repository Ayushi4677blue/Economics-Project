Outputs of the notebooks. Rerunning them overwrites these files.

JSON
- results_coefficient_path.json: neighbour-adoption coefficient across five specifications. spec_5_bcdjk_struct is a benchmark value of 0, not an estimate.
- results_wild_cluster_bootstrap.json: wild-cluster bootstrap for the main LPM, 999 draws, 49 clusters. The bootstrap p-value is below 0.001, the smallest the number of draws can show.
- results_43village_robustness.json: main coefficient on all 49 villages and on the 43-village subset.
- results_iv_diagnostics.json: IV diagnostics. first_stage_f (162.3) is the non-robust F. The cluster-robust F is 18.45, in results_coefficient_path.json and results_final_checks.json, and is the one to cite. Both are above the Stock-Yogo threshold of 16.38.
- results_final_checks.json: table of five specifications, alternative information proxies and leave-one-village-out range.

CSV
- moran_results.csv: Moran's I by village for adoption, asset index and SC/ST status (blank where a village has no such data)
- residual_moran_results.csv: Moran's I of regression residuals by village

figures
- fig_morans_i.png: distribution of Moran's I across villages
- fig_coefficient_path.png: coefficient across specifications, with the benchmark
