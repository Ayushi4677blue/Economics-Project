Run in order, in Colab.

1. microfin_main.ipynb: builds the household data, network statistics and instruments, runs the regressions, Moran's I and the bootstrap. Writes the checkpoint CSVs and results.
2. microfin_final_checks.ipynb: robustness checks. Needs checkpoint_4_master_iv.csv from the first notebook.

Both mount Google Drive and expect a folder called microfinance. Raw survey files go in microfinance/mf_data and the adjacency matrices in microfinance/networks.

The wild-cluster bootstrap is not seeded, so its confidence interval can move in the third decimal between runs.
