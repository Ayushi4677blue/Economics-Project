# src

Scripts for the Monte Carlo and robustness work on the energy-exports panel (30 countries, 2000-2023). Each script is run on its own and writes its output to `results/`.

| Script | What it does |
|---|---|
| `hausman_mc.py` | Monte Carlo for the Hausman test comparing Mean Group and Pooled Mean Group estimates. Uses a faster PMG estimator that matches the original implementation on the test cases. Replications that fail or give an undefined or non-PSD statistic are counted and reported rather than dropped silently. |
| `run_hausman_grid.py` | Runs the Hausman Monte Carlo over a grid of N (20, 30, 50) and T (25, 50, 100), with and without a common factor. Reports rejection rates with 95% intervals. |
| `run_tables.py` | Builds the main tables: fixed effects with clustered and Driscoll-Kraay standard errors, and the wild cluster bootstrap. The bootstrap class can be imported without running the full table pipeline. |
| `mean_group_robust.py` | Robustness for the Mean Group estimates: median and trimmed-mean country slopes alongside the ordinary mean, plus a figure of the country slopes. |
| `size_pesaran_yamagata.py` | Simulates the size of the Pesaran-Yamagata slope homogeneity test when errors are persistent. |
| `size_wild_bootstrap.py` | Simulates null rejection rates of clustered, Driscoll-Kraay and wild bootstrap inference under iid, AR(1), random walk and common-factor errors. |

## Notes

- Simulation sizes are 500 replications for the Hausman grid and 1000 for the size experiments, so rejection rates carry roughly 1 to 2 points of simulation error.
- The panel is read from the file built by the data step. These scripts do not download data.
