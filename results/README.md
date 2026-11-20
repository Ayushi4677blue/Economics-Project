# Results

Pickled dictionaries written by `src/extension_runs.py` and read by `src/extension_analysis.py`.

- `X1.pkl` 320 entries, one per combination of update rule, payoff comparison, cap on or off and payoff matrix. 20 seeds, 120 nodes, scale-free network.
- `X2.pkl` 120 entries. Fermi rule, summed payoffs, cap off, expected payoffs, 40 seeds, for the degree-spread levels h = 0 to 1 and a scale-free network.
- `X3.pkl` 20 entries. Fermi rule, averaged payoffs, cap on, expected payoffs, 60 seeds, compared with the 20-seed run in X1.

The 20 payoff matrices are Chicken, Stag Hunt or Prisoner's Dilemma variants. 19 have c different from zero; the c = 0 Prisoner's Dilemma is the placebo.

`figures/` holds the three figures from `notebooks/independent_reproduction.ipynb`: cooperation trajectories by game and network level, slope heatmap by matrix, and the family-level bootstrap contrasts (Bonferroni-adjusted intervals).

The controlled-network run (40,000 simulations) and the CSV tables built from it are not included. Running `independent_reproduction.ipynb` regenerates them, and its saved outputs show every table.

Load pickles with `pickle.load`. Only unpickle files from this repository.
