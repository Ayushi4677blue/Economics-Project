# Results

Pickled dictionaries written by `src/extension_runs.py` and read by `src/extension_analysis.py`.

- `X1.pkl` 320 entries, one per combination of update rule, payoff comparison, cap on or off and payoff matrix, 20 seeds, 120 nodes, scale-free network.
- `X2.pkl` Fermi rule, summed payoffs, cap off, expected payoffs, 40 seeds, across the degree-spread levels h = 0 to 1 and scale-free.
- `X3.pkl` Fermi rule, averaged payoffs, cap on, expected payoffs, 20 seeds compared with 60 seeds.

All 20 payoff matrices are Chicken, Stag Hunt or Prisoner's Dilemma variants. 19 have c different from zero; the c = 0 Prisoner's Dilemma is the placebo.

Load with `pickle.load`. Only unpickle files from this repository.
