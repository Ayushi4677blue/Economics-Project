# Notebooks

Run order follows the order below. extensions.ipynb writes a checkpoint that mechanism.ipynb reads at the end, so run it first if you want that last analysis cell.

| Notebook | What it does |
|---|---|
| baseline | Correlated Prisoner's Dilemma on six network types. Checks the joint distribution and the bound on E, looks for a critical E, then hub occupancy, welfare, the b/c sweep and a comparison of clipping against capping. |
| extensions | Three games (c = -0.25, 0, +0.375) on scale-free and random networks, aspiration updating, welfare split into a base term and a c * E term, and a finite-size scan. |
| mechanism | Separates sampled from expected payoffs and summed from averaged comparison, repeats on random-regular networks, and scans network size. Ends with a 60-seed run of the c = 0 game. |
| followup_tests | Degree dose-response (test A) and aspiration updating with c varied only through S (test B). |
| extensions_followup2 | Cap on and off, Stag Hunt and Chicken, a first-order check of the degree channel, and a grid of 17 Chicken and Stag Hunt payoff matrices. |
| independent_reproduction | Second implementation of the large run. Loads X1, X2 and X3 from `results/`, imports the two scripts from `src/`, builds networks with controlled degree spread (H0 to H4) and runs 40,000 simulations across 20 payoff matrices. Family-level bootstrap contrasts and figures come from here. |

independent_reproduction expects `extension_runs.py`, `extension_analysis.py` and the X pickles in one working folder, as in its upload cells. Copy them from `src/` and `results/` into that folder first.
