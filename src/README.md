# src

Standalone scripts. Each takes the data folder and an output path as arguments.

- `verify_results.py`: re-estimates the headline coefficients from the raw data and checks them against the expected values. Writes a JSON of checks and a household-level regression sample.
- `sample43.py`: re-estimates the main LPM on the 43-village subset and writes `results_43village_robustness.json`.
- `rebuild_checkpoints.py`: rebuilds the intermediate checkpoint CSVs (network measures, exposure, master IV table) from the raw files.
- `run_placebo_real.py`: runs the placebo test on the real data and writes the main coefficient and the placebo distribution summary to JSON.
- `placebo_nonneighbours.py`: functions for the placebo exposure, which uses non-neighbours instead of neighbours.
