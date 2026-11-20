# Source

- `extension_runs.py` simulation code: payoff matrices (`MATS`), the E grid (`E_VALS`), network builders (`make_het`, `make_ba`) and `prep_graph`. Produces X1, X2 and X3.
- `extension_analysis.py` summarises one results file. Run it as `python extension_analysis.py X1`, `X2` or `X3`. Slopes of cooperation on E are counted as nonzero only when the bootstrap interval excludes zero by more than 1e-12.

Both are imported or run from the working folder used in `notebooks/independent_reproduction.ipynb`.
