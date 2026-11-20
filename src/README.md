Scripts used alongside the notebooks. They read the BCDJK files and the checkpoint CSVs the main notebook writes.

- rebuild_checkpoints.py: rebuilds the checkpoint CSVs from the raw village files
- sample43.py: builds the 43-village sample for the robustness check
- run_placebo_real.py: placebo run on the real network
- placebo_nonneighbours.py: placebo test using non-neighbours as the peer group
- verify_results.py: recomputes the headline numbers and compares them with the saved results

Run from the repo root. Paths at the top of each script point to the Drive folder; change them to your own.
