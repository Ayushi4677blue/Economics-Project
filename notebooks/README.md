# notebooks

- `Energy_Exports_Heterogeneity.ipynb`: 18-country panel. Needs the governance workbook upload (cell 7). Writes the panel, `table1_headline.csv` and the country-slopes figure.
- `Large_N_Extension.ipynb`: 30-country panel and the full set of estimators and tests. Needs the governance workbook upload. Checkpoints are saved to Google Drive so a disconnect does not restart the run.
- `Energy_Exports_Independent_Verification.ipynb`: scripts pasted into cells that rebuild the panel and re-run the main results, plus Hausman simulations, Blomquist-Westerlund and Pesaran-Yamagata checks, and R cointegration tests (Westerlund, CIPS). Needs the original `Large_N_Extension.ipynb` uploaded in cell 14.

The three notebooks run independently. All are saved with their outputs. Some cells download live World Bank data, so interaction results using the manufactured and high-tech shares can move in the third or fourth decimal between runs.
