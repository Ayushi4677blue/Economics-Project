# Financial access and bank branch diffusion

Predicting bank branch presence and access gaps across about 596,000 Indian
villages and towns, using SHRUG data. The project also looks at how branch
access spreads over space.

Methods: logistic regression and gradient-boosted trees (XGBoost) for
bank-presence prediction, with district-grouped (GroupKFold) spatial
cross-validation so nearby places never sit in both train and test; Moran's I
permutation tests for spatial clustering; logit and linear-probability models
with state fixed effects and clustered standard errors for the distance-to-town
gradient; SHAP for feature attribution.

Folders
- notebooks: Colab notebooks that run the analysis end to end
- results: saved outputs

Data is not included. SHRUG files have to be downloaded from the SHRUG site and
placed where the first notebook cells expect them.

Run notebooks top to bottom. Unseeded bootstraps will shift slightly between runs.
