# Financial access and bank branch diffusion

Predicting bank branch presence and access gaps across about 596,000 Indian villages and towns, using SHRUG data. The paper also looks at how branch access spreads over space.

Methods: probit and LPM with fixed effects, IV2SLS, Moran's I permutation tests, XGBoost with GroupKFold (folds grouped so nearby places never sit in both train and test).

Folders
- src: analysis scripts
- notebooks: Colab notebooks that run the analysis end to end
- results: saved outputs

Data is not included. SHRUG files have to be downloaded from the SHRUG site and placed where the first notebook cells expect them.

Run notebooks top to bottom. Unseeded bootstraps will shift slightly between runs.
