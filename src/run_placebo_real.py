import sys, json, glob, re, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from placebo_nonneighbours import run_placebo
raw, ck, outp = sys.argv[1:4]
d = pd.read_csv(f'{ck}/regression_sample.csv'); d['hh_idx'] = d.adjmatrix_key.astype(int) - 1
adj, y = {}, {}
for v in sorted(d.village.unique()):
    A = pd.read_csv(f'{raw}/adj_allVillageRelationships_HH_vilno_{v}.csv', header=None).values.astype(float)
    A = ((A + A.T) != 0).astype(float)
    np.fill_diagonal(A, 0); adj[int(v)] = A
    y[int(v)] = pd.read_csv(f'{raw}/mf/MF{v}.csv', header=None).values.ravel().astype(float)
res = run_placebo(d, adj, y, symmetrize=False, R=200, seed=0)
dr = res.pop('placebo_draws')
json.dump(dict(main=float(res['main (neighbours only)'].params['nbr_adopt_rate']),
               nonnbr_only=float(res['placebo (non-neighbours only)'].params['nonnbr_rate']),
               both_nbr=float(res['both'].params['nbr_adopt_rate']), both_nonnbr=float(res['both'].params['nonnbr_rate']),
               matched_placebo_mean=float(dr.mean()), matched_placebo_p2_5=float(np.percentile(dr, 2.5)),
               matched_placebo_p97_5=float(np.percentile(dr, 97.5)), matched_placebo_max=float(dr.max()), R=len(dr)), open(outp, 'w'), indent=2)
