import sys, json, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm
from linearmodels.iv import IV2SLS
warnings.filterwarnings('ignore')
d = pd.read_csv(f'{sys.argv[1]}/regression_sample.csv')
v43 = set(pd.read_stata(sys.argv[2], convert_categoricals=False).village.astype(int))
s = d[d.village.isin(v43)].copy()
CTRL = 'info_z + leader + degree_z + clustering_z + asset_z + is_sc_st + is_obc'
cl = lambda f, x: smf.ols(f, data=x).fit(cov_type='cluster', cov_kwds={'groups': x.village})
out = dict(N=len(s), villages=int(s.village.nunique()), excluded=sorted(set(d.village.astype(int)) - v43))
m0 = smf.probit('everTakeUp ~ nbr_adopt_rate + C(village)', data=s).fit(disp=False)
out['probit_mfx_FE_only'] = float(m0.get_margeff().summary_frame().loc['nbr_adopt_rate', 'dy/dx'])
a = cl(f'everTakeUp ~ nbr_adopt_rate + leader + degree_z + clustering_z + asset_z + is_sc_st + is_obc + C(village)', s)
b = cl(f'everTakeUp ~ nbr_adopt_rate + {CTRL} + C(village)', s)
out['lpm_noinfo'] = [float(a.params['nbr_adopt_rate']), float(a.bse['nbr_adopt_rate'])]
out['lpm_main'] = [float(b.params['nbr_adopt_rate']), float(b.bse['nbr_adopt_rate'])]
vd = pd.get_dummies(s.village, prefix='vil', drop_first=True).astype(float); dd = pd.concat([s.reset_index(drop=True), vd.reset_index(drop=True)], axis=1)
ex = ['info_z','leader','degree_z','clustering_z','asset_z','is_sc_st','is_obc'] + list(vd.columns)
iv = IV2SLS(dd.everTakeUp, sm.add_constant(dd[ex]), dd[['nbr_adopt_rate']], dd[['z_asset_2nd_z']]).fit(cov_type='clustered', clusters=dd.village)
out['iv'] = [float(iv.params['nbr_adopt_rate']), float(iv.std_errors['nbr_adopt_rate'])]
fs = cl(f'nbr_adopt_rate ~ z_asset_2nd_z + {CTRL} + C(village)', s)
out['first_stage_cluster_F'] = float((fs.params['z_asset_2nd_z'] / fs.bse['z_asset_2nd_z']) ** 2)
out['adoption_rate'] = float(s.everTakeUp.mean())
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[3], 'w'), indent=1)
