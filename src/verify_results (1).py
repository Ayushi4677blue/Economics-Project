import sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf, statsmodels.api as sm
from linearmodels.iv import IV2SLS
warnings.filterwarnings('ignore')

M = pd.read_csv(f'{sys.argv[1]}/checkpoint_4_master_iv.csv')
std = lambda s: (s - s.mean()) / s.std()
M['info_z'] = std(M.info_continuous); M['degree_z'] = std(M.degree); M['clustering_z'] = std(M.clustering)
M['asset_z'] = std(M.asset_index); M['z_asset_2nd_z'] = std(M.z_asset_2nd)
keep = ['everTakeUp','nbr_adopt_rate','info_z','info_continuous','leader','degree_z','clustering_z','asset_z',
        'is_sc_st','is_obc','z_asset_2nd_z','village','adjmatrix_key']
d = M[keep].dropna().copy().reset_index(drop=True)
print('N =', len(d), '| villages =', d.village.nunique(), '| adoption = %.4f' % d.everTakeUp.mean())
ols = lambda f, data=d: smf.ols(f, data=data).fit(cov_type='cluster', cov_kwds={'groups': data.village})
R = {}; rows = []
def rep(name, got, exp, tol):
    ok = abs(got - exp) <= tol; rows.append((name, got, exp, ok)); R[name] = got
    print(f'  {name:<46} got {got:9.4f}   expected {exp:9.4f}   {"OK" if ok else "<<< DOES NOT REPRODUCE"}')

CTRL = 'info_z + leader + degree_z + clustering_z + asset_z + is_sc_st + is_obc'
m0 = smf.probit('everTakeUp ~ nbr_adopt_rate + C(village)', data=d).fit(disp=False)
rep('probit MFX, village FE only', m0.get_margeff().summary_frame().loc['nbr_adopt_rate', 'dy/dx'], 0.289, 0.0015)
c1 = smf.probit(f'everTakeUp ~ nbr_adopt_rate + {CTRL} + C(village)', data=d).fit(cov_type='cluster', cov_kwds={'groups': d.village}, disp=False)
rep('probit coef (all controls)', c1.params['nbr_adopt_rate'], 1.178, 0.0015)
rep('probit MFX (all controls)', c1.get_margeff().summary_frame().loc['nbr_adopt_rate', 'dy/dx'], 0.275, 0.0015)
c3 = ols('everTakeUp ~ nbr_adopt_rate + leader + degree_z + clustering_z + asset_z + is_sc_st + is_obc + C(village)')
rep('LPM no info proxy: coef', c3.params['nbr_adopt_rate'], 0.325, 0.0015); rep('LPM no info proxy: SE', c3.bse['nbr_adopt_rate'], 0.032, 0.0015)
c4 = ols(f'everTakeUp ~ nbr_adopt_rate + {CTRL} + C(village)')
rep('LPM main: coef', c4.params['nbr_adopt_rate'], 0.324, 0.0015); rep('LPM main: SE', c4.bse['nbr_adopt_rate'], 0.032, 0.0015)
rep('LPM main: cluster t', c4.params['nbr_adopt_rate'] / c4.bse['nbr_adopt_rate'], 10.351, 0.01)

vd = pd.get_dummies(d.village, prefix='vil', drop_first=True).astype(float); dd = pd.concat([d, vd], axis=1)
exog = ['info_z','leader','degree_z','clustering_z','asset_z','is_sc_st','is_obc'] + list(vd.columns)
iv = IV2SLS(dd.everTakeUp, sm.add_constant(dd[exog]), dd[['nbr_adopt_rate']], dd[['z_asset_2nd_z']]).fit(cov_type='clustered', clusters=dd.village)
rep('IV2SLS coef', float(iv.params['nbr_adopt_rate']), 0.624, 0.0015); rep('IV2SLS SE', float(iv.std_errors['nbr_adopt_rate']), 0.171, 0.0015)

fs = ols(f'nbr_adopt_rate ~ z_asset_2nd_z + {CTRL} + C(village)')
b, se = fs.params['z_asset_2nd_z'], fs.bse['z_asset_2nd_z']
rep('first stage coef', b, -0.0491, 0.0005); rep('first stage clustered SE', se, 0.0114, 0.0005)
rep('first stage CLUSTER-ROBUST F (= t^2)', (b / se) ** 2, 18.45, 0.05)
fr = smf.ols(f'nbr_adopt_rate ~ {CTRL} + C(village)', data=d).fit()
fu = smf.ols(f'nbr_adopt_rate ~ z_asset_2nd_z + {CTRL} + C(village)', data=d).fit()
pF = (fu.rsquared - fr.rsquared) / ((1 - fu.rsquared) / (len(d) - fu.df_model - 1))
rep('manual NON-robust partial F', pF, 162.33, 0.05)

fv = ['nbr_adopt_rate','info_z','leader','degree_z','clustering_z','asset_z','is_sc_st','is_obc']
X = np.column_stack([np.ones(len(d)), d[fv].values.astype(float), pd.get_dummies(d.village, drop_first=True).values.astype(float)])
y = d.everTakeUp.values.astype(float); cl = d.village.values; uc = np.unique(cl); code = np.searchsorted(uc, cl)
bread = np.linalg.inv(X.T @ X); P = bread @ X.T
def tse(u):
    S = np.zeros((len(uc), X.shape[1])); np.add.at(S, code, X * u[:, None])
    return np.sqrt(((S @ bread[1]) ** 2).sum())
beta = P @ y; u = y - X @ beta; t_obs = beta[1] / tse(u); np.random.seed(42); tb = []
for _ in range(999):
    w = np.array([np.random.choice([-1.0, 1.0]) for _ in uc]); yb = X @ beta + u * w[code]
    bb = P @ yb; tb.append((bb[1] - beta[1]) / tse(yb - X @ bb))
tb = np.array(tb); q = np.percentile(np.abs(tb), 95); se_obs = beta[1] / t_obs
rep('wild bootstrap: coef', beta[1], 0.3243, 0.0005); rep('wild bootstrap: cluster t', t_obs, 10.3510, 0.005)
rep('wild bootstrap: CI lower', beta[1] - q * se_obs, 0.2596, 0.002); rep('wild bootstrap: CI upper', beta[1] + q * se_obs, 0.3891, 0.002)
R['wild_bootstrap_p'] = float(np.mean(np.abs(tb) >= abs(t_obs))); print('  wild bootstrap p =', R['wild_bootstrap_p'])

vr = d.groupby('village').everTakeUp.mean().sort_values(); b6 = list(vr.index[:6]); s = d[~d.village.isin(b6)]
m6 = ols(f'everTakeUp ~ nbr_adopt_rate + {CTRL} + C(village)', s)
print('  six lowest-adoption villages:', [int(v) for v in b6])
rep('drop six lowest: coef', m6.params['nbr_adopt_rate'], 0.316, 0.0015); rep('drop six lowest: N', m6.nobs, 8711, 0)
loo = [smf.ols(f'everTakeUp ~ nbr_adopt_rate + {CTRL} + C(village)', data=d[d.village != v]).fit().params['nbr_adopt_rate'] for v in sorted(d.village.unique())]
rep('drop-one-village min', min(loo), 0.3130, 0.0005); rep('drop-one-village max', max(loo), 0.3348, 0.0005)
print(f'\n{sum(not r[3] for r in rows)} of {len(rows)} checks did NOT reproduce')
json.dump(dict(results=R, checks=[dict(name=n, got=float(g), expected=float(e), reproduced=bool(o)) for n, g, e, o in rows]), open(sys.argv[2], 'w'), indent=2)
d.to_csv(sys.argv[1] + '/regression_sample.csv', index=False)
