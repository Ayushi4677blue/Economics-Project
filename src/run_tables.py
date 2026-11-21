import os, sys, json
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats as sps
from linearmodels.panel import PanelOLS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
B_P = int(os.environ.get('B_P', 9999))
B_CI = int(os.environ.get('B_CI', 999))
N_GRID = int(os.environ.get('N_GRID', 41))

panel = pd.read_csv(os.path.join(HERE, 'data', 'energy_exports_panel_large.csv'))
DEP = 'ln_exp_gdp'
FULL = panel[(panel.year >= 2000) & (panel.year <= 2023)]
PAPER = panel[(panel.year >= 2000) & (panel.year <= 2020)]

def twfe(df, xv):
    d = df.set_index(['iso3', 'year'])
    m = PanelOLS(d[DEP], d[xv], entity_effects=True, time_effects=True)
    return m.fit(cov_type='clustered', cluster_entity=True), m.fit(cov_type='kernel', kernel='bartlett')

def mean_group(df, xv, min_obs=15):
    rows = []
    for iso, g in df.dropna(subset=[DEP] + xv).groupby('iso3'):
        if len(g) < min_obs: continue
        X = sm.add_constant(pd.concat([g[xv], pd.Series(np.arange(len(g)), index=g.index, name='trend')], axis=1))
        rows.append({'iso3': iso, **sm.OLS(g[DEP], X).fit().params[xv].to_dict()})
    sl = pd.DataFrame(rows).set_index('iso3')
    se = sl.std() / np.sqrt(len(sl)); t = sl.mean() / se
    return sl, pd.DataFrame({'coef': sl.mean(), 'se': se, 'p': 2 * (1 - sps.norm.cdf(abs(t)))})

REG_X = ['ln_re_pc', 'ln_nre_pc', 'ln_gdp_pc', 'ln_pop', 'goveff']
SAVED = {
    'TWFE 2000-2020': (0.0052, 0.8954, 0.8330, 0.2511, 0.1193),
    'TWFE 2000-2023': (0.0022, 0.9590, 0.9164, 0.2823, 0.0598),
    'MG 2000-2020': (-0.1615, 0.1921, None, 0.0006, 0.9980),
    'MG 2000-2023': (-0.1771, 0.2612, None, -0.0084, 0.9727)}
def reproduction_check():
    rows = []
    for lab, df in [('2000-2020', PAPER), ('2000-2023', FULL)]:
        c, k = twfe(df, REG_X); _, mg = mean_group(df, REG_X)
        rows.append((f'TWFE {lab}', c.params['ln_re_pc'], c.pvalues['ln_re_pc'], k.pvalues['ln_re_pc'],
                     c.params['ln_nre_pc'], c.pvalues['ln_nre_pc'], c.nobs))
        rows.append((f'MG {lab}', mg.loc['ln_re_pc', 'coef'], mg.loc['ln_re_pc', 'p'], None,
                     mg.loc['ln_nre_pc', 'coef'], mg.loc['ln_nre_pc', 'p'], None))
    rep = []
    for name, re_c, re_pc, re_pk, nre_c, nre_pc, n in rows:
        s = SAVED[name]
        rep.append({'spec': name, 'RE coef': re_c, 'RE coef (saved)': s[0], 'RE p(clu)': re_pc, 'RE p(clu) saved': s[1],
                    'RE p(DK)': re_pk, 'RE p(DK) saved': s[2], 'NRE coef': nre_c, 'NRE coef (saved)': s[3],
                    'NRE p(clu)': nre_pc, 'NRE p(clu) saved': s[4], 'N obs': n})
    rep = pd.DataFrame(rep)
    rep.round(4).to_csv(os.path.join(OUT, 'reproduction_check_table1.csv'), index=False)
    print('=== Reproduction check vs notebook Table 1 (rebuilt | saved) ===')
    print(rep.round(4).to_string(index=False))

def _demean(d, cols, tol=1e-10, it=100):
    d = d.copy()
    for _ in range(it):
        before = d[cols].values.copy()
        d[cols] = d[cols] - d.groupby('iso3')[cols].transform('mean')
        d[cols] = d[cols] - d.groupby('year')[cols].transform('mean')
        if np.max(np.abs(d[cols].values - before)) < tol: break
    return d

class WCB:
    def __init__(self, df, xv):
        cols = [DEP] + xv
        d = df.dropna(subset=cols).sort_values(['iso3', 'year']).reset_index(drop=True)
        dd = _demean(d, cols)
        self.y, self.X, self.xv = dd[DEP].values, dd[xv].values, xv
        _, self.starts, self.cid = np.unique(d.iso3.values, return_index=True, return_inverse=True)
        self.G = len(self.starts)

    def fit(self, y, X):
        XtXi = np.linalg.inv(X.T @ X); b = XtXi @ (X.T @ y); u = y - X @ b
        S = np.add.reduceat(X * u[:, None], self.starts, axis=0)
        V = XtXi @ (S.T @ S) @ XtXi * (self.G / (self.G - 1))
        return b, np.sqrt(np.diag(V)), u

    def pvalue(self, var, B, seed=0):
        rng = np.random.default_rng(seed); j = self.xv.index(var)
        b, se, _ = self.fit(self.y, self.X); t_hat = b[j] / se[j]
        Xr = np.delete(self.X, j, axis=1); br = np.linalg.lstsq(Xr, self.y, rcond=None)[0]
        ur, yf = self.y - Xr @ br, Xr @ br
        tb = np.empty(B)
        for i in range(B):
            w = rng.choice([-1.0, 1.0], size=self.G)[self.cid]
            bs, ses, _ = self.fit(yf + ur * w, self.X); tb[i] = bs[j] / ses[j]
        return float(np.mean(np.abs(tb) >= abs(t_hat)))

    def ci(self, var, B, seed=3, n_grid=41, span=5.0, level=0.95):
        rng = np.random.default_rng(seed); j = self.xv.index(var)
        b, se, _ = self.fit(self.y, self.X)
        grid = np.linspace(b[j] - span * se[j], b[j] + span * se[j], n_grid)
        Xr = np.delete(self.X, j, axis=1); keep = []
        for b0 in grid:
            y0 = self.y - b0 * self.X[:, j]
            br = np.linalg.lstsq(Xr, y0, rcond=None)[0]; ur, yf = y0 - Xr @ br, Xr @ br
            t_obs = (b[j] - b0) / se[j]; tb = np.empty(B)
            for i in range(B):
                w = rng.choice([-1.0, 1.0], size=self.G)[self.cid]
                bs, ses, _ = self.fit(yf + ur * w + b0 * self.X[:, j], self.X); tb[i] = (bs[j] - b0) / ses[j]
            if np.mean(np.abs(tb) >= abs(t_obs)) >= 1 - level: keep.append(b0)
        edge = (not keep) or min(keep) == grid[0] or max(keep) == grid[-1]
        return (min(keep), max(keep), edge) if keep else (np.nan, np.nan, True)

SPECS = [
    ('A. Baseline 2000-2023 (with ln pop)', FULL, REG_X),
    ('B. Baseline 2000-2020 (with ln pop)', PAPER, REG_X),
    ('C. Headline 2000-2023 (pop dropped)', FULL, ['ln_re_pc', 'ln_nre_pc', 'ln_gdp_pc', 'goveff']),
]
def three_se_table(specs=SPECS):
    if os.environ.get('QUICK'): specs = specs[:1]
    recs = []
    for name, df, xv in specs:
        d = df.set_index(['iso3', 'year'])
        m = PanelOLS(d[DEP], d[xv], entity_effects=True, time_effects=True)
        clu = m.fit(cov_type='clustered', cluster_entity=True)
        dk = m.fit(cov_type='kernel', kernel='bartlett')
        cc, dc = clu.conf_int(), dk.conf_int()
        w = WCB(df, xv)
        for v in xv:
            lo, hi, edge = w.ci(v, B_CI, n_grid=N_GRID)
            recs.append({'spec': name, 'var': v, 'N': int(clu.nobs), 'G': w.G, 'coef': clu.params[v],
                         'se_clu': clu.std_errors[v], 'p_clu': clu.pvalues[v], 'ci_clu_lo': cc.loc[v, 'lower'], 'ci_clu_hi': cc.loc[v, 'upper'],
                         'se_dk': dk.std_errors[v], 'p_dk': dk.pvalues[v], 'ci_dk_lo': dc.loc[v, 'lower'], 'ci_dk_hi': dc.loc[v, 'upper'],
                         'p_wcb': w.pvalue(v, B_P), 'ci_wcb_lo': lo, 'ci_wcb_hi': hi, 'wcb_ci_hits_grid_edge': edge})
            print(name, v, f"coef={clu.params[v]:+.4f} p_clu={clu.pvalues[v]:.4f} p_dk={dk.pvalues[v]:.4f} "
                  f"p_wcb={recs[-1]['p_wcb']:.4f} wcbCI=[{lo:+.3f},{hi:+.3f}]{' EDGE' if edge else ''}", flush=True)
    tab = pd.DataFrame(recs)
    tab.to_csv(os.path.join(OUT, 'table_three_se.csv'), index=False)
    json.dump({'B_P': B_P, 'B_CI': B_CI, 'N_GRID': N_GRID}, open(os.path.join(OUT, 'table_three_se_settings.json'), 'w'))
    print('saved results/table_three_se.csv')

if __name__ == '__main__':
    reproduction_check()
    three_se_table()
