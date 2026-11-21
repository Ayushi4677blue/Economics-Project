import os, sys, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, 'results')
import run_tables as rt
from linearmodels.panel import PanelOLS

R = int(os.environ.get('R', 1000))
B = int(os.environ.get('B', 399))
RHO_GRID = [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]
FACTOR_SHARE = 0.3
TEST = ['ln_nre_pc', 'ln_re_pc']
SPECS = {name[0]: (name, df, xv) for name, df, xv in rt.SPECS if name[0] in 'AC'}

def ar1(rng, n_series, n_t, rho):
    e = np.empty((n_series, n_t)); e[:, 0] = rng.normal(size=n_series)
    s = np.sqrt(1 - rho ** 2) if rho < 1 else 1.0
    for t in range(1, n_t): e[:, t] = rho * e[:, t-1] + s * rng.normal(size=n_series)
    return e

def resid_stats(d, u):
    ac = []
    for _, g in d.groupby('iso3'):
        e = u[g.index.values]; ok = np.diff(g.year.values) == 1
        ac.append((e[1:][ok] @ e[:-1][ok]) / (e[:-1][ok] @ e[:-1][ok]))
    W = pd.DataFrame({'i': d.iso3.values, 't': d.year.values, 'u': u}).pivot(index='t', columns='i', values='u').dropna(axis=1)
    ev = np.linalg.eigvalsh(np.cov(W.values.T))
    return float(np.mean(ac)), float(ev[-1] / ev.sum())

class Design:
    def __init__(self, key):
        self.name, df, self.xv = SPECS[key]
        self.d = df.dropna(subset=[rt.DEP] + self.xv).sort_values(['iso3', 'year']).reset_index(drop=True)
        self.w = rt.WCB(df, self.xv)
        _, _, u = self.w.fit(self.w.y, self.w.X)
        iso = self.d.iso3.unique(); self.N = len(iso)
        self.ci = pd.Categorical(self.d.iso3, categories=iso).codes
        y0 = int(self.d.year.min()); self.ti = (self.d.year - y0).values; self.nT = int(self.d.year.max()) - y0 + 1
        self.sigma = np.array([u[self.ci == c].std() for c in range(self.N)])
        self.real_ac, self.real_pc1 = resid_stats(self.d, u)
        self.Xi = self.d.set_index(['iso3', 'year'])[self.xv]

    def errors(self, rng, rho, fs):
        e = ar1(rng, self.N, self.nT, rho)
        if rho == 1: e = e / e.std(axis=1, keepdims=True)
        if fs > 0:
            f = ar1(rng, 1, self.nT, rho)[0]
            if rho == 1: f = f / f.std()
            lam = rng.normal(size=self.N); lam = lam / np.sqrt(np.mean(lam ** 2))
            e = np.sqrt(1 - fs) * e + np.sqrt(fs) * lam[:, None] * f[None, :]
        return (self.sigma[:, None] * e)[self.ci, self.ti]

_D = {}
def one(args):
    key, rho, fs, seed = args
    if key not in _D: _D[key] = Design(key)
    D = _D[key]; rng = np.random.default_rng(seed)
    y = D.errors(rng, rho, fs)
    m = PanelOLS(pd.Series(y, index=D.Xi.index, name='y'), D.Xi, entity_effects=True, time_effects=True)
    clu = m.fit(cov_type='clustered', cluster_entity=True); dk = m.fit(cov_type='kernel', kernel='bartlett')
    w = D.w; y_keep = w.y
    w.y = rt._demean(pd.DataFrame({'iso3': D.d.iso3.values, 'year': D.d.year.values, 'y': y}), ['y'])['y'].values
    out = []
    for v in TEST:
        out += [clu.pvalues[v], dk.pvalues[v], w.pvalue(v, B, seed=seed)]
    _, _, u = w.fit(w.y, w.X); w.y = y_keep
    return out + list(resid_stats(D.d, u))

if __name__ == '__main__':
    log = open(os.path.join(OUT, 'size_wild_bootstrap.txt'), 'w')
    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    rows = []
    P(f'Null rejection rates at a nominal 5% level. {R} replications per row (simulation s.e. about '
      f'{100 * (0.05 * 0.95 / R) ** .5:.1f} points at 5%), {B} bootstrap draws per replication.')
    with Pool(os.cpu_count()) as pool:
        for k_i, key in enumerate(SPECS):
            D = Design(key)
            P(f'\n===== {D.name}: {len(D.d)} obs, {D.N} countries =====')
            P(f'[REAL DATA] TWFE residuals: mean lag-1 autocorrelation {D.real_ac:.3f}, first-PC variance share {D.real_pc1:.2f}')
            P('  errors                 |      fossil: clustered / Driscoll-Kraay / wild bootstrap |   renewable: clustered / Driscoll-Kraay / wild bootstrap | sim autocorr | sim PC1 share')
            designs = [(rho, 0.0) for rho in RHO_GRID] + [(0.8, FACTOR_SHARE), (0.9, FACTOR_SHARE)]
            for j, (rho, fs) in enumerate(designs):
                r = np.array(pool.map(one, [(key, rho, fs, 10_000_000 * (k_i + 1) + 100_000 * j + s) for s in range(R)], chunksize=25))
                rej = (r[:, :6] < 0.05).mean(0)
                lab = ('iid' if rho == 0 else 'random walk' if rho == 1 else f'AR(1) rho={rho}') + (f' + factor {fs:.0%}' if fs else '')
                rows.append({'spec': D.name, 'errors': lab, 'rho': rho, 'factor_share': fs, 'reps': R, 'boot_draws': B,
                             'fossil_clustered': rej[0], 'fossil_driscoll_kraay': rej[1], 'fossil_wild_bootstrap': rej[2],
                             'renewable_clustered': rej[3], 'renewable_driscoll_kraay': rej[4], 'renewable_wild_bootstrap': rej[5],
                             'sim_resid_autocorr': r[:, 6].mean(), 'real_resid_autocorr': D.real_ac,
                             'sim_pc1_share': r[:, 7].mean(), 'sim_pc1_share_q975': np.quantile(r[:, 7], .975), 'real_pc1_share': D.real_pc1})
                P(f'  {lab:22s} | {rej[0]:20.1%} / {rej[1]:14.1%} / {rej[2]:14.1%} | {rej[3]:22.1%} / {rej[4]:14.1%} / {rej[5]:14.1%} |'
                  f' {r[:, 6].mean():12.3f} | {r[:, 7].mean():.2f} (97.5th pct {np.quantile(r[:, 7], .975):.2f})')
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, 'size_wild_bootstrap.csv'), index=False)
    P('\nsaved results/size_wild_bootstrap.csv')
