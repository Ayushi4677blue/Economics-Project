import os, sys, json, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'results')
nb = json.load(open(os.path.join(HERE, 'Large_N_Extension.ipynb')))
ns = {}; exec(''.join(nb['cells'][31]['source']), ns); delta_test = ns['delta_test']

DEP, X = 'ln_exp_gdp', ['ln_re_pc', 'ln_nre_pc', 'ln_gdp_pc', 'ln_pop', 'goveff']
panel = pd.read_csv(os.path.join(HERE, 'data', 'energy_exports_panel_large.csv'))
R = int(os.environ.get('R', 1000))
RHO_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
FACTOR_SHARE = 0.3

def window(lo, hi):
    return panel[(panel.year >= lo) & (panel.year <= hi)].dropna(subset=[DEP] + X) \
        .sort_values(['iso3', 'year']).reset_index(drop=True)

def country_resid(d, dep):
    out = []
    for _, g in d.groupby('iso3'):
        Z = np.column_stack([np.ones(len(g)), g[X].values]); y = g[dep].values
        out.append((g.year.values, y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]))
    return out

def mean_autocorr(res):
    r = []
    for yrs, e in res:
        ok = np.diff(yrs) == 1
        r.append((e[1:][ok] @ e[:-1][ok]) / (e[:-1][ok] @ e[:-1][ok]))
    return float(np.mean(r))

def ar1(rng, n_series, n_t, rho):
    e = np.empty((n_series, n_t)); e[:, 0] = rng.normal(size=n_series)
    s = np.sqrt(1 - rho ** 2) if rho < 1 else 1.0
    for t in range(1, n_t): e[:, t] = rho * e[:, t-1] + s * rng.normal(size=n_series)
    return e

class Design:
    def __init__(self, lo, hi):
        self.d = window(lo, hi); self.lo, self.hi = lo, hi
        self.iso = self.d.iso3.unique(); self.N = len(self.iso)
        self.ci = pd.Categorical(self.d.iso3, categories=self.iso).codes
        self.ti = (self.d.year - lo).values; self.nT = hi - lo + 1
        res = country_resid(self.d, DEP)
        self.sigma = np.array([np.sqrt(e @ e / (len(e) - 1 - len(X))) for _, e in res])
        self.rho_hat_real = mean_autocorr(res)

    def errors(self, rng, rho, factor_share=0.0):
        e = ar1(rng, self.N, self.nT, rho)
        if factor_share > 0:
            f = ar1(rng, 1, self.nT, rho)[0]; lam = rng.uniform(.5, 1.5, self.N)
            lam = lam / np.sqrt(np.mean(lam ** 2))
            e = np.sqrt(1 - factor_share) * e + np.sqrt(factor_share) * lam[:, None] * f[None, :]
        return (self.sigma[:, None] * e)[self.ci, self.ti]

_D = {}
def _design(lo, hi):
    if (lo, hi) not in _D: _D[(lo, hi)] = Design(lo, hi)
    return _D[(lo, hi)]

def one(args):
    lo, hi, rho, fs, seed = args
    D = _design(lo, hi); rng = np.random.default_rng(seed)
    d = D.d[['iso3', 'year'] + X].copy(); d['y'] = D.errors(rng, rho, fs)
    a = delta_test(d, 'y', X); b = delta_test(d, 'y', X, defactor=True)
    return (a['Delta_adj'], b['Delta_adj'], mean_autocorr(country_resid(d, 'y')))

def run(lo, hi, rho, fs, R, pool, seed0):
    r = np.array(pool.map(one, [(lo, hi, rho, fs, seed0 + s) for s in range(R)], chunksize=50))
    return r[:, 0], r[:, 1], r[:, 2]

if __name__ == '__main__':
    log = open(os.path.join(OUT, 'size_pesaran_yamagata.txt'), 'w')
    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    rows = []
    with Pool(os.cpu_count()) as pool:
        for w, (lo, hi) in enumerate([(2000, 2020), (2000, 2023)]):
            D = _design(lo, hi)
            oa = delta_test(D.d, DEP, X)['Delta_adj']; ob = delta_test(D.d, DEP, X, defactor=True)['Delta_adj']
            target = D.rho_hat_real
            P(f'\n===== {lo}-{hi}: N = {D.N}, mean T = {len(D.d) / D.N:.1f} =====')
            P(f'[OBSERVED] Delta_adj = {oa:.4f} (plain), {ob:.4f} (defactored); '
              f'mean lag-1 autocorrelation of the real country-regression residuals = {target:.3f}')
            P(f'[NULL SIMULATIONS] slopes identical in every country, {R} replications per row, nominal 5% one-sided (as in the notebook)')
            P('  rho  | reject plain | reject defact. | Delta_adj median / 99th pct / max | sims >= observed (plain, defact.) | '
              'residual autocorr: mean [2.5%, 97.5%] | real value inside?')
            match = []
            for i, rho in enumerate(RHO_GRID):
                a, b, ac = run(lo, hi, rho, 0.0, R, pool, 1_000_000 * (w + 1) + 10_000 * i)
                lo_q, hi_q = np.quantile(ac, [.025, .975]); inside = bool(lo_q <= target <= hi_q)
                if inside: match.append(rho)
                rows.append({'window': f'{lo}-{hi}', 'errors': 'iid' if rho == 0 else ('random walk' if rho == 1 else 'AR(1)'),
                             'rho': rho, 'factor_share': 0.0, 'reps': R,
                             'reject_plain': (a > 1.645).mean(), 'reject_defactored': (b > 1.645).mean(),
                             'median_Delta_adj': np.median(a), 'p99_Delta_adj': np.quantile(a, .99), 'max_Delta_adj': a.max(),
                             'observed_Delta_adj': oa, 'share_sims_ge_observed': (a >= oa).mean(),
                             'observed_Delta_adj_defactored': ob, 'share_sims_ge_observed_defactored': (b >= ob).mean(),
                             'sim_resid_autocorr_mean': ac.mean(), 'sim_resid_autocorr_q025': lo_q, 'sim_resid_autocorr_q975': hi_q,
                             'real_resid_autocorr': target, 'real_autocorr_inside_sim_range': inside})
                P(f'  {rho:4.2f} | {(a > 1.645).mean():11.1%} | {(b > 1.645).mean():13.1%} | {np.median(a):6.2f} / {np.quantile(a, .99):6.2f} / {a.max():6.2f}'
                  f'       | {(a >= oa).mean():6.1%}, {(b >= ob).mean():6.1%}               | {ac.mean():+.3f} [{lo_q:+.3f}, {hi_q:+.3f}]'
                  f'           | {"yes" if inside else "no"}')
            P(f'[CALIBRATION] error persistence consistent with the real residual autocorrelation ({target:.3f}): '
              + (f'rho in {match}' if match else 'none on this grid'))
            best = min(RHO_GRID, key=lambda r: abs([x for x in rows if x['window'] == f'{lo}-{hi}' and x['rho'] == r][0]['sim_resid_autocorr_mean'] - target))
            a, b, ac = run(lo, hi, best, FACTOR_SHARE, R, pool, 9_000_000 * (w + 1))
            rows.append({'window': f'{lo}-{hi}', 'errors': 'AR(1) + common factor', 'rho': best, 'factor_share': FACTOR_SHARE, 'reps': R,
                         'reject_plain': (a > 1.645).mean(), 'reject_defactored': (b > 1.645).mean(),
                         'median_Delta_adj': np.median(a), 'p99_Delta_adj': np.quantile(a, .99), 'max_Delta_adj': a.max(),
                         'observed_Delta_adj': oa, 'share_sims_ge_observed': (a >= oa).mean(),
                         'observed_Delta_adj_defactored': ob, 'share_sims_ge_observed_defactored': (b >= ob).mean(),
                         'sim_resid_autocorr_mean': ac.mean(), 'real_resid_autocorr': target})
            P(f'[COMMON FACTOR, {FACTOR_SHARE:.0%} of error variance, rho = {best}] reject {(a > 1.645).mean():.1%} (plain) / {(b > 1.645).mean():.1%} (defactored); '
              f'Delta_adj median {np.median(a):.2f}, 99th pct {np.quantile(a, .99):.2f}; sims >= observed: {(a >= oa).mean():.1%} (plain), {(b >= ob).mean():.1%} (defactored)')
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, 'size_pesaran_yamagata.csv'), index=False)
    P('\nsaved results/size_pesaran_yamagata.csv')
