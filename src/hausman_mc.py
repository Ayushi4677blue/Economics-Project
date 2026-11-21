import os, sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from dynpanel import mg_ardl, pmg, hausman, build_ardl_frame, _num_hessian

THETA = np.array([0.5, -0.3, 0.8])
XV = ['x1', 'x2', 'x3']

def simulate_h0(N, T, seed=0, k=3, factor=True):
    rng = np.random.default_rng(seed); theta = THETA[:k]; recs = []
    f = np.cumsum(rng.normal(0, .3, T + 30))
    if not factor:
        f = np.zeros(T + 30)
    for i in range(N):
        lam = rng.uniform(-0.6, -0.2); gl = rng.uniform(.5, 1.5)
        x = np.column_stack([np.cumsum(rng.normal(0, .5, T + 30)) + .3 * gl * f for _ in range(k)])
        y = np.zeros(T + 30)
        for t in range(1, T + 30):
            y[t] = y[t-1] + lam * (y[t-1] - x[t] @ theta) + gl * (f[t] - f[t-1]) * .2 + rng.normal(0, .15)
        for t in range(30, T + 30):
            recs.append({'iso3': f'C{i:03d}', 'year': 2000 + t - 30, 'y': y[t],
                         **{f'x{j+1}': x[t, j] for j in range(k)}})
    return pd.DataFrame(recs)

def pmg_fast(df, dep, xvars, id_col='iso3', min_obs=15):
    d = build_ardl_frame(df, dep, xvars, id_col)
    arr = []
    for _, g in d.groupby(id_col):
        if len(g) < min_obs: continue
        arr.append((g['y_lag'].values, g[xvars].values, g['dy'].values,
                    [g[f'd_{x}'].values for x in xvars], np.ones(len(g))))
    theta0 = sm.OLS(d[dep], sm.add_constant(d[xvars])).fit().params[xvars].values

    def f(theta):
        nll = 0.0
        for ylag, Xl, dy, dX, one in arr:
            X = np.column_stack([one, ylag - Xl @ theta] + dX)
            beta = np.linalg.lstsq(X, dy, rcond=None)[0]
            resid = dy - X @ beta
            s2 = (resid @ resid) / len(dy)
            if s2 <= 0 or not np.isfinite(s2): return 1e12
            nll += 0.5 * len(dy) * np.log(s2)
        return nll

    r1 = optimize.minimize(f, theta0, method='Nelder-Mead', options={'xatol': 1e-8, 'fatol': 1e-10, 'maxiter': 20000})
    r2 = optimize.minimize(f, r1.x, method='BFGS', options={'gtol': 1e-8, 'maxiter': 2000})
    theta = r2.x if r2.fun <= r1.fun else r1.x
    return {'theta': theta, 'V': np.linalg.inv(_num_hessian(f, theta))}

def one_rep(args):
    N, T, seed, factor = args
    warnings.filterwarnings('ignore')
    rec = {'N': N, 'T': T, 'seed': seed, 'factor': bool(factor)}
    try:
        d = simulate_h0(N, T, seed=seed, factor=factor)
        rm = mg_ardl(d, 'y', XV); rp = pmg_fast(d, 'y', XV)
        h = hausman(rm['theta'], rm['V'], rp['theta'], rp['V'], XV)
        ev = np.linalg.eigvalsh(rm['V'] - rp['V'])
        mg_se = np.sqrt(np.diag(rm['V'])); pmg_se = np.sqrt(np.diag(rp['V']))
        rec.update(status='ok', H=h['H'], p=h['p'], nonpsd=bool(ev.min() < -1e-8),
                   mg_countries=rm['n_countries'],
                   **{f'mg_err_{j+1}': rm['theta'][j] - THETA[j] for j in range(3)},
                   **{f'mg_se_{j+1}': mg_se[j] for j in range(3)},
                   **{f'pmg_err_{j+1}': rp['theta'][j] - THETA[j] for j in range(3)},
                   **{f'pmg_se_{j+1}': pmg_se[j] for j in range(3)})
    except Exception as e:
        rec.update(status='failed', error=f'{type(e).__name__}: {e}'[:120])
    return rec

def summarise(reps):
    n = len(reps); ok = reps[reps.status == 'ok']
    failed = n - len(ok)
    undefined = int(ok.p.isna().sum())
    valid = ok[ok.p.notna()]
    rej = int((valid.p < 0.05).sum()); nv = len(valid)
    q = rej / nv if nv else np.nan
    se = (q * (1 - q) / nv) ** .5 if nv else np.nan
    out = {'reps': n, 'failed': failed, 'undefined_stat': undefined,
           'nonpsd': int(ok.nonpsd.sum()) if len(ok) else 0, 'valid': nv, 'rejections': rej,
           'rejection_rate': q, 'ci95_lo': q - 1.96 * se, 'ci95_hi': q + 1.96 * se,
           'rate_over_all_reps': rej / n if n else np.nan}
    if nv:
        mg_t = np.column_stack([valid[f'mg_err_{j}'] / valid[f'mg_se_{j}'] for j in (1, 2, 3)])
        pmg_t = np.column_stack([valid[f'pmg_err_{j}'] / valid[f'pmg_se_{j}'] for j in (1, 2, 3)])
        out.update({'mg_bias_x3': valid.mg_err_3.mean(), 'mg_sd_x3': valid.mg_err_3.std(),
                    'pmg_bias_x3': valid.pmg_err_3.mean(), 'pmg_sd_x3': valid.pmg_err_3.std(),
                    'mg_ztest_size': float((np.abs(mg_t) > 1.96).mean()),
                    'pmg_ztest_size': float((np.abs(pmg_t) > 1.96).mean())})
    return out

def check_fast_pmg(n_seeds=10):
    dth = dV = 0.0
    for s in range(n_seeds):
        d = simulate_h0(30, 25, seed=2000 + s)
        a, b = pmg(d, 'y', XV), pmg_fast(d, 'y', XV)
        dth = max(dth, np.abs(a['theta'] - b['theta']).max()); dV = max(dV, np.abs(a['V'] - b['V']).max())
    return dth, dV

if __name__ == '__main__':
    dth, dV = check_fast_pmg()
    print(f'pmg_fast vs dynpanel.pmg over 10 seeds: max |theta diff| = {dth:.2e}, max |V diff| = {dV:.2e}')
