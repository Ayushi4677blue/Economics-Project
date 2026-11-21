import os, sys, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, 'results')
import run_tables as rt
from dynpanel import mg_ardl

VARS = {'ln_re_pc': 'Renewable energy per capita', 'ln_nre_pc': 'Fossil energy per capita'}
TRIM = 0.10

def country_slopes(df, xv, min_obs=15):
    rows = []
    for iso, g in df.dropna(subset=[rt.DEP] + xv).groupby('iso3'):
        if len(g) < min_obs: continue
        Z = sm.add_constant(pd.concat([g[xv], pd.Series(np.arange(len(g)), index=g.index, name='trend')], axis=1))
        r = sm.OLS(g[rt.DEP], Z).fit(); tcrit = stats.t.ppf(.975, r.df_resid)
        for v in VARS:
            rows.append({'iso3': iso, 'country': g.country.iloc[0], 'var': v, 'slope': r.params[v], 'se': r.bse[v],
                         'ci_lo': r.params[v] - tcrit * r.bse[v], 'ci_hi': r.params[v] + tcrit * r.bse[v], 'n_obs': len(g)})
    return pd.DataFrame(rows)

def robust_summary(x, seed=0, draws=9999):
    x = np.asarray(x, float); n = len(x); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, n, size=(draws, n))]
    tm = lambda a, axis=None: stats.trim_mean(a, TRIM, axis=axis)
    se = x.std(ddof=1) / np.sqrt(n); t = x.mean() / se
    out = {'n_countries': n, 'negative': int((x < 0).sum()), 'positive': int((x > 0).sum()), 'min': x.min(), 'max': x.max(),
           'mean': x.mean(), 'mean_se': se, 'mean_p_normal': 2 * (1 - stats.norm.cdf(abs(t))), 'mean_p_t': 2 * stats.t.sf(abs(t), n - 1)}
    for name, est, b in [('mean', x.mean(), bs.mean(1)), ('median', np.median(x), np.median(bs, 1)), ('trimmed_mean', tm(x), tm(bs, axis=1))]:
        lo, hi = np.quantile(b, [.025, .975]); out.update({name: est, f'{name}_ci_lo': lo, f'{name}_ci_hi': hi})
    return out

if __name__ == '__main__':
    log = open(os.path.join(OUT, 'mean_group_robust.txt'), 'w')
    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    rows, slopes_fig = [], None
    for lab, df in [('2000-2020', rt.PAPER), ('2000-2023', rt.FULL)]:
        sl = country_slopes(df, rt.REG_X); _, mg = rt.mean_group(df, rt.REG_X)
        if lab == '2000-2023':
            slopes_fig = sl; sl.round(4).to_csv(os.path.join(OUT, 'country_slopes_2000_2023.csv'), index=False)
        for v in VARS:
            x = sl[sl['var'] == v].slope.values
            assert abs(x.mean() - mg.loc[v, 'coef']) < 1e-10
            rows.append({'estimator': 'Mean Group (static, 5 regressors + trend)', 'window': lab, 'variable': v, **robust_summary(x)})
        d = df.dropna(subset=[rt.DEP, 'ln_re_pc', 'ln_nre_pc', 'ln_gdp_pc'])
        r = mg_ardl(d, rt.DEP, ['ln_re_pc', 'ln_nre_pc', 'ln_gdp_pc'])
        for v in VARS:
            rows.append({'estimator': 'MG-ARDL long-run', 'window': lab, 'variable': v, **robust_summary(r['slopes'][v].values)})
        if lab == '2000-2023':
            r['slopes'].round(4).to_csv(os.path.join(OUT, 'mg_ardl_country_slopes_2000_2023.csv'))
    tab = pd.DataFrame(rows); tab.round(4).to_csv(os.path.join(OUT, 'mean_group_robust.csv'), index=False)
    P(f'Country-slope summaries. Intervals: 95% percentile bootstrap over countries. Trimmed mean drops {TRIM:.0%} of countries from each tail.')
    for _, r in tab.iterrows():
        P(f"{r.estimator} | {r.window} | {r.variable}: n={r.n_countries} ({r.negative} neg / {r.positive} pos), range [{r['min']:+.2f}, {r['max']:+.2f}]\n"
          f"     mean {r['mean']:+.3f} [{r.mean_ci_lo:+.3f}, {r.mean_ci_hi:+.3f}]  (p = {r.mean_p_normal:.3f} normal, {r.mean_p_t:.3f} t with n-1 df)\n"
          f"     median {r['median']:+.3f} [{r.median_ci_lo:+.3f}, {r.median_ci_hi:+.3f}]   trimmed mean {r.trimmed_mean:+.3f} [{r.trimmed_mean_ci_lo:+.3f}, {r.trimmed_mean_ci_hi:+.3f}]")

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    DOT, POOLED, MEAN = '#2a78d6', '#0b0b0b', '#eb6834'
    three = pd.read_csv(os.path.join(OUT, 'table_three_se.csv'))
    pooled = three[three.spec.str.startswith('A.')].set_index('var')
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.2), facecolor=SURF)
    for ax, v in zip(axes, VARS):
        s = slopes_fig[slopes_fig['var'] == v].sort_values('slope').reset_index(drop=True); y = np.arange(len(s))
        ax.set_facecolor(SURF)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        ax.hlines(y, s.ci_lo, s.ci_hi, color=DOT, lw=1.4, alpha=.45, zorder=2)
        ax.scatter(s.slope, y, s=34, color=DOT, edgecolor=SURF, linewidth=1.2, zorder=3, label='Country slope, with its 95% interval')
        b = pooled.loc[v, 'coef']
        ax.axvline(b, color=POOLED, lw=1.6, ls=(0, (5, 3)), zorder=1, label='Pooled two-way fixed effects')
        ax.axvline(s.slope.mean(), color=MEAN, lw=1.6, zorder=1, label='Mean Group (average of country slopes)')
        ax.set_yticks(y); ax.set_yticklabels(s.country, fontsize=8.5, color=INK)
        ax.set_ylim(-0.8, len(s) - 0.2)
        ax.set_title(VARS[v], fontsize=12, color=INK, loc='left', pad=22, fontweight='bold')
        ax.text(0, 1.012, f'pooled {b:+.2f}   ·   country mean {s.slope.mean():+.2f}   ·   country median {s.slope.median():+.2f}',
                transform=ax.transAxes, fontsize=9, color=MUTED)
        ax.set_xlabel('Elasticity of exports/GDP with respect to energy per capita', fontsize=9, color=MUTED)
        ax.tick_params(axis='x', colors=MUTED, labelsize=8.5); ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9.5, labelcolor=INK, bbox_to_anchor=(.5, .012))
    fig.suptitle('One pooled coefficient hides 30 different country relationships', x=.012, y=.985, ha='left', va='top', fontsize=14.5, color=INK, fontweight='bold')
    fig.text(.012, .925, 'Country-by-country regressions of ln exports/GDP on energy per capita, GDP per capita, population, government effectiveness '
             'and a trend, 2000-2023. Pooled estimate: specification A.', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, .045, 1, .915), w_pad=3)
    fig.savefig(os.path.join(OUT, 'fig_country_slopes.png'), dpi=200, facecolor=SURF)
    P('\nsaved results/fig_country_slopes.png, country_slopes_2000_2023.csv, mg_ardl_country_slopes_2000_2023.csv, mean_group_robust.csv')
