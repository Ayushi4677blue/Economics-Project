import os, sys, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, 'results')
from hausman_mc import one_rep, summarise

R = int(os.environ.get('R', 500))
NS, TS = [20, 30, 50], [25, 50, 100]

if __name__ == '__main__':
    t0 = time.time(); allreps, rows = [], []
    log = open(os.path.join(OUT, 'hausman_grid.txt'), 'w')
    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
    P(f'Hausman MG-vs-PMG test, null true by construction, nominal 5%. {R} replications per cell '
      f'(simulation s.e. about {100 * (0.25 * 0.75 / R) ** .5:.1f} points at a 25% rejection rate).')
    P('factor | N  | T   | reject  [95% band]      | failed | undefined | non-PSD | MG bias (x3) | MG z-test size | PMG z-test size')
    with Pool(os.cpu_count()) as pool:
        for factor, T, N in itertools.product([True, False], TS, NS):
            reps = pd.DataFrame(pool.map(one_rep, [(N, T, 2000 + s, factor) for s in range(R)], chunksize=10))
            allreps.append(reps); a = summarise(reps)
            rows.append({'factor': factor, 'N': N, 'T': T, **a})
            P(f"{'on ' if factor else 'off'}    | {N:2d} | {T:3d} | {a['rejection_rate']:6.1%} [{a['ci95_lo']:.1%}, {a['ci95_hi']:.1%}] | "
              f"{a['failed']:6d} | {a['undefined_stat']:9d} | {a['nonpsd']:7d} | {a['mg_bias_x3']:+12.3f} | {a['mg_ztest_size']:14.1%} | {a['pmg_ztest_size']:.1%}"
              f"   ({time.time() - t0:.0f}s)")
    pd.concat(allreps).to_csv(os.path.join(OUT, 'hausman_grid_reps.csv'), index=False)
    g = pd.DataFrame(rows); g.round(4).to_csv(os.path.join(OUT, 'hausman_grid.csv'), index=False)
    for f in (True, False):
        P(f"\nRejection rate, common factor {'ON' if f else 'OFF'} (rows N, columns T):")
        P(g[g.factor == f].pivot(index='N', columns='T', values='rejection_rate').map(lambda v: f'{v:.1%}').to_string())
    b = pd.concat(allreps); b = b[(b.N == 30) & (b['T'] == 25) & b.factor & (b.seed < 2100)]
    P(f'\nBaseline check: first 100 seeds of N=30, T=25, factor on -> {int((b.p < 0.05).sum())}/100 rejections')
