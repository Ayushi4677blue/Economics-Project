import sys, re, glob, os
import numpy as np, pandas as pd, networkx as nx
from scipy import stats

raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

mf = []
for f in sorted(glob.glob(f'{raw}/mf/MF*.csv')):
    v = int(re.search(r'MF(\d+)', os.path.basename(f)).group(1))
    m = pd.read_csv(f, header=None, names=['everTakeUp']); m['adjmatrix_key'] = range(1, len(m) + 1); m['village'] = v
    mf.append(m)
mf_df = pd.concat(mf, ignore_index=True)
bss = sorted(mf_df.village.unique())
print('MF villages:', len(bss), 'rows:', len(mf_df), 'adoption: %.4f' % mf_df.everTakeUp.mean())

hh = pd.read_stata(f'{raw}/household_characteristics.dta', convert_categoricals=False)
master = hh[hh.village.isin(bss)].merge(mf_df, on=['village', 'adjmatrix_key'], how='inner')
print('master_base:', master.shape, 'adoption: %.4f' % master.everTakeUp.mean())

networks = {}
for v in bss:
    A = pd.read_csv(f'{raw}/adj_allVillageRelationships_HH_vilno_{v}.csv', header=None).values
    G = nx.from_numpy_array(A); G.remove_edges_from(nx.selfloop_edges(G)); networks[v] = G
print('networks:', len(networks))

rows = []
for v, G in networks.items():
    deg = dict(G.degree()); cl = nx.clustering(G)
    for n in G.nodes():
        rows.append(dict(village=v, adjmatrix_key=n + 1, degree=deg[n], clustering=cl[n]))
net_df = pd.DataFrame(rows)

master = master.merge(net_df, on=['village', 'adjmatrix_key'], how='inner')
for c in ('electricity', 'latrine'):
    master[c] = master[c].replace({-999: np.nan, -888: np.nan})
master['asset_index'] = master.room_no + master.bed_no + (master.electricity == 1).astype(float) + (master.latrine == 1).astype(float)
master['is_sc_st'] = master.castesubcaste.isin(['SCHEDULE CASTE', 'SCHEDULE TRIBE']).astype(float)
master['is_obc'] = (master.castesubcaste == 'OBC').astype(float)
print('master_full:', master.shape)

adopt = master.set_index(['village', 'adjmatrix_key']).everTakeUp.to_dict()
leadr = master.set_index(['village', 'adjmatrix_key']).leader.to_dict()
res = []
for v, G in networks.items():
    leaders = [n for n in G.nodes() if leadr.get((v, n + 1), 0) == 1]
    visited = {l: 0 for l in leaders}; q = list(leaders)
    while q:
        c = q.pop(0)
        for nb in G.neighbors(c):
            if nb not in visited: visited[nb] = visited[c] + 1; q.append(nb)
    for n in G.nodes():
        nbrs = list(G.neighbors(n))
        xs = [adopt.get((v, m + 1), np.nan) for m in nbrs]; xs = [x for x in xs if not np.isnan(x)]
        d = visited.get(n, np.inf)
        info = 3.0 if d == 0 else (0.0 if np.isinf(d) else 1.0 / d)
        res.append(dict(village=v, adjmatrix_key=n + 1, nbr_adopt_rate=np.mean(xs) if xs else np.nan,
                        info_continuous=info, dist_to_leader=999 if np.isinf(d) else d))
master = master.merge(pd.DataFrame(res), on=['village', 'adjmatrix_key'], how='left')

asset = master.set_index(['village', 'adjmatrix_key']).asset_index.to_dict()
iv = []
for v, G in networks.items():
    for n in G.nodes():
        n1 = set(G.neighbors(n)); n2 = set()
        for a in n1: n2.update(G.neighbors(a))
        n2.discard(n); n2 -= n1
        xs = [asset.get((v, m + 1), np.nan) for m in n2]; xs = [x for x in xs if not np.isnan(x)]
        iv.append(dict(village=v, adjmatrix_key=n + 1, z_asset_2nd=np.mean(xs) if xs else np.nan, n_2nd_order=len(n2)))
iv = pd.DataFrame(iv)
master_iv = master.merge(iv, on=['village', 'adjmatrix_key'], how='left')
sub = master_iv[['asset_index', 'z_asset_2nd']].dropna()
print('homophily r(asset, 2nd-order asset) = %.3f' % stats.pearsonr(sub.asset_index, sub.z_asset_2nd)[0])
master_iv.to_csv(f'{out}/checkpoint_4_master_iv.csv', index=False)
print('saved', master_iv.shape)
