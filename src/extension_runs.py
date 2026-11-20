"""Independent extension runs. Model code follows extensions_followup2_2.ipynb `run` (expected payoffs),
with extra learning rules. Fermi keeps the notebook's exact RNG call order so it can be checked against Part 4."""
import numpy as np, networkx as nx, itertools, pickle, sys, time, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
from multiprocessing import Pool

def _clean(G):
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        G = nx.convert_node_labels_to_integers(G)
    return G
def make_ba(n=120, seed=None): return _clean(nx.barabasi_albert_graph(n, m=3, seed=seed))
def make_rr(n=120, seed=None): return _clean(nx.random_regular_graph(6, n, seed=seed))
def make_het(h, n=120, seed=None):
    if h == 0: return make_rr(n=n, seed=seed)
    ba = nx.barabasi_albert_graph(n, 3, seed=seed)
    d = np.array([dd for _, dd in sorted(ba.degree())], float)
    d = np.maximum(2, np.round(6 + h*(d - 6))).astype(int)
    if d.sum() % 2: d[np.argmax(d)] += 1
    G = nx.Graph(nx.configuration_model(d.tolist(), seed=seed))
    G.remove_edges_from(nx.selfloop_edges(G))
    return _clean(G)
def prep_graph(G):
    G = nx.convert_node_labels_to_integers(G); n = G.number_of_nodes()
    e = np.array(G.edges(), dtype=int); ei, ej = e[:, 0].copy(), e[:, 1].copy()
    adj = [list(G.neighbors(i)) for i in range(n)]
    ptr = np.zeros(n + 1, dtype=int)
    for i in range(n): ptr[i + 1] = ptr[i] + len(adj[i])
    idx = np.fromiter((j for i in range(n) for j in adj[i]), dtype=int, count=int(ptr[-1]))
    deg = np.array([len(a) for a in adj], float)
    return n, ei, ej, idx, ptr, deg

GRID = np.linspace(0, 1, 11); MG = 2*GRID - 1

def run(prep, PAY, E, rule="fermi", compare="averaged", cap=True, steps=600, mu=0.01, beta=2.0,
        beta_a=5.0, q_br=0.2):
    n, ei, ej, nbr, ptr, deg = prep
    R, S, T, P = PAY[0, 0], PAY[0, 1], PAY[1, 0], PAY[1, 1]
    a0 = (R+S+T+P)/4; a1 = (R+S-T-P)/4; a2 = (R-S+T-P)/4; cc = (R-S-T+P)/4
    src = np.repeat(np.arange(n), np.diff(ptr))
    span = PAY.max() - PAY.min()
    K = span * (1.0 if compare == "averaged" else deg.mean())   # proportional-imitation normaliser (E-independent)
    A = a0                                                      # aspiration benchmark = mean matrix entry
    p = np.random.rand(n); out = np.empty(steps); degi = deg.astype(int)
    for t in range(steps):
        mi = 2*p - 1; mii, mij = mi[ei], mi[ej]
        if cap:
            lo = -(1 - np.abs(mii + mij)); hi = 1 - np.abs(mii - mij)
            Ee = np.minimum(np.maximum(E, lo), hi)
        else:
            Ee = np.full(len(ei), float(E))
        pay = (np.bincount(ei, a0+a1*mii+a2*mij+cc*Ee, n) + np.bincount(ej, a0+a1*mij+a2*mii+cc*Ee, n))
        comp = pay/deg if compare == "averaged" else pay
        if rule == "fermi":
            j = nbr[ptr[:-1] + np.random.randint(0, 1 << 30, n) % degi]
            adopt = np.random.rand(n) < 1/(1 + np.exp(-beta*(comp[j] - comp)))
            p = np.where(adopt, p[j], p)
        elif rule == "prop":           # proportional imitation (replicator-type)
            j = nbr[ptr[:-1] + np.random.randint(0, 1 << 30, n) % degi]
            adopt = np.random.rand(n) < np.clip((comp[j] - comp)/K, 0, 1)
            p = np.where(adopt, p[j], p)
        elif rule == "best":           # imitate the best neighbour if strictly better than self
            cr = np.round(comp, 9)     # exact payoff ties exist in this model; resolve them identically at every E
            order = np.lexsort((cr[nbr], src))
            bestn = nbr[order][ptr[1:] - 1]
            p = np.where(cr[bestn] > cr, p[bestn], p)
        elif rule == "br":             # myopic best response on an 11-point grid, revision prob q_br
            mj = mi[nbr]
            if cap:
                lo = -(1 - np.abs(MG[None, :] + mj[:, None])); hi = 1 - np.abs(MG[None, :] - mj[:, None])
                EeG = np.minimum(np.maximum(E, lo), hi)
            else:
                EeG = np.full((len(nbr), len(MG)), float(E))
            U = np.add.reduceat(a1*MG[None, :] + cc*EeG, ptr[:-1], axis=0)
            choice = np.argmax(U + 1e-9*np.random.rand(n, len(MG)), axis=1)
            rev = np.random.rand(n) < q_br
            p = np.where(rev, GRID[choice], p)
        elif rule == "asp":            # aspiration: flip when per-interaction payoff falls short of A
            flip = np.random.rand(n) < 1/(1 + np.exp(-beta_a*(A - pay/deg)))
            p = np.where(flip, 1 - p, p)
        else: raise ValueError(rule)
        mask = np.random.rand(n) < mu
        p[mask] = np.random.rand(int(mask.sum()))
        out[t] = p.mean()
    return out

MATS = {}
for T, S in itertools.product([4, 5, 6], [0.5, 1.0, 2.0]):
    MATS[f"Chicken  R=3 P=0 T={T} S={S}"] = np.array([[3, S], [T, 0]], float)
for T, S in itertools.product([2, 2.5, 3, 3.5], [0, 1]):
    MATS[f"StagHunt R=4 P=2 T={T} S={S}"] = np.array([[4, S], [T, 2]], float)
MATS["PD-neg  R=3 S=0 T=5 P=1"]   = np.array([[3, 0], [5, 1]], float)
MATS["PD-zero R=4 S=1 T=5 P=2"]   = np.array([[4, 1], [5, 2]], float)
MATS["PD-pos  R=3.5 S=0 T=4 P=2"] = np.array([[3.5, 0], [4, 2]], float)
E_VALS = [0, .25, .5, .75, 1.0]

_prep_cache = {}
def get_prep(net, n, s):
    k = (net, n, s)
    if k not in _prep_cache:
        G = make_ba(n=n, seed=s) if net == "ba" else make_het(net, n=n, seed=s)
        _prep_cache[k] = prep_graph(G)
    return _prep_cache[k]

def do_job(job):
    net, g, rule, compare, cap, ns, n = job
    C = np.zeros((len(E_VALS), ns))
    for ie, E in enumerate(E_VALS):
        for s in range(ns):
            np.random.seed(s)
            # graph built with seed s exactly as in the notebook (np.random.seed(s) then net_fn(seed=s))
            C[ie, s] = run(get_prep(net, n, s), MATS[g], E, rule=rule, compare=compare, cap=cap)[400:].mean()
    return job, C

def jobs_for(which):
    J = []
    if which == "X1":   # learning rules x payoff convention x cap, BA, 20 seeds
        for g in MATS:
            for cap in (False, True):
                for rule in ("fermi", "prop", "best"):
                    for cmp_ in ("averaged", "summed"): J.append(("ba", g, rule, cmp_, cap, 20, 120))
                J.append(("ba", g, "br", "averaged", cap, 20, 120))
                J.append(("ba", g, "asp", "averaged", cap, 20, 120))
    if which == "X2":   # degree channel: Fermi, summed, cap off, 40 seeds, degree-heterogeneity dial + true BA
        for g in MATS:
            for net in ("ba", 0, 0.25, 0.5, 0.75, 1.0): J.append((net, g, "fermi", "summed", False, 40, 120))
    if which == "X3":   # Part 4 cap-on claim with 60 seeds
        for g in MATS: J.append(("ba", g, "fermi", "averaged", True, 60, 120))
    return J

if __name__ == "__main__":
    which = sys.argv[1]; J = jobs_for(which); res = {}; t0 = time.time()
    with Pool(int(sys.argv[2])) as pool:
        for k, (job, C) in enumerate(pool.imap_unordered(do_job, J, chunksize=1)):
            res[job] = C
            if k % 20 == 0:
                pickle.dump(res, open(os.path.join(OUT, f"{which}.pkl"), "wb")); print(k, len(J), round(time.time()-t0), flush=True)
    pickle.dump(res, open(os.path.join(OUT, f"{which}.pkl"), "wb")); print("done", which, round(time.time()-t0), flush=True)
