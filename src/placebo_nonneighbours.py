import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

CONTROLS = "info_z + leader + degree_z + clustering_z + asset_z + is_sc_st + is_obc"


def village_exposure(A, y, symmetrize=False):
    A = np.asarray(A, float).copy()
    np.fill_diagonal(A, 0)
    if symmetrize:
        A = ((A + A.T) > 0).astype(float)
    y = np.asarray(y, float)
    n = len(y)
    deg = A.sum(1)
    nbr_adopters = A @ y
    n_non = n - 1 - deg
    non_adopters = y.sum() - y - nbr_adopters
    with np.errstate(divide="ignore", invalid="ignore"):
        nbr = np.where(deg > 0, nbr_adopters / deg, np.nan)
        non = np.where(n_non > 0, non_adopters / n_non, np.nan)
    return nbr, non


def build_exposures(d, adj, y, symmetrize=False, tol=1e-6):
    out = d.copy()
    out["nbr_check"] = np.nan
    out["nonnbr_rate"] = np.nan
    for v, A in adj.items():
        nbr, non = village_exposure(A, y[v], symmetrize)
        m = out["village"] == v
        idx = out.loc[m, "hh_idx"].astype(int).values
        out.loc[m, "nbr_check"] = nbr[idx]
        out.loc[m, "nonnbr_rate"] = non[idx]
    diff = (out["nbr_check"] - out["nbr_adopt_rate"]).abs().max()
    if not diff < tol:
        raise ValueError(f"neighbour rate does not match nbr_adopt_rate (max diff {diff:.4g})")
    return out


def pseudo_rate(A, y, rng):
    A = np.asarray(A, float).copy(); np.fill_diagonal(A, 0)
    n = len(y); deg = A.sum(1).astype(int); out = np.full(n, np.nan)
    for i in range(n):
        pool = np.flatnonzero((A[i] == 0) & (np.arange(n) != i))
        k = deg[i]
        if k > 0 and len(pool) >= k:
            out[i] = y[rng.choice(pool, k, replace=False)].mean()
    return out


def placebo_draws(d, adj, y, R=200, seed=0):
    rng = np.random.default_rng(seed)
    d = d.reset_index(drop=True)
    X0 = pd.concat([d[CONTROLS.replace(" ", "").split("+")],
                    pd.get_dummies(d["village"], drop_first=True).astype(float)], axis=1)
    X0.insert(0, "const", 1.0)
    yy = d["everTakeUp"].values
    coefs = []
    for _ in range(R):
        ps = np.full(len(d), np.nan)
        for v, A in adj.items():
            m = (d["village"] == v).values
            ps[m] = pseudo_rate(A, np.asarray(y[v], float), rng)[d.loc[m, "hh_idx"].astype(int).values]
        ok = ~np.isnan(ps)
        X = np.column_stack([ps[ok], X0.values[ok]])
        coefs.append(np.linalg.lstsq(X, yy[ok], rcond=None)[0][0])
    return np.array(coefs)


def run_placebo(d, adj, y, symmetrize=False, R=200, seed=0):
    e = build_exposures(d, adj, y, symmetrize).dropna(subset=["nonnbr_rate"])
    fit = lambda f: smf.ols(f, data=e).fit(cov_type="cluster", cov_kwds={"groups": e["village"]})
    base = f"everTakeUp ~ {CONTROLS} + C(village)"
    res = {
        "main (neighbours only)": fit(base.replace("everTakeUp ~", "everTakeUp ~ nbr_adopt_rate +")),
        "placebo (non-neighbours only)": fit(base.replace("everTakeUp ~", "everTakeUp ~ nonnbr_rate +")),
        "both": fit(base.replace("everTakeUp ~", "everTakeUp ~ nbr_adopt_rate + nonnbr_rate +")),
    }
    for k, m in res.items():
        for v in ("nbr_adopt_rate", "nonnbr_rate"):
            if v in m.params.index:
                lo, hi = m.conf_int().loc[v]
                print(f"{k:<32} {v:<15} {m.params[v]:8.4f} (SE {m.bse[v]:.4f})  95% CI [{lo:.4f}, {hi:.4f}]  N={int(m.nobs)}")
    wsd = e.groupby("village")["nonnbr_rate"].std().mean()
    print(f"\nwithin-village SD of non-neighbour rate: {wsd:.4f} (overall {e['nonnbr_rate'].std():.4f})")
    both = res["both"]
    t = both.t_test("nbr_adopt_rate - nonnbr_rate = 0")
    print("both: H0 coef(nbr) = coef(non-nbr): p =", float(np.squeeze(t.pvalue)))
    draws = placebo_draws(e.drop(columns=["nbr_check", "nonnbr_rate"]), adj, y, R=R, seed=seed)
    main = res["main (neighbours only)"].params["nbr_adopt_rate"]
    print(f"\nDegree-matched random NON-neighbour placebo ({R} draws, village FE + controls): "
          f"mean {draws.mean():.4f}, 2.5-97.5 pct [{np.percentile(draws,2.5):.4f}, {np.percentile(draws,97.5):.4f}]; "
          f"main neighbour coef {main:.4f}; share of draws >= main: {(draws >= main).mean():.3f}")
    res["placebo_draws"] = draws
    return res


def _synthetic(seed=0, n_vil=12, n=200, true_peer=0.0):
    rng = np.random.default_rng(seed)
    rows, adj, ys = [], {}, {}
    for v in range(n_vil):
        grp = rng.integers(0, 3, n)
        same = grp[:, None] == grp[None, :]
        P = np.where(same, 0.08, 0.01)
        A = np.triu(rng.random((n, n)) < P, 1).astype(float)
        A = A + A.T
        base = 0.08 + 0.15 * (grp == 0) + 0.03 * rng.standard_normal()
        y = (rng.random(n) < np.clip(base, 0.01, 0.9)).astype(float)
        if true_peer:
            deg = A.sum(1); rate = np.where(deg > 0, A @ y / np.maximum(deg, 1), 0)
            y = (rng.random(n) < np.clip(base + true_peer * rate, 0, 1)).astype(float)
        nbr, _ = village_exposure(A, y)
        df = pd.DataFrame({"village": v, "hh_idx": np.arange(n), "everTakeUp": y, "nbr_adopt_rate": nbr})
        for c in ["info_z", "leader", "degree_z", "clustering_z", "asset_z", "is_sc_st", "is_obc"]:
            df[c] = rng.standard_normal(n)
        rows.append(df[df["nbr_adopt_rate"].notna()]); adj[v] = A; ys[v] = y
    return pd.concat(rows, ignore_index=True), adj, ys


if __name__ == "__main__":
    print("synthetic self-test")
    d, adj, ys = _synthetic()
    run_placebo(d, adj, ys, R=50)
    bad = {v: y[::-1] for v, y in ys.items()}
    try:
        build_exposures(d, adj, bad); print("GUARD FAILED")
    except ValueError:
        print("guard ok")
