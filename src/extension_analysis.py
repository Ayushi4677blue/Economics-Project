import pickle, numpy as np, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import extension_runs as ext
E = np.array(ext.E_VALS, float)
def c_of(M): return (M[0,0]-M[0,1]-M[1,0]+M[1,1])/4
def slope_ci(C, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); ns = C.shape[1]
    base = np.polyfit(E, C.mean(1), 1)[0]
    b = [np.polyfit(E, C[:, rng.integers(0, ns, ns)].mean(1), 1)[0] for _ in range(n_boot)]
    lo, hi = np.percentile(b, [2.5, 97.5]); return base, lo, hi
TOL = 1e-12

def sig(lo, hi):
    return lo > TOL or hi < -TOL
R = os.path.join(HERE, "results") + os.sep
which = sys.argv[1]
if which == "X1":
    X = pickle.load(open(R+"X1.pkl","rb")); names = list(ext.MATS)
    nz = [g for g in names if abs(c_of(ext.MATS[g])) > 0]
    print("matrices:", len(names), "of which c != 0:", len(nz))
    tab = {}
    for (net,g,rule,cmp_,cap,ns,n), C in X.items(): tab[(rule,cmp_,cap,g)] = slope_ci(C)
    print("\n%-6s %-9s %-8s %-14s %-12s %-22s %s" % ("rule","payoffs","cap","max|slope|","CI excl 0","sign(slope)=sign(c)","mean coop level"))
    for rule in ("fermi","prop","best","br","asp"):
        for cmp_ in ("averaged","summed"):
            for cap in (False, True):
                if (rule,cmp_,cap,names[0]) not in tab: continue
                sl = np.array([tab[(rule,cmp_,cap,g)][0] for g in nz])
                ns_ = sum(sig(*tab[(rule,cmp_,cap,g)][1:]) for g in nz)
                same = sum(np.sign(tab[(rule,cmp_,cap,g)][0]) == np.sign(c_of(ext.MATS[g])) for g in nz if sig(*tab[(rule,cmp_,cap,g)][1:]))
                lvl = np.mean([X[("ba",g,rule,cmp_,cap,20,120)].mean() for g in nz])
                print("%-6s %-9s %-8s %-14.2e %2d/%-9d %2d of %-15d %.3f" % (rule,cmp_,"on" if cap else "off",np.abs(sl).max(),ns_,len(nz),same,ns_,lvl))
    print("\nplacebo (PD-zero, c=0) slopes:")
    for rule in ("fermi","prop","best","br","asp"):
        for cmp_ in ("averaged","summed"):
            for cap in (False, True):
                k=(rule,cmp_,cap,"PD-zero R=4 S=1 T=5 P=2")
                if k in tab: print("  %-6s %-9s cap %-4s %+.2e [%+.2e, %+.2e]" % (rule,cmp_,"on" if cap else "off",*tab[k]))
    if len(sys.argv) > 2:
        for rule,cmp_,cap in [("asp","averaged",False),("asp","averaged",True),("br","averaged",True),("prop","averaged",True),("best","averaged",True),("fermi","averaged",True),
                              ("fermi","summed",False),("prop","summed",False),("best","summed",False)]:
            print(f"\n--- {rule} / {cmp_} / cap {'on' if cap else 'off'}: per-matrix slope [95% CI], coop at E=0 and E=1")
            for g in names:
                s,lo,hi = tab[(rule,cmp_,cap,g)]; C = X[("ba",g,rule,cmp_,cap,20,120)]
                print("  %-28s c=%+.3f  %+.4f [%+.4f, %+.4f] %s   %.3f -> %.3f" % (g, c_of(ext.MATS[g]), s, lo, hi, "*" if sig(lo,hi) else " ", C[0].mean(), C[-1].mean()))
if which == "X2":
    X = pickle.load(open(R+"X2.pkl","rb")); names = list(ext.MATS)
    nz = [g for g in names if abs(c_of(ext.MATS[g])) > 0]; cs = np.array([c_of(ext.MATS[g]) for g in nz])
    print("Fermi, summed payoffs, cap OFF, expected payoffs, 40 seeds. 19 matrices with c != 0")
    print("%-8s %-12s %-10s %-20s %-22s %s" % ("network","max|slope|","CI excl 0","sign=sign(c) (all)","sign=sign(c) (sig)","corr(slope, c)"))
    for net in (0, 0.25, 0.5, 0.75, 1.0, "ba"):
        t = {g: slope_ci(X[(net,g,"fermi","summed",False,40,120)]) for g in names}
        sl = np.array([t[g][0] for g in nz]); sg = np.array([sig(*t[g][1:]) for g in nz])
        same = np.sign(sl) == np.sign(cs)
        cr = np.corrcoef(sl, cs)[0,1] if sl.std() > 1e-12 else float("nan")
        print("%-8s %-12.2e %2d/19      %2d/19                %2d of %-16d %+.2f" % (str(net), np.abs(sl).max(), sg.sum(), same.sum(), (same & sg).sum(), sg.sum(), cr))
    print("\nper-matrix slopes on true BA and across h (40 seeds):")
    print("  %-28s %6s  %-34s %s" % ("matrix","c","true BA slope [95% CI]","h = 0 / .25 / .5 / .75 / 1"))
    for g in names:
        s,lo,hi = slope_ci(X[("ba",g,"fermi","summed",False,40,120)])
        hs = [slope_ci(X[(h,g,"fermi","summed",False,40,120)]) for h in (0,.25,.5,.75,1.0)]
        print("  %-28s %+6.3f  %+.4f [%+.4f, %+.4f] %s        %s" % (g, c_of(ext.MATS[g]), s, lo, hi, "*" if sig(lo,hi) else " ",
              "  ".join(("%+.3f%s" % (x[0], "*" if sig(x[1],x[2]) else " ")) for x in hs)))
    # 20-seed vs 40-seed stability on true BA
    print("\nfirst 20 seeds vs seeds 20-39 on true BA (split-half):")
    a = np.array([np.polyfit(E, X[("ba",g,"fermi","summed",False,40,120)][:, :20].mean(1), 1)[0] for g in nz])
    b = np.array([np.polyfit(E, X[("ba",g,"fermi","summed",False,40,120)][:, 20:].mean(1), 1)[0] for g in nz])
    print("  corr of slopes across the two halves: %+.2f ; sign agreement %d/19" % (np.corrcoef(a,b)[0,1], (np.sign(a)==np.sign(b)).sum()))
if which == "X3":
    X = pickle.load(open(R+"X3.pkl","rb")); names = list(ext.MATS)
    print("Fermi, averaged, cap ON, expected payoffs: 20 seeds (as in notebook) vs 60 seeds")
    n20 = n60 = same60 = 0
    for g in names:
        C = X[("ba",g,"fermi","averaged",True,60,120)]; c = c_of(ext.MATS[g])
        a = slope_ci(C[:, :20]); b = slope_ci(C)
        if abs(c) > 0 and not g.startswith("PD"):
            n20 += sig(*a[1:]); n60 += sig(*b[1:]); same60 += (sig(*b[1:]) and np.sign(b[0]) == np.sign(c))
        print("  %-28s c=%+.3f  20 seeds %+.4f [%+.4f, %+.4f] %s   60 seeds %+.4f [%+.4f, %+.4f] %s" % (g, c, *a, "*" if sig(*a[1:]) else " ", *b, "*" if sig(*b[1:]) else " "))
    print(f"17 Chicken/StagHunt matrices: CI excludes 0 in {n20}/17 at 20 seeds, {n60}/17 at 60 seeds; same sign as c (60 seeds, sig): {same60}")